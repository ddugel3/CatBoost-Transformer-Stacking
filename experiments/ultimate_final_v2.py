# ============================================================
# ultimate_final_v2.py
# CatBoost (categorical + numeric + text_features) + Transformer
# OOF 확률 생성 후
# (1) alpha blending + threshold
# (2) logistic stacking + threshold
# 둘 중 OOF F1 높은 방식으로 최종 제출 생성
# ============================================================

import os
import re
import math
import random
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from pandas.api.types import is_object_dtype, is_string_dtype
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression

from catboost import CatBoostClassifier, Pool

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup


# =========================
# 0) Config
# =========================
SEED = 42
N_SPLITS = 5

TARGET = "completed"
ID_COL = "ID"

DROP_COLS = {"generation"}  # train=9, test=10 고정이라 분포 붕괴 가능

MAX_LEN = 384
TRAIN_BS = 8
EVAL_BS = 32
EPOCHS = 6
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
GRAD_ACCUM = 2
PATIENCE = 2
CLIP_NORM = 1.0

MODEL_NAME = "klue/roberta-small"

# 옵션: Public에서 pos 비율 폭주하면 켜서 안정화
USE_POS_CAP = False
POS_CAP = 0.70


# =========================
# 1) Seed / Device
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(SEED)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()
print("DEVICE =", DEVICE)

USE_FP16 = (DEVICE.type == "cuda")


# =========================
# 2) Load data (relative path)
# =========================
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sub = pd.read_csv("sample_submission.csv")

assert TARGET in train.columns
assert TARGET not in test.columns
assert ID_COL in train.columns and ID_COL in test.columns and ID_COL in sub.columns

y = train[TARGET].astype(int).values
train_id = train[ID_COL].values
test_id = test[ID_COL].values

train = train.drop(columns=[TARGET, ID_COL])
test = test.drop(columns=[ID_COL])

# drop leakage-ish cols
for c in list(DROP_COLS):
    if c in train.columns:
        train = train.drop(columns=[c])
    if c in test.columns:
        test = test.drop(columns=[c])

# drop all-missing columns (train 기준)
all_missing = [c for c in train.columns if train[c].isna().mean() >= 0.999]
if len(all_missing) > 0:
    print("Drop all-missing columns:", all_missing)
    train = train.drop(columns=all_missing)
    test = test.drop(columns=[c for c in all_missing if c in test.columns])


# =========================
# 3) Helpers
# =========================
MISSING_MARKERS = {
    "", " ", "  ", "\t", "\n", "\r",
    "nan", "none", "null", "n/a", "na",
    ".", "-", "–", "—", "_"
}

def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s))

def clean_token(x) -> str:
    if pd.isna(x):
        return ""
    s = nfkc(x).strip()
    if s == "":
        return ""
    if s.lower().strip() in MISSING_MARKERS:
        return ""
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def is_numeric_like_series(train_s: pd.Series, test_s: pd.Series) -> bool:
    """
    숫자로 변환 가능한 컬럼인지 판별.
    핵심은 '결측 제외한 값' 중에 숫자 변환 실패 문자열이 존재하는지 보는 것.
    """
    combined = pd.concat([train_s, test_s], axis=0)
    combined_nonnull = combined.dropna()

    if len(combined_nonnull) == 0:
        return True  # 전부 결측이면 numeric 취급해도 무방(어차피 값 없음)

    numeric = pd.to_numeric(combined_nonnull, errors="coerce")
    # 숫자 변환 실패한 값이 하나라도 있으면 categorical/text로 취급
    return numeric.notna().all()

def search_best_threshold(y_true, y_prob, step=0.0025):
    best_t = 0.5
    best_f1 = -1.0
    for t in np.arange(0.0, 1.0 + 1e-12, step):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1

def apply_pos_cap(prob, thr, pos_cap=0.70):
    pred = (prob >= thr).astype(int)
    if pred.mean() <= pos_cap:
        return pred, thr
    n = len(prob)
    k = int(math.floor(pos_cap * n))
    order = np.argsort(-prob)
    pred2 = np.zeros(n, dtype=int)
    if k > 0:
        pred2[order[:k]] = 1
    eff_thr = float(prob[order[k - 1]]) if k > 0 else 1.0
    return pred2, eff_thr


# =========================
# 4) CatBoost preprocessing
# =========================
def add_cb_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        df["prev_cnt"] = df[prev_cols].notna().sum(axis=1)
        # 고유값 수는 string 기준으로 계산
        df["prev_unique"] = df[prev_cols].astype(str).nunique(axis=1)
    return df

train_cb = add_cb_features(train)
test_cb = add_cb_features(test)

# 숫자/카테고리 분리 및 결측 처리
for col in train_cb.columns:
    if is_numeric_like_series(train_cb[col], test_cb[col]):
        tr_num = pd.to_numeric(train_cb[col], errors="coerce")
        te_num = pd.to_numeric(test_cb[col], errors="coerce")
        med = float(np.nanmedian(tr_num.values)) if np.isfinite(np.nanmedian(tr_num.values)) else 0.0
        train_cb[col] = tr_num.fillna(med)
        test_cb[col] = te_num.fillna(med)
    else:
        train_cb[col] = train_cb[col].fillna("__MISSING__").astype(str)
        test_cb[col] = test_cb[col].fillna("__MISSING__").astype(str)

cat_cols = [c for c in train_cb.columns if is_object_dtype(train_cb[c]) or is_string_dtype(train_cb[c])]

# CatBoost text_features 선정 (자유서술/복수선택 계열을 text로 밀어주는 게 보통 이득)
TEXT_CANDIDATES = [
    "whyBDA", "what_to_gain", "incumbents_lecture_scale_reason",
    "incumbents_lecture", "onedayclass_topic",
    "certificate_acquisition", "desired_certificate",
    "desired_job", "desired_job_except_data",
    "expected_domain", "interested_company",
]
text_cols = [c for c in TEXT_CANDIDATES if c in train_cb.columns]

# cat과 text가 겹치면 CatBoost에서는 text_features로 지정된 것은 자동 처리되지만,
# 명시적으로 cat_features에서도 빼주는 편이 덜 헷갈림
cat_cols = [c for c in cat_cols if c not in text_cols]

print("\n[CatBoost] cat_cols =", len(cat_cols), "text_cols =", len(text_cols))


def build_cb(seed: int):
    return CatBoostClassifier(
        iterations=12000,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        random_seed=seed,
        eval_metric="Logloss",
        l2_leaf_reg=5.0,
        verbose=200,
        early_stopping_rounds=600,
        allow_writing_files=False
    )


# =========================
# 5) CatBoost CV
# =========================
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_cb = np.zeros(len(train_cb), dtype=float)
test_cb_prob = np.zeros(len(test_cb), dtype=float)

print("\n[CatBoost] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_cb, y), start=1):
    print(f"[CatBoost] Fold {fold}/{N_SPLITS}")

    tr_pool = Pool(
        train_cb.iloc[tr_idx], y[tr_idx],
        cat_features=cat_cols,
        text_features=text_cols
    )
    va_pool = Pool(
        train_cb.iloc[va_idx], y[va_idx],
        cat_features=cat_cols,
        text_features=text_cols
    )
    te_pool = Pool(
        test_cb,
        cat_features=cat_cols,
        text_features=text_cols
    )

    model = build_cb(SEED + fold)
    model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

    oof_cb[va_idx] = model.predict_proba(va_pool)[:, 1]
    test_cb_prob += model.predict_proba(te_pool)[:, 1] / N_SPLITS


# =========================
# 6) Transformer serialization
# =========================
feat_cols = train.columns.tolist()

def row_to_text(row: pd.Series) -> str:
    segs = []
    for c in feat_cols:
        v = clean_token(row[c])
        if v == "":
            continue
        segs.append(f"{c}: {v}")
    return "\n".join(segs)

train_text = train.apply(row_to_text, axis=1)
test_text = test.apply(row_to_text, axis=1)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class TextDataset(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = texts.reset_index(drop=True)
        self.labels = None if labels is None else np.asarray(labels).astype(int)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        if self.labels is None:
            return self.texts.iloc[idx]
        return self.texts.iloc[idx], int(self.labels[idx])

def collate_fn(batch):
    if isinstance(batch[0], tuple):
        texts = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    else:
        texts = batch
        labels = None

    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    if labels is not None:
        enc["labels"] = labels
    return enc

@torch.no_grad()
def predict_tf(model, loader):
    model.eval()
    out_prob = []
    for batch in loader:
        if "labels" in batch:
            batch = {k: v for k, v in batch.items() if k != "labels"}
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch, return_dict=True)
        logits = outputs.logits
        prob = torch.softmax(logits, dim=-1)[:, 1]
        out_prob.append(prob.detach().cpu().numpy())
    return np.concatenate(out_prob)

def get_class_weights(y_arr):
    cnt0 = max(1, int((y_arr == 0).sum()))
    cnt1 = max(1, int((y_arr == 1).sum()))
    w0 = 1.0 / cnt0
    w1 = 1.0 / cnt1
    s = w0 + w1
    return torch.tensor([2.0 * w0 / s, 2.0 * w1 / s], dtype=torch.float32, device=DEVICE)


# =========================
# 7) Transformer CV
# =========================
oof_tf = np.zeros(len(train_text), dtype=float)
test_tf_prob = np.zeros(len(test_text), dtype=float)

scaler = torch.cuda.amp.GradScaler(enabled=USE_FP16)

print("\n[Transformer] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_text, y), start=1):
    print(f"[Transformer] Fold {fold}/{N_SPLITS}")

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

    tr_ds = TextDataset(train_text.iloc[tr_idx], y[tr_idx])
    va_ds = TextDataset(train_text.iloc[va_idx], y[va_idx])
    te_ds = TextDataset(test_text, None)

    tr_loader = DataLoader(tr_ds, batch_size=TRAIN_BS, shuffle=True, num_workers=0, collate_fn=collate_fn)
    va_loader = DataLoader(va_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn)
    te_loader = DataLoader(te_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    total_steps = math.ceil(len(tr_loader) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    class_w = get_class_weights(y[tr_idx])
    loss_fn = nn.CrossEntropyLoss(weight=class_w)

    best_f1 = -1.0
    best_state = None
    patience = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(tr_loader):
            labels_t = batch["labels"].to(DEVICE)
            inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}

            with torch.cuda.amp.autocast(enabled=USE_FP16):
                logits = model(**inputs, return_dict=True).logits
                loss = loss_fn(logits, labels_t) / GRAD_ACCUM

            scaler.scale(loss).backward()

            if ((step + 1) % GRAD_ACCUM == 0) or (step + 1 == len(tr_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        va_prob = predict_tf(model, va_loader)
        thr, f1c = search_best_threshold(y[va_idx], va_prob, step=0.0025)
        print(f"[Transformer] Fold {fold} Epoch {epoch} val_f1={f1c:.4f} thr={thr:.4f}")

        if f1c > best_f1:
            best_f1 = f1c
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                print(f"[Transformer] Fold {fold} early stop")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    oof_tf[va_idx] = predict_tf(model, va_loader)
    test_tf_prob += predict_tf(model, te_loader) / N_SPLITS

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# =========================
# 8) Ensemble: alpha blend vs stacking
# =========================
def eval_alpha_blend(oof_a, oof_b, y_true):
    best = (-1.0, None, None)  # f1, alpha, thr
    for alpha in np.arange(0.0, 1.0001, 0.02):
        oof = alpha * oof_a + (1.0 - alpha) * oof_b
        thr, f1c = search_best_threshold(y_true, oof, step=0.0025)
        if f1c > best[0]:
            best = (f1c, float(alpha), float(thr))
    return best  # f1, alpha, thr

print("\n[Ensemble] alpha blend search")
blend_f1, blend_alpha, blend_thr = eval_alpha_blend(oof_cb, oof_tf, y)
print(f"[Ensemble] blend best_f1={blend_f1:.6f} alpha={blend_alpha:.2f} thr={blend_thr:.4f}")

print("\n[Ensemble] logistic stacking")
X_oof = np.vstack([oof_cb, oof_tf]).T
X_test = np.vstack([test_cb_prob, test_tf_prob]).T

meta = LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs")
meta.fit(X_oof, y)

meta_oof = meta.predict_proba(X_oof)[:, 1]
meta_test = meta.predict_proba(X_test)[:, 1]

stack_thr, stack_f1 = search_best_threshold(y, meta_oof, step=0.0025)
print(f"[Ensemble] stack best_f1={stack_f1:.6f} thr={stack_thr:.4f}")

# choose best
use_stack = (stack_f1 >= blend_f1)
print("\n[Ensemble] choose =", "stacking" if use_stack else "blend")

if use_stack:
    final_prob = meta_test
    final_thr = stack_thr
else:
    final_prob = blend_alpha * test_cb_prob + (1.0 - blend_alpha) * test_tf_prob
    final_thr = blend_thr

# optional pos cap
if USE_POS_CAP:
    final_pred, eff_thr = apply_pos_cap(final_prob, final_thr, pos_cap=POS_CAP)
    print(f"[Final] pos_cap enabled pos_rate={final_pred.mean():.4f} effective_thr={eff_thr:.6f}")
else:
    final_pred = (final_prob >= final_thr).astype(int)

sub[TARGET] = final_pred.astype(int)
save_name = "submission_final_v2.csv"
sub.to_csv(save_name, index=False)
print("Saved:", save_name)
print(sub.head())