# ============================================================
# ultimate_final.py (v2)
# - CatBoost(2 configs ensemble) + Transformer
# - OOF 확률 저장
# - CV-Stacking(LogReg) + Threshold search
# - 최종 제출 파일 생성
# ============================================================

import os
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
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup


# ============================================================
# 0. Config
# ============================================================
SEED = 42
N_SPLITS = 5

TARGET = "completed"
ID_COL = "ID"

# Transformer
MODEL_NAME = "klue/roberta-small"
MAX_LEN = 384
TRAIN_BS = 8
EVAL_BS = 16
EPOCHS = 6
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
GRAD_ACCUM = 2
PATIENCE = 2
CLIP_NORM = 1.0

# Prediction post-process
USE_POS_CAP = True
POS_CAP = 0.70  # 대회에서 종종 도움이 되는 안전장치. 필요 없으면 False로.

# Threshold search
THR_START, THR_END, THR_STEP = 0.05, 0.95, 0.0025


# ============================================================
# 1. Seed / Device
# ============================================================
def set_seed(seed=42):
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


# ============================================================
# 2. Load data
# ============================================================
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sub = pd.read_csv("sample_submission.csv")

y = train[TARGET].astype(int).values
train_id = train[ID_COL].values
test_id = test[ID_COL].values

train = train.drop(columns=[TARGET])
test_has_id = ID_COL in test.columns

# generation 제거(누수 방지)
if "generation" in train.columns:
    train = train.drop(columns=["generation"])
if "generation" in test.columns:
    test = test.drop(columns=["generation"])


# ============================================================
# 3. Feature Engineering for CatBoost
# ============================================================
def add_features(df):
    df = df.copy()
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        df["prev_cnt"] = df[prev_cols].notna().sum(axis=1)
        # nunique는 결측이 많아서 문자열 처리 후 nunique로 의미있는 변동성만 주기
        df["prev_unique"] = df[prev_cols].astype(str).nunique(axis=1)
    return df

def preprocess_for_catboost(train_df, test_df, id_col="ID"):
    train_df = train_df.copy()
    test_df = test_df.copy()

    if id_col in train_df.columns:
        train_df = train_df.drop(columns=[id_col])
    if id_col in test_df.columns:
        test_df = test_df.drop(columns=[id_col])

    train_df = add_features(train_df)
    test_df = add_features(test_df)

    # "숫자로 바꿀 수 있냐" 판단: 결측 제외하고 숫자 변환 실패하는 값이 있으면 categorical
    for col in train_df.columns:
        combined = pd.concat([train_df[col], test_df[col]], axis=0)

        combined_num = pd.to_numeric(combined, errors="coerce")
        has_non_numeric = combined.notna() & combined_num.isna()

        if not has_non_numeric.any():
            # numeric
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

            med = train_df[col].median()
            train_df[col] = train_df[col].fillna(med)
            test_df[col] = test_df[col].fillna(med)
        else:
            # categorical
            train_df[col] = train_df[col].fillna("__MISSING__").astype(str)
            test_df[col] = test_df[col].fillna("__MISSING__").astype(str)

    cat_cols = [
        c for c in train_df.columns
        if is_object_dtype(train_df[c]) or is_string_dtype(train_df[c])
    ]
    return train_df, test_df, cat_cols

train_cb, test_cb, cat_cols = preprocess_for_catboost(train, test, id_col=ID_COL)


# ============================================================
# 4. CatBoost CV (2 configs ensemble)
# ============================================================
def build_cb(cfg_id, seed):
    # cfg_id로 살짝 다른 bias를 줘서 앙상블 다양성 확보
    if cfg_id == 0:
        return CatBoostClassifier(
            iterations=9000,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=6.0,
            loss_function="Logloss",
            random_seed=seed,
            verbose=200,
            early_stopping_rounds=400,
            allow_writing_files=False
        )
    else:
        return CatBoostClassifier(
            iterations=12000,
            learning_rate=0.02,
            depth=7,
            l2_leaf_reg=10.0,
            subsample=0.85,
            rsm=0.85,
            loss_function="Logloss",
            random_seed=seed,
            verbose=200,
            early_stopping_rounds=500,
            allow_writing_files=False
        )

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_cb = np.zeros(len(train_cb), dtype=float)
test_cb_pred = np.zeros(len(test_cb), dtype=float)

print("\n[CatBoost] CV start (2-config ensemble)")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_cb, y), 1):
    print(f"[CatBoost] Fold {fold}/{N_SPLITS}")

    tr_pool = Pool(train_cb.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)
    va_pool = Pool(train_cb.iloc[va_idx], y[va_idx], cat_features=cat_cols)
    te_pool = Pool(test_cb, cat_features=cat_cols)

    fold_oof = np.zeros(len(va_idx), dtype=float)
    fold_test = np.zeros(len(test_cb), dtype=float)

    for cfg_id in [0, 1]:
        model = build_cb(cfg_id, SEED + 100 * cfg_id + fold)
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        fold_oof += model.predict_proba(va_pool)[:, 1] / 2.0
        fold_test += model.predict_proba(te_pool)[:, 1] / 2.0

    oof_cb[va_idx] = fold_oof
    test_cb_pred += fold_test / N_SPLITS


# ============================================================
# 5. Transformer text serialization
# ============================================================
def nfkc(x):
    return unicodedata.normalize("NFKC", str(x))

def norm(x):
    if pd.isna(x):
        return ""
    s = nfkc(x).replace("\n", " ").replace("\r", " ").strip()
    # 공백 정리
    s = " ".join(s.split())
    return s

def build_text_df(df, drop_cols=None):
    df = df.copy()
    if drop_cols:
        for c in drop_cols:
            if c in df.columns:
                df = df.drop(columns=[c])
    return df

# transformer에서는 ID 제거
train_tf_df = build_text_df(train, drop_cols=[ID_COL] if ID_COL in train.columns else None)
test_tf_df = build_text_df(test, drop_cols=[ID_COL] if ID_COL in test.columns else None)

feat_cols = train_tf_df.columns.tolist()

def row_to_text(row):
    segs = []
    for c in feat_cols:
        v = norm(row[c])
        if v != "":
            segs.append(f"{c}: {v}")
    return "\n".join(segs)

train_text = train_tf_df.apply(row_to_text, axis=1)
test_text = test_tf_df.apply(row_to_text, axis=1)


# ============================================================
# 6. Transformer training
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class TextDS(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = texts.reset_index(drop=True)
        self.labels = None if labels is None else np.asarray(labels).astype(int)
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, i):
        if self.labels is None:
            return self.texts.iloc[i]
        return self.texts.iloc[i], int(self.labels[i])

def collate(batch):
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
def predict_proba_tf(model, loader):
    model.eval()
    probs = []
    for b in loader:
        if "labels" in b:
            b = {k: v for k, v in b.items() if k != "labels"}
        b = {k: v.to(DEVICE) for k, v in b.items()}
        out = model(**b, return_dict=True).logits
        p1 = torch.softmax(out, dim=-1)[:, 1]
        probs.append(p1.detach().cpu().numpy())
    return np.concatenate(probs)

def best_threshold(y_true, y_prob):
    best_t, best_f = 0.5, -1.0
    for t in np.arange(THR_START, THR_END + 1e-12, THR_STEP):
        f = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t, best_f

def apply_pos_cap(prob, thr, cap=0.70):
    pred = (prob >= thr).astype(int)
    if pred.mean() <= cap:
        return pred, thr, float(pred.mean())

    n = len(prob)
    k = int(math.floor(cap * n))
    order = np.argsort(-prob)
    pred2 = np.zeros(n, dtype=int)
    if k > 0:
        pred2[order[:k]] = 1
        eff_thr = float(prob[order[k-1]])
    else:
        eff_thr = 1.0
    return pred2, eff_thr, float(pred2.mean())

def class_weight_tensor(y_arr):
    y_arr = np.asarray(y_arr).astype(int)
    c0 = max(1, int((y_arr == 0).sum()))
    c1 = max(1, int((y_arr == 1).sum()))
    w0 = 1.0 / c0
    w1 = 1.0 / c1
    s = w0 + w1
    w0 = 2.0 * w0 / s
    w1 = 2.0 * w1 / s
    return torch.tensor([w0, w1], dtype=torch.float32, device=DEVICE)

use_amp = (DEVICE.type == "cuda")
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

oof_tf = np.zeros(len(train_text), dtype=float)
test_tf_pred = np.zeros(len(test_text), dtype=float)

print("\n[Transformer] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_text, y), 1):
    print(f"[Transformer] Fold {fold}/{N_SPLITS}")
    set_seed(SEED + fold)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

    tr_dl = DataLoader(TextDS(train_text.iloc[tr_idx], y[tr_idx]), batch_size=TRAIN_BS, shuffle=True, collate_fn=collate)
    va_dl = DataLoader(TextDS(train_text.iloc[va_idx], y[va_idx]), batch_size=EVAL_BS, shuffle=False, collate_fn=collate)
    te_dl = DataLoader(TextDS(test_text, None), batch_size=EVAL_BS, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    total_steps = math.ceil(len(tr_dl) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    sched = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)

    cw = class_weight_tensor(y[tr_idx])
    loss_fn = nn.CrossEntropyLoss(weight=cw)

    best_f1 = -1.0
    best_state = None
    wait = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        for step, b in enumerate(tr_dl):
            labels = b["labels"].to(DEVICE)
            inputs = {k: v.to(DEVICE) for k, v in b.items() if k != "labels"}

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(**inputs, return_dict=True).logits
                loss = loss_fn(logits, labels) / GRAD_ACCUM

            scaler.scale(loss).backward()

            if ((step + 1) % GRAD_ACCUM == 0) or (step + 1 == len(tr_dl)):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)

        va_prob = predict_proba_tf(model, va_dl)
        t, f = best_threshold(y[va_idx], va_prob)
        print(f"[Transformer] Fold {fold} Epoch {epoch} val_f1={f:.4f} thr={t:.4f}")

        if f > best_f1:
            best_f1 = f
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = PATIENCE
        else:
            wait -= 1
            if wait <= 0:
                print(f"[Transformer] Fold {fold} early stop")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    oof_tf[va_idx] = predict_proba_tf(model, va_dl)
    test_tf_pred += predict_proba_tf(model, te_dl) / N_SPLITS

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# 7. CV Stacking (Logistic Regression)
# ============================================================
X_oof_base = np.vstack([oof_cb, oof_tf]).T
X_test_base = np.vstack([test_cb_pred, test_tf_pred]).T

meta_oof = np.zeros(len(X_oof_base), dtype=float)
meta_test_folds = []

print("\n[Stacking] CV meta start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(X_oof_base, y), 1):
    meta = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        C=1.0,
        solver="lbfgs"
    )
    meta.fit(X_oof_base[tr_idx], y[tr_idx])
    meta_oof[va_idx] = meta.predict_proba(X_oof_base[va_idx])[:, 1]
    meta_test_folds.append(meta.predict_proba(X_test_base)[:, 1])

meta_test = np.mean(np.vstack(meta_test_folds), axis=0)

best_t, best_f = best_threshold(y, meta_oof)
print("\n[FINAL]")
print("OOF F1 =", best_f)
print("thr =", best_t)

# ============================================================
# 8. Submission
# ============================================================
final_prob = meta_test

if USE_POS_CAP:
    final_pred, eff_thr, pos_rate = apply_pos_cap(final_prob, best_t, cap=POS_CAP)
    print(f"final_pos_rate={pos_rate:.4f} effective_thr≈{eff_thr:.6f}")
else:
    final_pred = (final_prob >= best_t).astype(int)

# sample_submission 기준 저장
sub[TARGET] = final_pred.astype(int)
sub.to_csv("submission_final.csv", index=False)
print("Saved: submission_final.csv")
print(sub.head())

# Optional: save oof/test probs
np.save("oof_cb.npy", oof_cb)
np.save("oof_tf.npy", oof_tf)
np.save("oof_meta.npy", meta_oof)
np.save("test_cb.npy", test_cb_pred)
np.save("test_tf.npy", test_tf_pred)
np.save("test_meta.npy", meta_test)
print("Saved: npy files")