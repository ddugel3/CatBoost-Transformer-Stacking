# ============================================================
# ultimate_final_v4.py
# 목표
# 1) submission_ultimate.csv의 고득점 로직을 유지
# 2) 학습 안정화 및 thr=0 같은 이상치 방지
# 3) POS_CAP 기반 threshold 탐색 + top-k cap 적용
# 4) CatBoost 2모델 앙상블 + Transformer 정규화 강화
# ============================================================

import os
import re
import math
import random
import unicodedata
import gc

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

from catboost import CatBoostClassifier, Pool

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup


# =========================
# 0) Config
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SUB_PATH = "sample_submission.csv"
TARGET = "completed"
ID_COL = "ID"

SEED = 42
N_SPLITS = 5

MAX_LEN = 384
TRAIN_BS = 8
EVAL_BS = 16
EPOCHS = 8
LR = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
GRAD_ACCUM = 2
CLIP_NORM = 1.0
PATIENCE = 2
USE_FP16 = True

ALPHA_GRID = np.arange(0.0, 1.0 + 1e-12, 0.05)
THR_STEP = 0.0025

POS_CAP = 0.70
THR_MIN = 0.05
THR_MAX = 0.95

CANDIDATE_MODELS = [
    "klue/roberta-small",
    "klue/roberta-base",
    "beomi/KcELECTRA-base",
    "xlm-roberta-base",
]


# =========================
# 1) Seed / Device
# =========================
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
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()
print("DEVICE =", DEVICE)


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =========================
# 2) Load
# =========================
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sub = pd.read_csv(SUB_PATH)

y = train[TARGET].astype(int).values
train_id = train[ID_COL].values
test_id = test[ID_COL].values

train = train.drop(columns=[TARGET, ID_COL])
test = test.drop(columns=[ID_COL])

if "generation" in train.columns:
    train = train.drop(columns=["generation"])
    test = test.drop(columns=["generation"])


# =========================
# 3) Feature eng for CatBoost
# =========================
def add_features(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    major_cols = ["major type", "major1_1", "major1_2", "major_data", "major_field"]
    if all(c in train_df.columns for c in major_cols):
        train_df["major_combo"] = (
            train_df["major type"].astype(str) + "|" +
            train_df["major1_1"].astype(str) + "|" +
            train_df["major1_2"].astype(str) + "|" +
            train_df["major_data"].astype(str) + "|" +
            train_df["major_field"].astype(str)
        )
        test_df["major_combo"] = (
            test_df["major type"].astype(str) + "|" +
            test_df["major1_1"].astype(str) + "|" +
            test_df["major1_2"].astype(str) + "|" +
            test_df["major_data"].astype(str) + "|" +
            test_df["major_field"].astype(str)
        )

    prev_cols = [c for c in train_df.columns if c.startswith("previous_class_")]
    if prev_cols:
        train_df["prev_taken_cnt"] = train_df[prev_cols].notna().sum(axis=1)
        test_df["prev_taken_cnt"] = test_df[prev_cols].notna().sum(axis=1)
        train_df["prev_unique_cnt"] = train_df[prev_cols].astype(str).nunique(axis=1)
        test_df["prev_unique_cnt"] = test_df[prev_cols].astype(str).nunique(axis=1)

    class_cols = [c for c in train_df.columns if c.startswith("class")]
    if class_cols:
        train_df["class_unique_cnt"] = train_df[class_cols].astype(str).nunique(axis=1)
        test_df["class_unique_cnt"] = test_df[class_cols].astype(str).nunique(axis=1)

    return train_df, test_df

train_cb, test_cb = add_features(train, test)

def coerce_types_and_impute(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in train_df.columns:
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        combined_num = pd.to_numeric(combined, errors="coerce")
        has_non_numeric = combined.notna() & combined_num.isna()

        if not has_non_numeric.any():
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")
            med = train_df[col].median()
            train_df[col] = train_df[col].fillna(med)
            test_df[col] = test_df[col].fillna(med)
        else:
            train_df[col] = train_df[col].fillna("__MISSING__").astype(str)
            test_df[col] = test_df[col].fillna("__MISSING__").astype(str)

    return train_df, test_df

train_cb, test_cb = coerce_types_and_impute(train_cb, test_cb)

cat_cols = [
    c for c in train_cb.columns
    if is_object_dtype(train_cb[c]) or is_string_dtype(train_cb[c])
]


# =========================
# 4) CatBoost training: 2 models ensemble
# =========================
def build_model_a(seed):
    return CatBoostClassifier(
        iterations=8000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=10,
        random_strength=1.0,
        bagging_temperature=0.5,
        subsample=0.8,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=400,
        allow_writing_files=False
    )

def build_model_b(seed):
    return CatBoostClassifier(
        iterations=10000,
        learning_rate=0.02,
        depth=5,
        l2_leaf_reg=15,
        random_strength=1.5,
        bagging_temperature=0.8,
        subsample=0.8,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=500,
        allow_writing_files=False
    )

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_cb = np.zeros(len(train_cb), dtype=np.float32)
test_cb_prob = np.zeros(len(test_cb), dtype=np.float32)

print("\n[CatBoost] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_cb, y), start=1):
    print(f"\n[CatBoost] Fold {fold}/{N_SPLITS}")
    X_tr, X_va = train_cb.iloc[tr_idx], train_cb.iloc[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]

    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
    va_pool = Pool(X_va, y_va, cat_features=cat_cols)
    te_pool = Pool(test_cb, cat_features=cat_cols)

    m1 = build_model_a(SEED + fold * 11)
    m2 = build_model_b(SEED + fold * 17)

    m1.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    p1_va = m1.predict_proba(va_pool)[:, 1]
    p1_te = m1.predict_proba(te_pool)[:, 1]

    m2.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    p2_va = m2.predict_proba(va_pool)[:, 1]
    p2_te = m2.predict_proba(te_pool)[:, 1]

    p_va = 0.5 * (p1_va + p2_va)
    p_te = 0.5 * (p1_te + p2_te)

    oof_cb[va_idx] = p_va.astype(np.float32)
    test_cb_prob += (p_te.astype(np.float32) / N_SPLITS)


# =========================
# 5) Transformer: normalization and serialization
# =========================
MISSING_MARKERS = {
    "", " ", "  ", "\t", "\n", "\r",
    "nan", "none", "null", "n/a", "na",
    ".", "_", "x"
}
NONE_EQUIV = {
    "없음", "없습니다", "없어요", "없다", "해당없음", "해당 없음",
    "딱히 없음", "아직 없음", "아직없음", "무", "무응답", "미응답"
}
DELIM_PATTERN = re.compile(r"[,/|;·•ㆍ]+")

def _nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)

def canonicalize_token(s: str) -> str:
    s = _nfkc(str(s)).strip()
    if s == "":
        return ""
    s_low = s.lower().strip()
    if s_low in MISSING_MARKERS:
        return ""
    if s in NONE_EQUIV or s_low in NONE_EQUIV:
        return "없음"
    return s

def normalize_free_text(x) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if bool(x) else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if np.isfinite(x) and abs(x - int(round(x))) < 1e-9:
            return str(int(round(x)))
        return str(x)

    s = canonicalize_token(x)
    if s == "":
        return ""
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_multi_answer(x) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if bool(x) else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if np.isfinite(x) and abs(x - int(round(x))) < 1e-9:
            return str(int(round(x)))
        return str(x)

    raw = _nfkc(str(x)).strip()
    if raw == "":
        return ""
    raw_low = raw.lower().strip()
    if raw_low in MISSING_MARKERS:
        return ""

    raw = raw.replace("·", ",").replace("ㆍ", ",").replace("•", ",")
    parts = [p.strip() for p in DELIM_PATTERN.split(raw) if p.strip()]

    normed = []
    seen = set()
    for p in parts:
        p2 = canonicalize_token(p)
        if p2 == "":
            continue
        key = p2.lower()
        if key in seen:
            continue
        seen.add(key)
        normed.append(p2)

    if len(normed) == 0:
        c = canonicalize_token(raw)
        return c

    return " | ".join(normed)

def infer_multi_answer_cols(df: pd.DataFrame, cols):
    multi = []
    for c in cols:
        if df[c].dtype != "object":
            continue
        s = df[c].dropna().astype(str)
        if len(s) < 30:
            continue
        delim_frac = s.str.contains(r"[,/|;·•ㆍ]").mean()
        med_len = s.str.len().median()
        uniq = s.nunique()
        if (delim_frac >= 0.10) and (uniq >= 10) and (med_len <= 80):
            multi.append(c)
    return multi

feat_cols = [c for c in train.columns if c in test.columns]
multi_cols = set(infer_multi_answer_cols(train, feat_cols))
force_multi = {
    "certificate_acquisition", "desired_certificate", "desired_job",
    "desired_job_except_data", "expected_domain", "onedayclass_topic",
    "incumbents_company_level", "incumbents_lecture", "interested_company", "major_field"
}
for c in force_multi:
    if c in feat_cols:
        multi_cols.add(c)

def build_row_text(row: pd.Series) -> str:
    segs = []
    for c in feat_cols:
        if c in multi_cols:
            v = normalize_multi_answer(row[c])
        else:
            v = normalize_free_text(row[c])
        if v == "":
            continue
        segs.append(f"{c}: {v}")
    return "\n".join(segs)

train_texts = train.apply(build_row_text, axis=1)
test_texts = test.apply(build_row_text, axis=1)


# =========================
# 6) Transformer load
# =========================
def load_tokenizer_and_model_name():
    last_err = None
    for name in CANDIDATE_MODELS:
        try:
            tok = AutoTokenizer.from_pretrained(name)
            _ = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
            print(f"\n[Transformer] Using: {name}")
            return name, tok
        except Exception as e:
            last_err = e
            print(f"[Transformer] Failed {name}: {type(e).__name__}: {e}")
    raise RuntimeError(f"Transformer load fail: {last_err}")

MODEL_NAME, tokenizer = load_tokenizer_and_model_name()


# =========================
# 7) Dataset / Collate
# =========================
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

def make_collate_fn(tok, max_len):
    def collate(batch):
        if isinstance(batch[0], tuple):
            texts = [b[0] for b in batch]
            labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        else:
            texts = batch
            labels = None

        enc = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt"
        )
        if labels is not None:
            enc["labels"] = labels
        return enc
    return collate

collate_fn = make_collate_fn(tokenizer, MAX_LEN)

@torch.no_grad()
def predict_proba_transformer(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        if "labels" in batch:
            batch = {k: v for k, v in batch.items() if k != "labels"}
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, return_dict=True)
        logits = out.logits
        p1 = torch.softmax(logits, dim=-1)[:, 1]
        probs.append(p1.detach().cpu().numpy())
    return np.concatenate(probs)

def compute_class_weight(y_fold: np.ndarray):
    cnt0 = max(1, int((y_fold == 0).sum()))
    cnt1 = max(1, int((y_fold == 1).sum()))
    w0 = 1.0 / cnt0
    w1 = 1.0 / cnt1
    w_sum = w0 + w1
    return torch.tensor([2.0 * w0 / w_sum, 2.0 * w1 / w_sum], dtype=torch.float32, device=DEVICE)

def train_one_fold_transformer(fold, tr_idx, va_idx, texts, labels, test_texts):
    tr_ds = TextDataset(texts.iloc[tr_idx], labels[tr_idx])
    va_ds = TextDataset(texts.iloc[va_idx], labels[va_idx])
    te_ds = TextDataset(test_texts, None)

    tr_loader = DataLoader(tr_ds, batch_size=TRAIN_BS, shuffle=True, num_workers=0, collate_fn=collate_fn)
    va_loader = DataLoader(va_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn)
    te_loader = DataLoader(te_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(DEVICE)

    class_w = compute_class_weight(labels[tr_idx].astype(int))
    loss_fn = nn.CrossEntropyLoss(weight=class_w)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_update_steps = math.ceil(len(tr_loader) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_update_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_update_steps
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_FP16 and DEVICE.type == "cuda"))

    best_state = None
    best_val_loss = 1e18
    patience_left = PATIENCE

    print(f"\n[Transformer] Fold {fold}/{N_SPLITS} train={len(tr_idx)} valid={len(va_idx)}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(tr_loader, start=1):
            labels_t = batch["labels"].to(DEVICE)
            inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}

            with torch.cuda.amp.autocast(enabled=(USE_FP16 and DEVICE.type == "cuda")):
                out = model(**inputs, return_dict=True)
                loss = loss_fn(out.logits, labels_t)
                loss = loss / GRAD_ACCUM

            scaler.scale(loss).backward()

            if (step % GRAD_ACCUM == 0) or (step == len(tr_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in va_loader:
                labels_t = batch["labels"].to(DEVICE)
                inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}
                out = model(**inputs, return_dict=True)
                vloss = loss_fn(out.logits, labels_t)
                val_losses.append(float(vloss.detach().cpu().item()))
        val_loss = float(np.mean(val_losses))

        va_prob = predict_proba_transformer(model, va_loader, DEVICE)
        f1_grid = -1.0
        for t in np.arange(0.10, 0.901, 0.01):
            f1 = f1_score(labels[va_idx], (va_prob >= t).astype(int), zero_division=0)
            if f1 > f1_grid:
                f1_grid = f1

        print(f"[Transformer] Fold {fold} Epoch {epoch} val_loss={val_loss:.5f} val_f1(best@grid)={f1_grid:.4f}")

        if val_loss + 1e-6 < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[Transformer] Fold {fold} early stop")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    va_prob = predict_proba_transformer(model, va_loader, DEVICE)
    te_prob = predict_proba_transformer(model, te_loader, DEVICE)

    del model, tr_loader, va_loader, te_loader, tr_ds, va_ds, te_ds
    cleanup()

    return va_idx, va_prob, te_prob


# =========================
# 8) Transformer CV
# =========================
oof_tr = np.zeros(len(train), dtype=np.float32)
test_tr_prob = np.zeros(len(test), dtype=np.float32)

print("\n[Transformer] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_texts, y), start=1):
    va_idx2, va_prob, te_prob = train_one_fold_transformer(
        fold, tr_idx, va_idx, train_texts, y, test_texts
    )
    oof_tr[va_idx2] = va_prob.astype(np.float32)
    test_tr_prob += (te_prob.astype(np.float32) / N_SPLITS)


# =========================
# 9) POS_CAP threshold search and cap apply
# =========================
def search_best_threshold_with_cap(y_true, prob, pos_cap=0.70, step=0.0025):
    best_f1 = -1.0
    best_t = 0.5
    best_pos = None

    for t in np.arange(THR_MIN, THR_MAX + 1e-12, step):
        pred = (prob >= t).astype(int)
        pos_rate = float(pred.mean())
        if pos_rate > pos_cap:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if (f1 > best_f1) or (f1 == best_f1 and (best_pos is None or pos_rate < best_pos)):
            best_f1 = float(f1)
            best_t = float(t)
            best_pos = float(pos_rate)

    if best_f1 < 0:
        t = 0.5
        pred = (prob >= t).astype(int)
        return t, float(f1_score(y_true, pred, zero_division=0)), float(pred.mean())

    best_t = max(THR_MIN, min(THR_MAX, best_t))
    return best_t, float(best_f1), float(best_pos)

def apply_cap(prob, thr, pos_cap=0.70):
    pred = (prob >= thr).astype(int)
    pos_rate = float(pred.mean())
    if pos_rate <= pos_cap:
        return pred, float(thr), float(pos_rate)

    n = len(prob)
    k = int(math.floor(pos_cap * n))
    order = np.argsort(-prob)
    pred2 = np.zeros(n, dtype=int)
    if k > 0:
        pred2[order[:k]] = 1
    eff_thr = float(prob[order[k-1]]) if k > 0 else 1.0
    return pred2, eff_thr, float(pred2.mean())


# =========================
# 10) Ensemble alpha and threshold
# =========================
best = {
    "alpha": None,
    "thr": None,
    "f1": -1.0,
    "pos": None
}

print("\n[Ensemble] searching alpha, threshold")
for alpha in ALPHA_GRID:
    prob = alpha * oof_tr + (1.0 - alpha) * oof_cb
    thr, f1, pos = search_best_threshold_with_cap(y, prob, pos_cap=POS_CAP, step=THR_STEP)
    if f1 > best["f1"]:
        best = {"alpha": float(alpha), "thr": float(thr), "f1": float(f1), "pos": float(pos)}

print("\n[Ensemble]")
print(f"best_alpha={best['alpha']:.2f} best_thr={best['thr']:.4f} best_oof_f1={best['f1']:.6f} pos_rate={best['pos']:.4f}")

test_ens_prob = best["alpha"] * test_tr_prob + (1.0 - best["alpha"]) * test_cb_prob
test_pred, eff_thr, final_pos = apply_cap(test_ens_prob, best["thr"], pos_cap=POS_CAP)

out = pd.DataFrame({ID_COL: test_id, TARGET: test_pred.astype(int)})
out.to_csv("submission_v4.csv", index=False)

print("\nSaved: submission_v4.csv")
print(f"final_pos_rate={final_pos:.4f} effective_thr={eff_thr:.6f}")
print(out.head())

np.save("oof_cb_v4.npy", oof_cb)
np.save("oof_tr_v4.npy", oof_tr)
print("Saved: oof_cb_v4.npy, oof_tr_v4.npy")

np.save("test_cb_v4.npy", test_cb_prob)
np.save("test_tr_v4.npy", test_tr_prob)