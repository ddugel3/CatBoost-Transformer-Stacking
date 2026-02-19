# ============================================================
# ultimate_final_v3.py
# 목적
# 1) CatBoost + Transformer (tabular + text serialization)
# 2) OOF 기반 안정적인 threshold 결정 (thr=0 방지)
# 3) Blend + CV Stacking 둘 다 시도하고 OOF F1 더 좋은 쪽 자동 선택
# 4) 학습 안정화 (Transformer: class weight + val loss early stop + AMP)
# ============================================================

import os
import gc
import math
import json
import random
import unicodedata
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
# 0) Config
# ============================================================
SEED = 42
N_SPLITS = 5

TARGET = "completed"
ID_COL = "ID"

MODEL_NAME = "klue/roberta-small"

MAX_LEN = 384

TRAIN_BS = 8
EVAL_BS = 16

EPOCHS = 8
LR = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

GRAD_ACCUM = 2
CLIP_NORM = 1.0

PATIENCE = 2
USE_FP16 = True

THR_MIN = 0.05
THR_MAX = 0.95
THR_STEP = 0.0025

POSRATE_MIN = 0.10
POSRATE_MAX = 0.90


# ============================================================
# 1) Seed / Device
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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
# 2) Utils
# ============================================================
def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s))

def norm_cell(x) -> str:
    if pd.isna(x):
        return ""
    return nfkc(x).replace("\n", " ").strip()

def drop_all_missing_cols(train_df: pd.DataFrame, test_df: pd.DataFrame):
    drop_cols = []
    for c in train_df.columns:
        if train_df[c].isna().all() and test_df[c].isna().all():
            drop_cols.append(c)
    if drop_cols:
        print("Drop all-missing columns:", drop_cols)
        train_df = train_df.drop(columns=drop_cols)
        test_df = test_df.drop(columns=drop_cols)
    return train_df, test_df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        df["prev_cnt"] = df[prev_cols].notna().sum(axis=1)
        df["prev_unique"] = df[prev_cols].astype(str).nunique(axis=1)
    return df

def infer_text_cols(df: pd.DataFrame, max_text_cols: int = 16):
    cand = []
    for c in df.columns:
        if is_object_dtype(df[c]) or is_string_dtype(df[c]):
            s = df[c].fillna("").astype(str)
            avg_len = s.str.len().mean()
            uniq = s.nunique(dropna=False)
            if avg_len >= 15 and uniq >= 10:
                cand.append((c, avg_len))
    cand.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in cand[:max_text_cols]]

def coerce_for_catboost(train_df: pd.DataFrame, test_df: pd.DataFrame):
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in train_df.columns:
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        numeric = pd.to_numeric(combined, errors="coerce")

        if numeric.notna().all():
            med = float(numeric.median())
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(med).astype(float)
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce").fillna(med).astype(float)
        else:
            train_df[col] = train_df[col].fillna("__MISSING__").astype(str)
            test_df[col] = test_df[col].fillna("__MISSING__").astype(str)

    cat_cols = [
        c for c in train_df.columns
        if is_object_dtype(train_df[c]) or is_string_dtype(train_df[c])
    ]
    return train_df, test_df, cat_cols

def safe_best_threshold(y_true: np.ndarray, prob: np.ndarray):
    best_t = 0.5
    best_f1 = -1.0

    candidates = np.arange(THR_MIN, THR_MAX + 1e-9, THR_STEP)

    valid_found = False
    for t in candidates:
        pred = (prob >= t).astype(int)
        pos_rate = pred.mean()
        if pos_rate < POSRATE_MIN or pos_rate > POSRATE_MAX:
            continue
        f1 = f1_score(y_true, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
            valid_found = True

    if valid_found:
        return best_t, float(best_f1)

    for t in candidates:
        pred = (prob >= t).astype(int)
        f1 = f1_score(y_true, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)

    best_t = max(THR_MIN, min(THR_MAX, best_t))
    return best_t, float(best_f1)

def cleanup_torch():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 3) Load data
# ============================================================
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sub = pd.read_csv("sample_submission.csv")

y = train[TARGET].astype(int).values

train_ids = train[ID_COL].values
test_ids = test[ID_COL].values

train = train.drop(columns=[TARGET, ID_COL])
test = test.drop(columns=[ID_COL])

if "generation" in train.columns:
    train = train.drop(columns=["generation"])
    test = test.drop(columns=["generation"])

train, test = drop_all_missing_cols(train, test)

train_fe = add_features(train)
test_fe = add_features(test)

text_cols = infer_text_cols(train_fe)
if len(text_cols) == 0:
    text_cols = infer_text_cols(train)
print("\n[Info] inferred text_cols =", text_cols)

train_cb, test_cb, cat_cols = coerce_for_catboost(train_fe, test_fe)

print("\n[CatBoost] cat_cols =", len(cat_cols), "text_cols =", len(text_cols))


# ============================================================
# 4) CatBoost CV
# ============================================================
def build_cb(seed: int):
    return CatBoostClassifier(
        iterations=5000,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        l2_leaf_reg=6.0,
        subsample=0.9,
        colsample_bylevel=0.9,
        random_strength=1.0,
        verbose=200,
        early_stopping_rounds=600,
        allow_writing_files=False
    )

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_cb = np.zeros(len(train_cb), dtype=np.float32)
test_cb_pred = np.zeros(len(test_cb), dtype=np.float32)

print("\n[CatBoost] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_cb, y), 1):
    print(f"[CatBoost] Fold {fold}/{N_SPLITS}")

    tr_pool = Pool(train_cb.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)
    va_pool = Pool(train_cb.iloc[va_idx], y[va_idx], cat_features=cat_cols)
    te_pool = Pool(test_cb, cat_features=cat_cols)

    model = build_cb(SEED + fold)
    model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

    oof_cb[va_idx] = model.predict_proba(va_pool)[:, 1].astype(np.float32)
    test_cb_pred += model.predict_proba(te_pool)[:, 1].astype(np.float32) / N_SPLITS


# ============================================================
# 5) Transformer text serialization
# ============================================================
feat_cols = train.columns.tolist()

def row_to_text(row):
    parts = []
    for c in feat_cols:
        v = norm_cell(row[c])
        if v == "":
            continue
        parts.append(f"{c}: {v}")
    return "\n".join(parts)

def row_to_text_focus(row):
    parts = []
    use_cols = text_cols if len(text_cols) > 0 else feat_cols
    for c in use_cols:
        if c not in row.index:
            continue
        v = norm_cell(row[c])
        if v == "":
            continue
        parts.append(f"{c}: {v}")
    parts.append(f"prev_cnt: {norm_cell(row.get('prev_cnt', ''))}")
    parts.append(f"prev_unique: {norm_cell(row.get('prev_unique', ''))}")
    return "\n".join([p for p in parts if p.strip() != ""])

train_text = train_fe.apply(row_to_text_focus, axis=1)
test_text = test_fe.apply(row_to_text_focus, axis=1)


# ============================================================
# 6) Transformer CV (stable)
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class TextDS(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = texts.reset_index(drop=True)
        self.labels = labels
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, i):
        if self.labels is None:
            return self.texts[i]
        return self.texts[i], int(self.labels[i])

def collate_fn(batch):
    if isinstance(batch[0], tuple):
        txt, yb = zip(*batch)
        yb = torch.tensor(yb, dtype=torch.long)
    else:
        txt = batch
        yb = None

    enc = tokenizer(
        list(txt),
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    if yb is not None:
        enc["labels"] = yb
    return enc

@torch.no_grad()
def tf_predict(model, loader):
    model.eval()
    probs = []
    for b in loader:
        if "labels" in b:
            b.pop("labels")
        b = {k: v.to(DEVICE) for k, v in b.items()}
        logits = model(**b).logits
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.append(p.detach().cpu().numpy())
    return np.concatenate(probs, axis=0)

def compute_class_weights(y_arr: np.ndarray):
    pos = float((y_arr == 1).sum())
    neg = float((y_arr == 0).sum())
    if pos == 0 or neg == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
    w0 = (pos + neg) / (2.0 * neg)
    w1 = (pos + neg) / (2.0 * pos)
    return torch.tensor([w0, w1], dtype=torch.float32)

oof_tf = np.zeros(len(train_text), dtype=np.float32)
test_tf_pred = np.zeros(len(test_text), dtype=np.float32)

print("\n[Transformer] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_text, y), 1):
    print(f"[Transformer] Fold {fold}/{N_SPLITS}")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    ).to(DEVICE)

    tr_ds = TextDS(train_text.iloc[tr_idx], y[tr_idx])
    va_ds = TextDS(train_text.iloc[va_idx], y[va_idx])
    te_ds = TextDS(test_text, None)

    tr_dl = DataLoader(tr_ds, batch_size=TRAIN_BS, shuffle=True, collate_fn=collate_fn)
    va_dl = DataLoader(va_ds, batch_size=EVAL_BS, shuffle=False, collate_fn=collate_fn)
    te_dl = DataLoader(te_ds, batch_size=EVAL_BS, shuffle=False, collate_fn=collate_fn)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    total_steps = math.ceil(len(tr_dl) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    sched = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    cw = compute_class_weights(y[tr_idx]).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=cw)

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_FP16 and DEVICE.type == "cuda"))

    best_val_loss = 1e18
    best_state = None
    wait = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        running_loss = 0.0
        step_count = 0

        for step, batch in enumerate(tr_dl, 1):
            labels = batch.pop("labels").to(DEVICE)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            with torch.cuda.amp.autocast(enabled=(USE_FP16 and DEVICE.type == "cuda")):
                logits = model(**batch).logits
                loss = loss_fn(logits, labels)
                loss = loss / GRAD_ACCUM

            scaler.scale(loss).backward()
            running_loss += float(loss.detach().cpu().item())
            step_count += 1

            if step % GRAD_ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in va_dl:
                labels = batch.pop("labels").to(DEVICE)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                logits = model(**batch).logits
                vloss = loss_fn(logits, labels)
                val_losses.append(float(vloss.detach().cpu().item()))
        val_loss = float(np.mean(val_losses))

        va_prob = tf_predict(model, va_dl)
        thr_tmp, f1_tmp = safe_best_threshold(y[va_idx], va_prob)

        print(f"[Transformer] Fold {fold} Epoch {epoch} val_loss={val_loss:.5f} val_f1={f1_tmp:.4f} thr={thr_tmp:.4f}")

        if val_loss + 1e-6 < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            wait = PATIENCE
        else:
            wait -= 1
            if wait <= 0:
                print(f"[Transformer] Fold {fold} early stop")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    oof_tf[va_idx] = tf_predict(model, va_dl).astype(np.float32)
    test_tf_pred += tf_predict(model, te_dl).astype(np.float32) / N_SPLITS

    del model
    cleanup_torch()


# ============================================================
# 7) Ensemble A: OOF alpha blend + global threshold
# ============================================================
def search_blend(oof_a, oof_b, y_true):
    best = {
        "f1": -1.0,
        "alpha": 0.5,
        "thr": 0.5,
        "pos_rate": 0.0
    }

    for alpha in np.arange(0.0, 1.0001, 0.02):
        blend = alpha * oof_a + (1.0 - alpha) * oof_b
        thr, f1v = safe_best_threshold(y_true, blend)
        pred = (blend >= thr).astype(int)
        pos_rate = float(pred.mean())
        if f1v > best["f1"]:
            best = {
                "f1": float(f1v),
                "alpha": float(alpha),
                "thr": float(thr),
                "pos_rate": float(pos_rate)
            }
    return best

blend_best = search_blend(oof_cb, oof_tf, y)
print("\n[Blend] best =", blend_best)

alpha = blend_best["alpha"]
blend_oof = alpha * oof_cb + (1.0 - alpha) * oof_tf
blend_test = alpha * test_cb_pred + (1.0 - alpha) * test_tf_pred

blend_thr, blend_f1 = safe_best_threshold(y, blend_oof)
print("[Blend] final thr =", blend_thr, "oof_f1 =", blend_f1)


# ============================================================
# 8) Ensemble B: CV Stacking (logistic) + global threshold
# ============================================================
X_oof = np.vstack([oof_cb, oof_tf]).T.astype(np.float32)
X_test = np.vstack([test_cb_pred, test_tf_pred]).T.astype(np.float32)

meta_oof = np.zeros(len(X_oof), dtype=np.float32)
meta_test = np.zeros(len(X_test), dtype=np.float32)

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_oof, y), 1):
    meta = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        C=1.0,
        solver="lbfgs"
    )
    meta.fit(X_oof[tr_idx], y[tr_idx])

    meta_oof[va_idx] = meta.predict_proba(X_oof[va_idx])[:, 1].astype(np.float32)
    meta_test += meta.predict_proba(X_test)[:, 1].astype(np.float32) / N_SPLITS

stack_thr, stack_f1 = safe_best_threshold(y, meta_oof)
print("\n[Stack] thr =", stack_thr, "oof_f1 =", stack_f1)


# ============================================================
# 9) Choose best by OOF
# ============================================================
if blend_f1 >= stack_f1:
    chosen = "blend"
    final_prob_test = blend_test
    final_thr = blend_thr
else:
    chosen = "stack"
    final_prob_test = meta_test
    final_thr = stack_thr

print("\n[FINAL] choose =", chosen, "thr =", final_thr)


# ============================================================
# 10) Save submissions
# ============================================================
sub_blend = sub.copy()
sub_blend[TARGET] = (blend_test >= blend_thr).astype(int)
sub_blend.to_csv("submission_v3_blend.csv", index=False)

sub_stack = sub.copy()
sub_stack[TARGET] = (meta_test >= stack_thr).astype(int)
sub_stack.to_csv("submission_v3_stack.csv", index=False)

sub_best = sub.copy()
sub_best[TARGET] = (final_prob_test >= final_thr).astype(int)
sub_best.to_csv("submission_v3_best.csv", index=False)

print("Saved: submission_v3_blend.csv")
print("Saved: submission_v3_stack.csv")
print("Saved: submission_v3_best.csv")
print(sub_best.head())

# Optional: save OOF for later analysis
np.save("oof_cb_v3.npy", oof_cb)
np.save("oof_tf_v3.npy", oof_tf)
np.save("oof_blend_v3.npy", blend_oof)
np.save("oof_stack_v3.npy", meta_oof)
print("Saved: oof_*.npy")