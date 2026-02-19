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

# --- Determinism / cache ---
CACHE_DIR = Path("./cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FOLD_CACHE_PATH = CACHE_DIR / f"folds_seed{SEED}_k{N_SPLITS}.npz"
OOF_SAVE_PREFIX = CACHE_DIR / "oof_v8"  # .npz로 저장됨

# Transformer compute knobs
MAX_LEN = 384
TRAIN_BS = 8
EVAL_BS = 16
EPOCHS = 6
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
GRAD_ACCUM = 2
CLIP_NORM = 1.0
PATIENCE = 2

# threshold 탐색
THR_STEP = 0.0025

# 최종 예측 양성비: train 양성비 기반으로 탐색 (pos_cap 대신 target_pos)
TARGET_POS_MULTS = [1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30]
TARGET_POS_MIN = 0.05
TARGET_POS_MAX = 0.80

# 텍스트 노이즈 절단 (C)
MAX_TEXT_COLS = 16          # 결측률 낮은 컬럼 위주로 최대 N개만 사용
DROP_MISS_RATE_OVER = 0.85  # 결측률이 이 이상이면 텍스트에서 제외
USE_SHORT_COLNAME = True    # 컬럼명 토큰 줄이기 위해 c01,c02 사용

# CatBoost
CB_USE_TWO_MODELS = True


# =========================
# 1) Seed / Determinism / Device
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(SEED)

# 재현성 강화 (주의: 일부 환경에서 완전 결정론이 100% 보장되진 않지만 변동 크게 줄어듦)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()
print("DEVICE =", DEVICE)


# =========================
# 2) Load
# =========================
train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)
sub = pd.read_csv(SUB_PATH)

y = train_raw[TARGET].astype(int).values
train_id = train_raw[ID_COL].values
test_id = test_raw[ID_COL].values

train = train_raw.drop(columns=[TARGET, ID_COL])
test = test_raw.drop(columns=[ID_COL])

# generation은 제거
if "generation" in train.columns:
    train = train.drop(columns=["generation"])
    test = test.drop(columns=["generation"])

train_pos = float(y.mean())
print(f"[Config] train_pos_rate={train_pos:.4f}")


# =========================
# 3) Common feature eng for CatBoost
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
        # nunique 전에 NaN이 str("nan")으로 들어가는 것 방지 위해 fillna
        train_df["prev_unique_cnt"] = train_df[prev_cols].fillna("__MISSING__").astype(str).nunique(axis=1)
        test_df["prev_unique_cnt"] = test_df[prev_cols].fillna("__MISSING__").astype(str).nunique(axis=1)

    class_cols = [c for c in train_df.columns if c.startswith("class")]
    if class_cols:
        train_df["class_unique_cnt"] = train_df[class_cols].fillna("__MISSING__").astype(str).nunique(axis=1)
        test_df["class_unique_cnt"] = test_df[class_cols].fillna("__MISSING__").astype(str).nunique(axis=1)

    return train_df, test_df

train_cb, test_cb = add_features(train, test)


# =========================
# 4) CatBoost preprocessing: numeric if pure numeric else categorical
# =========================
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
            # 전부 NaN인 컬럼 대비
            if pd.isna(med):
                med = 0.0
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
# 5) Folds: cache & reuse (A)
# =========================
def build_or_load_folds(X, y, cache_path: Path):
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        folds = data["folds"].tolist()
        print(f"[Folds] loaded: {cache_path}")
        return folds

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for tr_idx, va_idx in skf.split(X, y):
        folds.append((tr_idx, va_idx))
    np.savez_compressed(cache_path, folds=np.array(folds, dtype=object))
    print(f"[Folds] saved: {cache_path}")
    return folds

folds = build_or_load_folds(train_cb, y, FOLD_CACHE_PATH)


# =========================
# 6) CatBoost training
# =========================
def build_model_a(seed):
    return CatBoostClassifier(
        iterations=8000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=10,
        random_strength=1.0,
        bootstrap_type="Bayesian",   # bagging_temperature 사용을 위해 명시
        bagging_temperature=0.5,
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
        bootstrap_type="Bayesian",
        bagging_temperature=0.8,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=500,
        allow_writing_files=False
    )

oof_cb = np.zeros(len(train_cb), dtype=float)
test_cb_prob = np.zeros(len(test_cb), dtype=float)

print("\n[CatBoost] CV start")
for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
    print(f"\n[CatBoost] Fold {fold}/{N_SPLITS}")

    X_tr, X_va = train_cb.iloc[tr_idx], train_cb.iloc[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]

    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
    va_pool = Pool(X_va, y_va, cat_features=cat_cols)
    te_pool = Pool(test_cb, cat_features=cat_cols)

    m1 = build_model_a(SEED + fold * 11)

    if CB_USE_TWO_MODELS:
        m2 = build_model_b(SEED + fold * 17)

        m1.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        p1_va = m1.predict_proba(va_pool)[:, 1]
        p1_te = m1.predict_proba(te_pool)[:, 1]

        m2.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        p2_va = m2.predict_proba(va_pool)[:, 1]
        p2_te = m2.predict_proba(te_pool)[:, 1]

        p_va = 0.5 * (p1_va + p2_va)
        p_te = 0.5 * (p1_te + p2_te)
    else:
        m1.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        p_va = m1.predict_proba(va_pool)[:, 1]
        p_te = m1.predict_proba(te_pool)[:, 1]

    oof_cb[va_idx] = p_va
    test_cb_prob += p_te / N_SPLITS


# =========================
# 7) Transformer: tabular -> text serialization (C)
# =========================
MISSING_MARKERS = {
    "", " ", "  ", "\t", "\n", "\r",
    "nan", "none", "null", "n/a", "na",
    ".", "-", "–", "—", "_", "x"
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

# 공통 컬럼
feat_cols_all = [c for c in train.columns if c in test.columns]

# 결측률 기준으로 텍스트 컬럼 후보 줄이기
miss_rate = train[feat_cols_all].isna().mean().sort_values(ascending=True)
keep_by_missing = miss_rate[miss_rate <= DROP_MISS_RATE_OVER].index.tolist()

# 멀티 응답 컬럼 추론 + 강제 멀티
multi_cols = set(infer_multi_answer_cols(train, keep_by_missing))
force_multi = {
    "certificate_acquisition", "desired_certificate", "desired_job",
    "desired_job_except_data", "expected_domain", "onedayclass_topic",
    "incumbents_company_level", "incumbents_lecture", "interested_company", "major_field"
}
for c in force_multi:
    if c in keep_by_missing:
        multi_cols.add(c)

# 최종 텍스트 컬럼 선정: (1) 멀티 컬럼 우선 + (2) 결측률 낮은 컬럼로 채우기
chosen = []
for c in keep_by_missing:
    if c in multi_cols:
        chosen.append(c)
# 나머지 채우기
for c in keep_by_missing:
    if c in chosen:
        continue
    chosen.append(c)
feat_cols = chosen[:MAX_TEXT_COLS]

# 컬럼명 축약 매핑
if USE_SHORT_COLNAME:
    col2short = {c: f"c{idx:02d}" for idx, c in enumerate(feat_cols, start=1)}
else:
    col2short = {c: c for c in feat_cols}

print(f"[Text] feat_cols_all={len(feat_cols_all)} -> keep_by_missing={len(keep_by_missing)} -> final_feat_cols={len(feat_cols)} multi_cols={len(multi_cols)}")

def build_row_text(row: pd.Series) -> str:
    segs = []
    for c in feat_cols:
        if c in multi_cols:
            v = normalize_multi_answer(row[c])
        else:
            v = normalize_free_text(row[c])
        if v == "":
            continue
        segs.append(f"{col2short[c]}: {v}")
    return "\n".join(segs)

train_texts = train.apply(build_row_text, axis=1)
test_texts = test.apply(build_row_text, axis=1)


# =========================
# 8) Transformer model loading
# =========================
CANDIDATE_MODELS = [
    "klue/roberta-small",
    "klue/roberta-base",
    "beomi/KcELECTRA-base",
    "xlm-roberta-base",
]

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
# 9) Dataset / Collate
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

def train_one_fold_transformer(fold, tr_idx, va_idx, texts, labels, test_texts):
    tr_ds = TextDataset(texts.iloc[tr_idx], labels[tr_idx])
    va_ds = TextDataset(texts.iloc[va_idx], labels[va_idx])
    te_ds = TextDataset(test_texts, None)

    # DataLoader deterministic-ish: generator 고정
    g = torch.Generator()
    g.manual_seed(SEED + 1000 + fold)

    tr_loader = DataLoader(
        tr_ds, batch_size=TRAIN_BS, shuffle=True, num_workers=0,
        collate_fn=collate_fn, generator=g
    )
    va_loader = DataLoader(
        va_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn
    )
    te_loader = DataLoader(
        te_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn
    )

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(DEVICE)

    # 클래스 가중치
    y_tr = labels[tr_idx].astype(int)
    cnt0 = max(1, int((y_tr == 0).sum()))
    cnt1 = max(1, int((y_tr == 1).sum()))
    w0 = 1.0 / cnt0
    w1 = 1.0 / cnt1
    w_sum = w0 + w1
    class_w = torch.tensor([2.0 * w0 / w_sum, 2.0 * w1 / w_sum], dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_w)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_update_steps = math.ceil(len(tr_loader) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_update_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_update_steps
    )

    best_state = None
    best_f1 = -1.0
    patience_left = PATIENCE

    print(f"\n[Transformer] Fold {fold} train={len(tr_idx)} valid={len(va_idx)}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(tr_loader):
            labels_t = batch["labels"].to(DEVICE)
            inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}
            out = model(**inputs, return_dict=True)
            loss = loss_fn(out.logits, labels_t) / GRAD_ACCUM
            loss.backward()

            if ((step + 1) % GRAD_ACCUM == 0) or (step + 1 == len(tr_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # epoch 끝나고 fold 내부 대충 threshold grid로 f1 체크 (early stop용)
        va_prob = predict_proba_transformer(model, va_loader, DEVICE)
        best_local = -1.0
        for t in np.arange(0.05, 0.951, 0.01):
            f1 = f1_score(labels[va_idx], (va_prob >= t).astype(int), zero_division=0)
            if f1 > best_local:
                best_local = f1

        print(f"[Transformer] Fold {fold} Epoch {epoch} val_f1(best@grid)={best_local:.4f}")

        if best_local > best_f1:
            best_f1 = best_local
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

    # cleanup
    del tr_loader, va_loader, te_loader, tr_ds, va_ds, te_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return va_idx, va_prob, te_prob


# =========================
# 10) Transformer CV
# =========================
oof_tr = np.zeros(len(train), dtype=float)
test_tr_prob = np.zeros(len(test), dtype=float)

print("\n[Transformer] CV start")
for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
    va_idx2, va_prob, te_prob = train_one_fold_transformer(
        fold, tr_idx, va_idx, train_texts, y, test_texts
    )
    oof_tr[va_idx2] = va_prob
    test_tr_prob += te_prob / N_SPLITS


# =========================
# 11) Stacking meta model (B)
# =========================
def stack_oof_and_test(oof_a, oof_b, test_a, test_b, folds):
    X = np.vstack([oof_a, oof_b]).T
    X_test = np.vstack([test_a, test_b]).T

    oof_meta = np.zeros(len(oof_a), dtype=float)
    test_meta = np.zeros(len(test_a), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        # meta는 단순/강건하게
        meta = LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            random_state=SEED + 777 + fold,
            class_weight="balanced"
        )
        meta.fit(X_tr, y_tr)

        oof_meta[va_idx] = meta.predict_proba(X_va)[:, 1]
        test_meta += meta.predict_proba(X_test)[:, 1] / N_SPLITS

    return oof_meta, test_meta

oof_meta, test_meta_prob = stack_oof_and_test(oof_cb, oof_tr, test_cb_prob, test_tr_prob, folds)


# =========================
# 12) Threshold search with target positive rate
# =========================
def threshold_for_target_pos(prob, target_pos):
    # 상위 target_pos 비율만 1로 만드는 방식 (안정적)
    n = len(prob)
    k = int(round(target_pos * n))
    k = max(0, min(n, k))
    if k == 0:
        return 1.0
    order = np.argsort(-prob)
    thr = float(prob[order[k - 1]])
    return thr

def apply_threshold(prob, thr):
    return (prob >= thr).astype(int)

def pick_best_by_target_pos(y_true, prob, train_pos):
    best = {"f1": -1.0, "thr": 0.5, "pos": None, "target_pos": None}
    for m in TARGET_POS_MULTS:
        target_pos = train_pos * m
        target_pos = max(TARGET_POS_MIN, min(TARGET_POS_MAX, target_pos))
        thr = threshold_for_target_pos(prob, target_pos)
        pred = apply_threshold(prob, thr)
        pos = float(pred.mean())
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best["f1"]:
            best = {"f1": float(f1), "thr": float(thr), "pos": float(pos), "target_pos": float(target_pos)}
    return best

best_cb = pick_best_by_target_pos(y, oof_cb, train_pos)
best_tr = pick_best_by_target_pos(y, oof_tr, train_pos)
best_meta = pick_best_by_target_pos(y, oof_meta, train_pos)

print("\n=====================")
print(f"[OOF] CatBoost      best_f1={best_cb['f1']:.6f} pos={best_cb['pos']:.4f} thr={best_cb['thr']:.6f} target_pos={best_cb['target_pos']:.4f}")
print(f"[OOF] Transformer   best_f1={best_tr['f1']:.6f} pos={best_tr['pos']:.4f} thr={best_tr['thr']:.6f} target_pos={best_tr['target_pos']:.4f}")
print(f"[OOF] StackingMeta  best_f1={best_meta['f1']:.6f} pos={best_meta['pos']:.4f} thr={best_meta['thr']:.6f} target_pos={best_meta['target_pos']:.4f}")
print("=====================")

# 최종은 meta 사용 (B)
# =========================
# 12.5) Dense threshold sweep (submit candidates)
# =========================
base_thr = float(best_meta["thr"])  # 예: 0.498777
thr_min = base_thr - 0.00045
thr_max = base_thr + 0.00045
step = 0.0001

thr_list = np.round(np.arange(thr_min, thr_max + 1e-12, step), 6).tolist()
print("[DenseSweep] base_thr=", base_thr)
print("[DenseSweep] candidates=", len(thr_list), "from", thr_list[0], "to", thr_list[-1])

# 파일명 prefix
prefix = "submission_ultimate_v12_stack_v3_dense"

for thr in thr_list:
    pred = apply_threshold(test_meta_prob, thr)
    out = pd.DataFrame({ID_COL: test_id, TARGET: pred.astype(int)})
    out_path = f"{prefix}_thr_{thr:.6f}.csv"
    out.to_csv(out_path, index=False)
    print(f"[Saved] {out_path}  pos_rate={pred.mean():.4f} thr={thr:.6f}")

# (원하면) 대표 1개도 같이 저장
final_thr = base_thr
test_pred = apply_threshold(test_meta_prob, final_thr)
out = pd.DataFrame({ID_COL: test_id, TARGET: test_pred.astype(int)})
out_path = "submission_ultimate_v12_stack_v3.csv"
out.to_csv(out_path, index=False)
print(f"[Saved-main] {out_path}  pos_rate={test_pred.mean():.4f} thr={final_thr:.6f}")

# =========================
# 13) Save OOF/Test probs (A)
# =========================
np.savez_compressed(
    str(OOF_SAVE_PREFIX) + ".npz",
    oof_cb=oof_cb,
    oof_tr=oof_tr,
    oof_meta=oof_meta,
    test_cb_prob=test_cb_prob,
    test_tr_prob=test_tr_prob,
    test_meta_prob=test_meta_prob,
    feat_cols=np.array(feat_cols, dtype=object),
    multi_cols=np.array(sorted(list(multi_cols)), dtype=object),
    col2short=np.array(list(col2short.items()), dtype=object),
    folds=np.array(folds, dtype=object),
)

print(f"\nSaved: {out_path}")
print(f"[Final] pos_rate={float(test_pred.mean()):.4f} thr={final_thr:.6f}")
print(out.head())