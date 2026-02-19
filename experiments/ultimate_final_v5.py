# ============================================================
# ultimate_final_v5.py
# 목표
# 1) 강한 전처리(범주형 표준화 + 다중응답 정규화)
# 2) OOF count/target 통계 피처(누수 방지)
# 3) CatBoost + TFIDF(LogReg) + Transformer 3모델
# 4) OOF 기반 blend/stack + threshold 탐색(thr=0 방지)
# 5) submission 생성 + oof 저장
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
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse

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

# CatBoost
CB_USE_GPU = True
CB_ITER = 12000
CB_ESR = 800

# TFIDF + LogisticRegression
TFIDF_MIN_DF = 2
TFIDF_MAX_FEATURES = 200000
TFIDF_C = 6.0

# Transformer
MODEL_CANDIDATES = [
    "klue/roberta-base",
    "beomi/KcELECTRA-base",
    "klue/roberta-small",
]
MAX_LEN = 384
TRAIN_BS = 16
EVAL_BS = 32
EPOCHS = 5
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
GRAD_ACCUM = 2
CLIP_NORM = 1.0
PATIENCE = 2
USE_FP16 = True

# 앙상블
POS_CAP = 0.70
THR_STEP = 0.0025

# thr=0 같은 망가진 탐색 방지용 제약
THR_MIN = 0.05
THR_MAX = 0.95
POS_MIN = 0.05
POS_MAX = 0.95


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


# =========================
# 2) Load
# =========================
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sub = pd.read_csv(SUB_PATH)

y = train[TARGET].astype(int).values
train_id = train[ID_COL].values
test_id = test[ID_COL].values

train = train.drop(columns=[TARGET, ID_COL], errors="ignore")
test = test.drop(columns=[ID_COL], errors="ignore")

# 누수 가능성 컬럼 제거
if "generation" in train.columns:
    train = train.drop(columns=["generation"], errors="ignore")
    test = test.drop(columns=["generation"], errors="ignore")

# train/test 공통 컬럼만 사용
common_cols = [c for c in train.columns if c in test.columns]
train = train[common_cols].copy()
test = test[common_cols].copy()

# all missing 컬럼 제거
all_missing = [c for c in common_cols if train[c].isna().all() and test[c].isna().all()]
if all_missing:
    print("Drop all-missing columns:", all_missing)
    train.drop(columns=all_missing, inplace=True)
    test.drop(columns=all_missing, inplace=True)
    common_cols = [c for c in train.columns]


# =========================
# 3) Strong normalization utilities
# =========================
MISSING_MARKERS = {
    "", " ", "  ", "\t", "\n", "\r",
    "nan", "none", "null", "n/a", "na",
    ".", "_"
}
NONE_EQUIV = {
    "없음", "없습니다", "없어요", "없다", "해당없음", "해당 없음",
    "딱히 없음", "아직 없음", "아직없음", "무", "무응답", "미응답",
    "x", "X"
}

DELIM_PATTERN = re.compile(r"[,/|;·•ㆍ]+")

def _nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)

def _clean_ws(s: str) -> str:
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def canonicalize_token(x) -> str:
    if pd.isna(x):
        return ""
    s = _nfkc(str(x)).strip()
    if s == "":
        return ""
    s_low = s.lower().strip()
    if s_low in MISSING_MARKERS:
        return ""
    if s in NONE_EQUIV or s_low in NONE_EQUIV:
        return "없음"
    return _clean_ws(s)

def normalize_free_text(x) -> str:
    s = canonicalize_token(x)
    return s

def normalize_multi_answer(x) -> str:
    if pd.isna(x):
        return ""
    raw = _nfkc(str(x)).strip()
    if raw == "":
        return ""
    raw_low = raw.lower().strip()
    if raw_low in MISSING_MARKERS:
        return ""

    # 구분자 통일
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
        return canonicalize_token(raw)

    # 순서 노이즈 제거를 위해 정렬
    normed = sorted(normed, key=lambda z: z.lower())
    return " | ".join(normed)

def infer_multi_answer_cols(df: pd.DataFrame, cols):
    multi = []
    for c in cols:
        if df[c].dtype != "object":
            continue
        s = df[c].dropna().astype(str)
        if len(s) < 50:
            continue
        delim_frac = s.str.contains(r"[,/|;·•ㆍ]").mean()
        uniq = s.nunique()
        med_len = s.str.len().median()
        if (delim_frac >= 0.10) and (uniq >= 10) and (med_len <= 120):
            multi.append(c)
    return multi

def infer_text_cols(df: pd.DataFrame, cols):
    # 서술형 또는 리스트형 후보
    text = []
    for c in cols:
        if df[c].dtype != "object":
            continue
        s = df[c].dropna().astype(str)
        if len(s) < 50:
            continue
        uniq = s.nunique()
        med_len = s.str.len().median()
        p90 = s.str.len().quantile(0.9)
        delim_frac = s.str.contains(r"[,/|;·•ㆍ]").mean()
        # 길이가 어느 정도 있거나, 구분자가 많거나, 고유값이 충분히 많으면 텍스트 후보
        if (p90 >= 25) or (delim_frac >= 0.15) or (uniq >= 50 and med_len >= 8):
            text.append(c)
    return text


# =========================
# 4) Column typing
# =========================
all_cols = list(train.columns)

# 다중응답 강제 포함 후보
force_multi = {
    "certificate_acquisition", "desired_certificate", "desired_job",
    "desired_job_except_data", "expected_domain", "onedayclass_topic",
    "incumbents_company_level", "incumbents_lecture", "interested_company", "major_field"
}
multi_cols = set(infer_multi_answer_cols(train, all_cols))
for c in force_multi:
    if c in all_cols:
        multi_cols.add(c)

text_cols = set(infer_text_cols(train, all_cols))
# 텍스트는 multi_cols 포함
text_cols |= multi_cols

# catboost용 카테고리 후보
cat_candidate_cols = [c for c in all_cols if train[c].dtype == "object"]

print(f"\n[Cols] total={len(all_cols)} text_cols={len(text_cols)} multi_cols={len(multi_cols)} cat_candidates={len(cat_candidate_cols)}")


# =========================
# 5) Build text for TFIDF/Transformer
# =========================
def build_row_text(row: pd.Series) -> str:
    segs = []
    for c in all_cols:
        if c not in text_cols:
            continue
        if c in multi_cols:
            v = normalize_multi_answer(row[c])
        else:
            v = normalize_free_text(row[c])
        if v == "":
            continue
        segs.append(f"{c}: {v}")
    return "\n".join(segs)

train_text = train.apply(build_row_text, axis=1)
test_text = test.apply(build_row_text, axis=1)


# =========================
# 6) Tabular preprocessing for CatBoost
#    + count encoding
#    + OOF target mean encoding (smoothing)
# =========================
def coerce_numeric_else_str(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in train_df.columns:
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        # 수치 가능 여부 판단
        numeric = pd.to_numeric(combined, errors="coerce")
        # non-null 중 숫자 변환 실패가 있으면 범주형으로 간주
        has_non_numeric = combined.notna() & numeric.isna()

        if not has_non_numeric.any():
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")
            med = train_df[col].median()
            train_df[col] = train_df[col].fillna(med)
            test_df[col] = test_df[col].fillna(med)
        else:
            # 문자열 표준화
            train_df[col] = train_df[col].map(canonicalize_token).replace("", "__MISSING__")
            test_df[col] = test_df[col].map(canonicalize_token).replace("", "__MISSING__")
            train_df[col] = train_df[col].astype(str)
            test_df[col] = test_df[col].astype(str)

    return train_df, test_df

def add_basic_tab_features(df):
    df = df.copy()
    # previous_class_* 계열
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        df["prev_cnt"] = df[prev_cols].notna().sum(axis=1)
        df["prev_unique"] = df[prev_cols].astype(str).nunique(axis=1)

    # class* 계열
    class_cols = [c for c in df.columns if c.startswith("class")]
    if class_cols:
        df["class_unique"] = df[class_cols].astype(str).nunique(axis=1)

    # 텍스트 관련 길이 피처
    for c in (text_cols & set(df.columns)):
        s = df[c].astype(str)
        df[f"{c}__len"] = s.map(lambda x: len(x) if x != "__MISSING__" else 0)
        df[f"{c}__tok"] = s.map(lambda x: x.count("|") + 1 if ("|" in x and x != "__MISSING__") else (1 if x != "__MISSING__" else 0))

    return df

def count_encode(train_df, test_df, cat_cols):
    train_df = train_df.copy()
    test_df = test_df.copy()
    for c in cat_cols:
        vc = pd.concat([train_df[c], test_df[c]], axis=0).value_counts(dropna=False)
        train_df[f"{c}__cnt"] = train_df[c].map(vc).fillna(0).astype(np.float32)
        test_df[f"{c}__cnt"] = test_df[c].map(vc).fillna(0).astype(np.float32)
    return train_df, test_df

def oof_target_mean_encode(train_df, test_df, y, cat_cols, n_splits=5, seed=42, smooth=20.0):
    train_df = train_df.copy()
    test_df = test_df.copy()

    skf_local = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    global_mean = float(np.mean(y))

    for c in cat_cols:
        oof_col = np.zeros(len(train_df), dtype=np.float32)

        # test는 전체 train 기반으로 인코딩
        stats_full = train_df[[c]].copy()
        stats_full["y"] = y
        grp = stats_full.groupby(c)["y"].agg(["mean", "count"])
        enc_test = (grp["mean"] * grp["count"] + global_mean * smooth) / (grp["count"] + smooth)
        test_df[f"{c}__te"] = test_df[c].map(enc_test).fillna(global_mean).astype(np.float32)

        # OOF
        for tr_idx, va_idx in skf_local.split(train_df, y):
            tr_part = train_df.iloc[tr_idx][[c]].copy()
            tr_part["y"] = y[tr_idx]
            grp2 = tr_part.groupby(c)["y"].agg(["mean", "count"])
            enc = (grp2["mean"] * grp2["count"] + global_mean * smooth) / (grp2["count"] + smooth)
            oof_col[va_idx] = train_df.iloc[va_idx][c].map(enc).fillna(global_mean).astype(np.float32)

        train_df[f"{c}__te"] = oof_col

    return train_df, test_df

train_cb = add_basic_tab_features(train)
test_cb = add_basic_tab_features(test)
train_cb, test_cb = coerce_numeric_else_str(train_cb, test_cb)

cat_cols = [c for c in train_cb.columns if is_object_dtype(train_cb[c]) or is_string_dtype(train_cb[c])]
print(f"\n[CatBoost] cat_cols={len(cat_cols)}")

# count encoding + oof target mean encoding
train_cb, test_cb = count_encode(train_cb, test_cb, cat_cols)
train_cb, test_cb = oof_target_mean_encode(train_cb, test_cb, y, cat_cols, n_splits=N_SPLITS, seed=SEED, smooth=30.0)

# 다시 cat_cols 갱신 (추가된 __cnt/__te 는 numeric)
cat_cols = [c for c in train_cb.columns if is_object_dtype(train_cb[c]) or is_string_dtype(train_cb[c])]


# =========================
# 7) CatBoost CV (2 모델 평균)
# =========================
def build_cb_a(seed):
    params = dict(
        iterations=CB_ITER,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=10,
        random_strength=1.0,
        bagging_temperature=0.6,
        subsample=0.8,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=CB_ESR,
        allow_writing_files=False
    )
    if CB_USE_GPU and torch.cuda.is_available():
        params["task_type"] = "GPU"
    return CatBoostClassifier(**params)

def build_cb_b(seed):
    params = dict(
        iterations=CB_ITER,
        learning_rate=0.02,
        depth=5,
        l2_leaf_reg=15,
        random_strength=1.5,
        bagging_temperature=0.8,
        subsample=0.85,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=CB_ESR,
        allow_writing_files=False
    )
    if CB_USE_GPU and torch.cuda.is_available():
        params["task_type"] = "GPU"
    return CatBoostClassifier(**params)

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_cb = np.zeros(len(train_cb), dtype=np.float32)
test_cb_prob = np.zeros(len(test_cb), dtype=np.float32)

print("\n[CatBoost] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_cb, y), start=1):
    print(f"\n[CatBoost] Fold {fold}/{N_SPLITS}")

    tr_pool = Pool(train_cb.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)
    va_pool = Pool(train_cb.iloc[va_idx], y[va_idx], cat_features=cat_cols)
    te_pool = Pool(test_cb, cat_features=cat_cols)

    m1 = build_cb_a(SEED + fold * 11)
    m2 = build_cb_b(SEED + fold * 17)

    m1.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    p1_va = m1.predict_proba(va_pool)[:, 1]
    p1_te = m1.predict_proba(te_pool)[:, 1]

    m2.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    p2_va = m2.predict_proba(va_pool)[:, 1]
    p2_te = m2.predict_proba(te_pool)[:, 1]

    p_va = 0.5 * (p1_va + p2_va)
    p_te = 0.5 * (p1_te + p2_te)

    oof_cb[va_idx] = p_va.astype(np.float32)
    test_cb_prob += (p_te / N_SPLITS).astype(np.float32)


# =========================
# 8) TFIDF + LogisticRegression (char ngram 중심)
# =========================
def tfidf_train_oof(train_text, test_text, y):
    # 한국어는 word tokenizer가 애매한 경우가 많아서 char ngram이 강한 편
    vec_char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=TFIDF_MIN_DF,
        max_features=TFIDF_MAX_FEATURES,
    )
    vec_word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=TFIDF_MIN_DF,
        max_features=TFIDF_MAX_FEATURES // 4,
        token_pattern=r"(?u)\b\w+\b",
    )

    Xc_tr = vec_char.fit_transform(train_text)
    Xc_te = vec_char.transform(test_text)
    Xw_tr = vec_word.fit_transform(train_text)
    Xw_te = vec_word.transform(test_text)

    X_tr = sparse.hstack([Xc_tr, Xw_tr]).tocsr()
    X_te = sparse.hstack([Xc_te, Xw_te]).tocsr()

    oof = np.zeros(len(train_text), dtype=np.float32)
    te_prob = np.zeros(len(test_text), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        clf = LogisticRegression(
            C=TFIDF_C,
            max_iter=2000,
            class_weight="balanced",
            n_jobs=-1,
            solver="saga"
        )
        clf.fit(X_tr[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_tr[va_idx])[:, 1].astype(np.float32)
        te_prob += (clf.predict_proba(X_te)[:, 1] / N_SPLITS).astype(np.float32)

    return oof, te_prob

print("\n[TFIDF] start")
oof_tfidf, test_tfidf_prob = tfidf_train_oof(train_text, test_text, y)
print("[TFIDF] done")


# =========================
# 9) Transformer
# =========================
def load_transformer():
    last_err = None
    for name in MODEL_CANDIDATES:
        try:
            tok = AutoTokenizer.from_pretrained(name)
            _ = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
            print(f"\n[Transformer] Using: {name}")
            return name, tok
        except Exception as e:
            last_err = e
            print(f"[Transformer] fail {name}: {type(e).__name__}: {e}")
    raise RuntimeError(f"Transformer load fail: {last_err}")

MODEL_NAME, tokenizer = load_transformer()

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
def tf_predict_proba(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        if "labels" in batch:
            batch = {k: v for k, v in batch.items() if k != "labels"}
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, return_dict=True)
        p1 = torch.softmax(out.logits, dim=-1)[:, 1]
        probs.append(p1.detach().cpu().numpy())
    return np.concatenate(probs)

def train_one_fold_transformer(fold, tr_idx, va_idx, texts, labels, test_texts):
    tr_ds = TextDataset(texts.iloc[tr_idx], labels[tr_idx])
    va_ds = TextDataset(texts.iloc[va_idx], labels[va_idx])
    te_ds = TextDataset(test_texts, None)

    tr_loader = DataLoader(tr_ds, batch_size=TRAIN_BS, shuffle=True, num_workers=0, collate_fn=collate_fn)
    va_loader = DataLoader(va_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn)
    te_loader = DataLoader(te_ds, batch_size=EVAL_BS, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

    # class weight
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

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_FP16 and DEVICE.type == "cuda"))

    best_state = None
    best_score = -1.0
    patience_left = PATIENCE

    print(f"\n[Transformer] Fold {fold}/{N_SPLITS} train={len(tr_idx)} valid={len(va_idx)}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(tr_loader):
            labels_t = batch["labels"].to(DEVICE)
            inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}

            with torch.cuda.amp.autocast(enabled=(USE_FP16 and DEVICE.type == "cuda")):
                out = model(**inputs, return_dict=True)
                loss = loss_fn(out.logits, labels_t) / GRAD_ACCUM

            scaler.scale(loss).backward()

            if ((step + 1) % GRAD_ACCUM == 0) or (step + 1 == len(tr_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        va_prob = tf_predict_proba(model, va_loader, DEVICE)

        # fold 내부 thr 탐색, thr=0 방지 위해 범위 제한 + pos_rate 제약
        best_f1 = -1.0
        best_thr = 0.5
        for t in np.arange(THR_MIN, THR_MAX + 1e-12, 0.01):
            pred = (va_prob >= t).astype(int)
            pos = float(pred.mean())
            if pos < POS_MIN or pos > POS_MAX:
                continue
            f1 = f1_score(labels[va_idx], pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(t)

        print(f"[Transformer] Fold {fold} Epoch {epoch} val_f1={best_f1:.4f} thr={best_thr:.4f}")

        if best_f1 > best_score:
            best_score = best_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[Transformer] Fold {fold} early stop")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    va_prob = tf_predict_proba(model, va_loader, DEVICE)
    te_prob = tf_predict_proba(model, te_loader, DEVICE)

    del tr_loader, va_loader, te_loader, tr_ds, va_ds, te_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return va_idx, va_prob.astype(np.float32), te_prob.astype(np.float32)

print("\n[Transformer] CV start")
oof_tr = np.zeros(len(train), dtype=np.float32)
test_tr_prob = np.zeros(len(test), dtype=np.float32)

for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
    va_idx2, va_prob, te_prob = train_one_fold_transformer(fold, tr_idx, va_idx, train_text, y, test_text)
    oof_tr[va_idx2] = va_prob
    test_tr_prob += te_prob / N_SPLITS


# =========================
# 10) Ensemble utilities
# =========================
def search_best_threshold(y_true, prob, step=0.0025, thr_min=0.05, thr_max=0.95, pos_min=0.05, pos_max=0.95):
    best_f1 = -1.0
    best_t = 0.5
    best_pos = 0.0

    for t in np.arange(thr_min, thr_max + 1e-12, step):
        pred = (prob >= t).astype(int)
        pos = float(pred.mean())
        if pos < pos_min or pos > pos_max:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if (f1 > best_f1) or (f1 == best_f1 and pos < best_pos):
            best_f1 = f1
            best_t = float(t)
            best_pos = pos

    if best_f1 < 0:
        pred = (prob >= 0.5).astype(int)
        return 0.5, f1_score(y_true, pred, zero_division=0), float(pred.mean())

    return best_t, best_f1, best_pos

def apply_pos_cap(prob, thr, pos_cap=0.70):
    pred = (prob >= thr).astype(int)
    pos = float(pred.mean())
    if pos <= pos_cap:
        return pred, float(thr), pos

    n = len(prob)
    k = int(math.floor(pos_cap * n))
    order = np.argsort(-prob)
    pred2 = np.zeros(n, dtype=int)
    if k > 0:
        pred2[order[:k]] = 1
    eff_thr = float(prob[order[k - 1]]) if k > 0 else 1.0
    return pred2, eff_thr, float(pred2.mean())


# =========================
# 11) Blend (3 models) + Stacking
# =========================
print("\n[Ensemble] start")

# 3개 확률을 표준화해서 스태킹이 안정적으로 먹게 한다
X_oof = np.vstack([oof_cb, oof_tfidf, oof_tr]).T
X_test = np.vstack([test_cb_prob, test_tfidf_prob, test_tr_prob]).T

# logistic stacking
meta = LogisticRegression(class_weight="balanced", max_iter=2000, C=8.0)
meta.fit(X_oof, y)
meta_oof = meta.predict_proba(X_oof)[:, 1].astype(np.float32)
meta_te = meta.predict_proba(X_test)[:, 1].astype(np.float32)

t_stack, f1_stack, pos_stack = search_best_threshold(y, meta_oof, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX)
print(f"[Ensemble] stacking oof_f1={f1_stack:.6f} thr={t_stack:.4f} pos={pos_stack:.4f}")

# grid blend (가중치 3개를 거칠게 탐색)
best_blend = {"w": None, "thr": None, "f1": -1.0, "pos": None}
grid = np.arange(0.0, 1.0 + 1e-12, 0.1)
for w1 in grid:
    for w2 in grid:
        w3 = 1.0 - w1 - w2
        if w3 < 0:
            continue
        prob = (w1 * oof_cb + w2 * oof_tfidf + w3 * oof_tr).astype(np.float32)
        thr, f1, pos = search_best_threshold(y, prob, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX)
        if f1 > best_blend["f1"]:
            best_blend = {"w": (float(w1), float(w2), float(w3)), "thr": float(thr), "f1": float(f1), "pos": float(pos)}

print(f"[Ensemble] blend oof_f1={best_blend['f1']:.6f} w(cb,tfidf,tr)={best_blend['w']} thr={best_blend['thr']:.4f} pos={best_blend['pos']:.4f}")

# choose better (보통 스태킹이 안정적인 편)
use_stack = f1_stack >= best_blend["f1"]
if use_stack:
    chosen_name = "stack"
    chosen_oof = meta_oof
    chosen_te = meta_te
    chosen_thr = t_stack
else:
    chosen_name = "blend"
    w1, w2, w3 = best_blend["w"]
    chosen_oof = (w1 * oof_cb + w2 * oof_tfidf + w3 * oof_tr).astype(np.float32)
    chosen_te = (w1 * test_cb_prob + w2 * test_tfidf_prob + w3 * test_tr_prob).astype(np.float32)
    chosen_thr = best_blend["thr"]

print(f"[Ensemble] choose={chosen_name} thr={chosen_thr:.4f}")

# pos cap 적용
test_pred, eff_thr, final_pos = apply_pos_cap(chosen_te, chosen_thr, pos_cap=POS_CAP)
print(f"[Ensemble] final_pos_rate={final_pos:.4f} effective_thr={eff_thr:.6f}")

# =========================
# 12) Save
# =========================
out = pd.DataFrame({ID_COL: test_id, TARGET: test_pred.astype(int)})
save_name = "submission_v5.csv"
out.to_csv(save_name, index=False)

np.save("oof_cb_v5.npy", oof_cb)
np.save("oof_tfidf_v5.npy", oof_tfidf)
np.save("oof_tr_v5.npy", oof_tr)

print(f"\nSaved: {save_name}")
print("Saved: oof_cb_v5.npy, oof_tfidf_v5.npy, oof_tr_v5.npy")
print(out.head())