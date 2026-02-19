# ============================================================
# ultimate_final_v6.py
# - 핵심 변경: Transformer "학습" 제거
#   -> (텍스트 컬럼만) 임베딩 추출 + PCA + KMeans 군집 피처 생성
#   -> CatBoost가 tabular + (cluster/pca) 피처를 같이 학습
# - TFIDF(LogReg) 추가로 텍스트 기반 약한 모델 보강
# - OOF 기반 blend/stack + threshold 탐색 + pos cap 적용
# - 캐시 저장: emb_train.npy, emb_test.npy, cluster/pca npy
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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy import sparse

from catboost import CatBoostClassifier, Pool

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel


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

# ---- Embedding model (임베딩 전용)
# 한국어면 보통 여기서 시작:
EMB_MODEL = "klue/roberta-base"  # 우선 이걸로 고정 추천
MAX_LEN = 384
EMB_BS = 64  # V100 32GB면 64~128도 가능. OOM 나면 32로.

# ---- PCA / KMeans
PCA_DIM = 32
K_LIST = [8, 16, 32]  # 군집 개수 후보 (너가 시간 무제한이라면 64도 추가 가능)
KMEANS_N_INIT = 20

# ---- CatBoost
CB_USE_GPU = True
CB_ITER = 15000
CB_ESR = 1000

# ---- TFIDF + LogisticRegression
TFIDF_MIN_DF = 2
TFIDF_MAX_FEATURES = 250000
TFIDF_C = 6.0

# ---- Ensemble
POS_CAP = 0.70
THR_STEP = 0.0025
THR_MIN = 0.05
THR_MAX = 0.95
POS_MIN = 0.05
POS_MAX = 0.95

# ---- Cache paths
CACHE_DIR = Path("./cache_v6")
CACHE_DIR.mkdir(exist_ok=True)
EMB_TR_PATH = CACHE_DIR / "emb_train.npy"
EMB_TE_PATH = CACHE_DIR / "emb_test.npy"
PCA_TR_PATH = CACHE_DIR / f"pca{PCA_DIM}_train.npy"
PCA_TE_PATH = CACHE_DIR / f"pca{PCA_DIM}_test.npy"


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
test_id = test[ID_COL].values

train = train.drop(columns=[TARGET, ID_COL], errors="ignore")
test = test.drop(columns=[ID_COL], errors="ignore")

if "generation" in train.columns:
    train = train.drop(columns=["generation"], errors="ignore")
    test = test.drop(columns=["generation"], errors="ignore")

common_cols = [c for c in train.columns if c in test.columns]
train = train[common_cols].copy()
test = test[common_cols].copy()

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
    return canonicalize_token(x)

def normalize_multi_answer(x) -> str:
    if pd.isna(x):
        return ""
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
        return canonicalize_token(raw)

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
        if (p90 >= 25) or (delim_frac >= 0.15) or (uniq >= 50 and med_len >= 8):
            text.append(c)
    return text


# =========================
# 4) Column typing
# =========================
all_cols = list(train.columns)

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
text_cols |= multi_cols

print(f"\n[Cols] total={len(all_cols)} text_cols={len(text_cols)} multi_cols={len(multi_cols)}")


# =========================
# 5) Build text for Embeddings + TFIDF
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
# 6) Embedding extraction (CLS pooling)
# =========================
class TextOnlyDS(Dataset):
    def __init__(self, texts):
        self.texts = texts.reset_index(drop=True)
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        return self.texts.iloc[idx]

def make_collate(tok, max_len):
    def collate(batch):
        enc = tok(
            list(batch),
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt"
        )
        return enc
    return collate

@torch.no_grad()
def extract_embeddings(texts: pd.Series, model_name: str, bs: int, max_len: int, device: torch.device):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    loader = DataLoader(TextOnlyDS(texts), batch_size=bs, shuffle=False, num_workers=0, collate_fn=make_collate(tok, max_len))

    out_list = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, return_dict=True)
        # CLS embedding
        cls = out.last_hidden_state[:, 0, :].detach().cpu().numpy()
        out_list.append(cls)

    emb = np.concatenate(out_list, axis=0).astype(np.float32)
    # 정규화(코사인 기반 거리 안정)
    norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    emb = emb / norm
    return emb

def get_or_make_embeddings():
    if EMB_TR_PATH.exists() and EMB_TE_PATH.exists():
        print("\n[Emb] load cached:", EMB_TR_PATH, EMB_TE_PATH)
        emb_tr = np.load(EMB_TR_PATH)
        emb_te = np.load(EMB_TE_PATH)
        return emb_tr, emb_te

    print("\n[Emb] extracting with:", EMB_MODEL)
    emb_tr = extract_embeddings(train_text, EMB_MODEL, EMB_BS, MAX_LEN, DEVICE)
    emb_te = extract_embeddings(test_text, EMB_MODEL, EMB_BS, MAX_LEN, DEVICE)

    np.save(EMB_TR_PATH, emb_tr)
    np.save(EMB_TE_PATH, emb_te)
    print("[Emb] saved:", EMB_TR_PATH, EMB_TE_PATH)
    return emb_tr, emb_te

emb_tr, emb_te = get_or_make_embeddings()
print("[Emb] shape:", emb_tr.shape, emb_te.shape)


# =========================
# 7) PCA features
# =========================
def get_or_make_pca(emb_tr, emb_te):
    if PCA_TR_PATH.exists() and PCA_TE_PATH.exists():
        print("\n[PCA] load cached:", PCA_TR_PATH, PCA_TE_PATH)
        return np.load(PCA_TR_PATH), np.load(PCA_TE_PATH)

    print("\n[PCA] fit/transform dim=", PCA_DIM)
    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    Xtr = pca.fit_transform(emb_tr).astype(np.float32)
    Xte = pca.transform(emb_te).astype(np.float32)

    np.save(PCA_TR_PATH, Xtr)
    np.save(PCA_TE_PATH, Xte)
    print("[PCA] saved:", PCA_TR_PATH, PCA_TE_PATH)
    return Xtr, Xte

pca_tr, pca_te = get_or_make_pca(emb_tr, emb_te)


# =========================
# 8) KMeans cluster features (id + dist)
# =========================
def kmeans_features(emb_tr, emb_te, k: int):
    tr_path = CACHE_DIR / f"kmeans{k}_train.npy"
    te_path = CACHE_DIR / f"kmeans{k}_test.npy"

    if tr_path.exists() and te_path.exists():
        print(f"\n[KMeans{k}] load cached")
        return np.load(tr_path), np.load(te_path)

    print(f"\n[KMeans{k}] fitting...")
    km = KMeans(n_clusters=k, random_state=SEED, n_init=KMEANS_N_INIT)
    tr_id = km.fit_predict(emb_tr).astype(np.int32)
    te_id = km.predict(emb_te).astype(np.int32)

    # 거리 피처: assigned centroid dist, margin (2nd - 1st)
    tr_dist = km.transform(emb_tr).astype(np.float32)
    te_dist = km.transform(emb_te).astype(np.float32)

    tr_min = tr_dist.min(axis=1)
    te_min = te_dist.min(axis=1)

    tr_sorted = np.sort(tr_dist, axis=1)
    te_sorted = np.sort(te_dist, axis=1)

    tr_margin = (tr_sorted[:, 1] - tr_sorted[:, 0]).astype(np.float32)
    te_margin = (te_sorted[:, 1] - te_sorted[:, 0]).astype(np.float32)

    # 저장 형식: [cluster_id, min_dist, margin]
    tr_feat = np.vstack([tr_id, tr_min, tr_margin]).T.astype(np.float32)
    te_feat = np.vstack([te_id, te_min, te_margin]).T.astype(np.float32)

    np.save(tr_path, tr_feat)
    np.save(te_path, te_feat)
    print(f"[KMeans{k}] saved:", tr_path, te_path)
    return tr_feat, te_feat

k_feat_tr_list = []
k_feat_te_list = []
for k in K_LIST:
    ftr, fte = kmeans_features(emb_tr, emb_te, k)
    k_feat_tr_list.append(ftr)
    k_feat_te_list.append(fte)

k_feat_tr = np.concatenate(k_feat_tr_list, axis=1).astype(np.float32)
k_feat_te = np.concatenate(k_feat_te_list, axis=1).astype(np.float32)


# =========================
# 9) Tabular preprocessing for CatBoost
#    + v5 수준 범주 표준화 + count + OOF target mean
# =========================
def coerce_numeric_else_str(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in train_df.columns:
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        numeric = pd.to_numeric(combined, errors="coerce")
        has_non_numeric = combined.notna() & numeric.isna()

        if not has_non_numeric.any():
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")
            med = train_df[col].median()
            train_df[col] = train_df[col].fillna(med)
            test_df[col] = test_df[col].fillna(med)
        else:
            train_df[col] = train_df[col].map(canonicalize_token).replace("", "__MISSING__").astype(str)
            test_df[col] = test_df[col].map(canonicalize_token).replace("", "__MISSING__").astype(str)

    return train_df, test_df

def add_basic_tab_features(df):
    df = df.copy()
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        df["prev_cnt"] = df[prev_cols].notna().sum(axis=1)
        df["prev_unique"] = df[prev_cols].astype(str).nunique(axis=1)

    class_cols = [c for c in df.columns if c.startswith("class")]
    if class_cols:
        df["class_unique"] = df[class_cols].astype(str).nunique(axis=1)

    # 텍스트 길이 피처(텍스트 컬럼만)
    for c in (text_cols & set(df.columns)):
        s = df[c].map(lambda x: canonicalize_token(x))
        df[f"{c}__len"] = s.map(lambda x: len(x) if x != "" else 0).astype(np.float32)
        df[f"{c}__tok"] = s.map(lambda x: x.count("|") + 1 if "|" in x else (1 if x != "" else 0)).astype(np.float32)
    return df

def count_encode(train_df, test_df, cat_cols):
    train_df = train_df.copy()
    test_df = test_df.copy()
    for c in cat_cols:
        vc = pd.concat([train_df[c], test_df[c]], axis=0).value_counts(dropna=False)
        train_df[f"{c}__cnt"] = train_df[c].map(vc).fillna(0).astype(np.float32)
        test_df[f"{c}__cnt"] = test_df[c].map(vc).fillna(0).astype(np.float32)
    return train_df, test_df

def oof_target_mean_encode(train_df, test_df, y, cat_cols, n_splits=5, seed=42, smooth=30.0):
    train_df = train_df.copy()
    test_df = test_df.copy()

    skf_local = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    global_mean = float(np.mean(y))

    for c in cat_cols:
        oof_col = np.zeros(len(train_df), dtype=np.float32)

        stats_full = train_df[[c]].copy()
        stats_full["y"] = y
        grp = stats_full.groupby(c)["y"].agg(["mean", "count"])
        enc_test = (grp["mean"] * grp["count"] + global_mean * smooth) / (grp["count"] + smooth)
        test_df[f"{c}__te"] = test_df[c].map(enc_test).fillna(global_mean).astype(np.float32)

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
print(f"\n[CatBoost] base cat_cols={len(cat_cols)}")

train_cb, test_cb = count_encode(train_cb, test_cb, cat_cols)
train_cb, test_cb = oof_target_mean_encode(train_cb, test_cb, y, cat_cols, n_splits=N_SPLITS, seed=SEED, smooth=40.0)

# 임베딩 기반 피처 추가 (PCA + KMeans)
for i in range(PCA_DIM):
    train_cb[f"pca_{i}"] = pca_tr[:, i]
    test_cb[f"pca_{i}"] = pca_te[:, i]

# KMeans feature: 각 k마다 [cluster_id, min_dist, margin]
# cluster_id는 문자열로 만들어 categorical로 처리(트리 모델에 유리한 경우 많음)
col_ptr = 0
for k in K_LIST:
    train_cb[f"km{k}_id"] = k_feat_tr[:, col_ptr + 0].astype(int).astype(str)
    test_cb[f"km{k}_id"] = k_feat_te[:, col_ptr + 0].astype(int).astype(str)
    train_cb[f"km{k}_mind"] = k_feat_tr[:, col_ptr + 1].astype(np.float32)
    test_cb[f"km{k}_mind"] = k_feat_te[:, col_ptr + 1].astype(np.float32)
    train_cb[f"km{k}_marg"] = k_feat_tr[:, col_ptr + 2].astype(np.float32)
    test_cb[f"km{k}_marg"] = k_feat_te[:, col_ptr + 2].astype(np.float32)
    col_ptr += 3

# cat_cols 재계산
cat_cols = [c for c in train_cb.columns if is_object_dtype(train_cb[c]) or is_string_dtype(train_cb[c])]
print(f"[CatBoost] final cat_cols={len(cat_cols)} (includes km*_id)")


# =========================
# 10) CatBoost CV (2 모델 평균)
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
# 11) TFIDF + LogisticRegression
# =========================
def tfidf_train_oof(train_text, test_text, y):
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
# 12) Ensemble utilities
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
# 13) Blend/Stack
# =========================
print("\n[Ensemble] start")

X_oof = np.vstack([oof_cb, oof_tfidf]).T
X_te = np.vstack([test_cb_prob, test_tfidf_prob]).T

meta = LogisticRegression(class_weight="balanced", max_iter=2000, C=8.0)
meta.fit(X_oof, y)
meta_oof = meta.predict_proba(X_oof)[:, 1].astype(np.float32)
meta_te = meta.predict_proba(X_te)[:, 1].astype(np.float32)

t_stack, f1_stack, pos_stack = search_best_threshold(y, meta_oof, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX)
print(f"[Ensemble] stacking oof_f1={f1_stack:.6f} thr={t_stack:.4f} pos={pos_stack:.4f}")

best_blend = {"w": None, "thr": None, "f1": -1.0, "pos": None}
grid = np.arange(0.0, 1.0 + 1e-12, 0.05)
for w_cb in grid:
    w_tf = 1.0 - w_cb
    prob = (w_cb * oof_cb + w_tf * oof_tfidf).astype(np.float32)
    thr, f1, pos = search_best_threshold(y, prob, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX)
    if f1 > best_blend["f1"]:
        best_blend = {"w": float(w_cb), "thr": float(thr), "f1": float(f1), "pos": float(pos)}

print(f"[Ensemble] blend oof_f1={best_blend['f1']:.6f} w_cb={best_blend['w']:.2f} thr={best_blend['thr']:.4f} pos={best_blend['pos']:.4f}")

use_stack = f1_stack >= best_blend["f1"]
if use_stack:
    chosen = "stack"
    chosen_thr = t_stack
    chosen_te = meta_te
else:
    chosen = "blend"
    chosen_thr = best_blend["thr"]
    w_cb = best_blend["w"]
    chosen_te = (w_cb * test_cb_prob + (1.0 - w_cb) * test_tfidf_prob).astype(np.float32)

print(f"[Ensemble] choose={chosen} thr={chosen_thr:.4f}")

test_pred, eff_thr, final_pos = apply_pos_cap(chosen_te, chosen_thr, pos_cap=POS_CAP)
print(f"[Ensemble] final_pos_rate={final_pos:.4f} effective_thr={eff_thr:.6f}")


# =========================
# 14) Save
# =========================
out = pd.DataFrame({ID_COL: test_id, TARGET: test_pred.astype(int)})
save_name = "submission_v6.csv"
out.to_csv(save_name, index=False)

np.save("oof_cb_v6.npy", oof_cb)
np.save("oof_tfidf_v6.npy", oof_tfidf)

print(f"\nSaved: {save_name}")
print("Saved: oof_cb_v6.npy, oof_tfidf_v6.npy")
print(out.head())