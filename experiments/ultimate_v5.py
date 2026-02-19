# ============================================================
# ultimate_v5.py
# - CatBoost (tabular) + TF-IDF (text/multi-answer) + (optional) Transformer Embedding
# - OOF probability 저장 + fast ensemble (blend/stack) + submission 생성
# - 안정성: thr=0 방지, pos_rate cap 지원, 저장된 npy로 재실험 빠르게
# ============================================================

import os
import re
import math
import json
import random
import unicodedata
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans

from catboost import CatBoostClassifier, Pool

# optional: transformer embedding
USE_EMB = True
try:
    import torch
    from transformers import AutoTokenizer, AutoModel
except Exception:
    USE_EMB = False


# =========================
# 0) Config
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SUB_PATH = "sample_submission.csv"

TARGET = "completed"
ID_COL = "ID"
LEAK_COLS = ["generation"]  # remove if exists

SEED = 42
N_SPLITS = 5

# CatBoost params (안정적으로)
CB_ITER = 12000
CB_LR = 0.03
CB_DEPTH = 6
CB_ESR = 800

# TF-IDF + LR params
TFIDF_WORD_NGRAM = (1, 2)
TFIDF_CHAR_NGRAM = (3, 5)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95
LR_C_GRID = [0.5, 1.0, 2.0, 4.0, 8.0]  # 내부에서 oof로 best 선택
LR_MAX_ITER = 3000

# Embedding (optional)
EMB_MODEL = "klue/roberta-base"  # 한국어/영문 혼합에서도 무난
EMB_MAX_LEN = 256
EMB_BATCH = 64
EMB_SVD_DIM = 64
KMEANS_K_LIST = [8, 16, 32]

# Ensemble search
ALPHA_STEP = 0.05
THR_STEP = 0.0025
POS_CAP_LIST = [None, 0.70, 0.65]  # cap 없다/0.70/0.65 다 뽑아보고 제출 후보 저장

OUT_PREFIX = "v5"
SAVE_OOF = True


# =========================
# 1) Utils
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

set_seed(SEED)

def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)

def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s))

MISSING_MARKERS = {
    "", " ", "  ", "\t", "\n", "\r",
    "nan", "none", "null", "n/a", "na",
    ".", "-", "–", "—", "_", "x"
}
NONE_EQUIV = {
    "없음", "없습니다", "없어요", "없다", "해당없음", "해당 없음",
    "딱히 없음", "아직 없음", "아직없음", "무", "무응답", "미응답"
}
DELIM_RE = re.compile(r"[,/|;·•ㆍ]+")

def canonical_token(x) -> str:
    s = nfkc(x).strip()
    if s == "":
        return ""
    sl = s.lower().strip()
    if sl in MISSING_MARKERS:
        return ""
    if s in NONE_EQUIV or sl in NONE_EQUIV:
        return "없음"
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_free(x) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if bool(x) else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if np.isfinite(x) and abs(x - int(round(x))) < 1e-9:
            return str(int(round(x)))
        return str(float(x))
    return canonical_token(x)

def normalize_multi(x) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if bool(x) else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if np.isfinite(x) and abs(x - int(round(x))) < 1e-9:
            return str(int(round(x)))
        return str(float(x))

    raw = nfkc(x).strip()
    if raw == "":
        return ""
    raw_low = raw.lower().strip()
    if raw_low in MISSING_MARKERS:
        return ""

    raw = raw.replace("·", ",").replace("ㆍ", ",").replace("•", ",")
    parts = [p.strip() for p in DELIM_RE.split(raw) if p.strip()]

    normed = []
    seen = set()
    for p in parts:
        p2 = canonical_token(p)
        if p2 == "":
            continue
        key = p2.lower()
        if key in seen:
            continue
        seen.add(key)
        normed.append(p2)

    if len(normed) == 0:
        return canonical_token(raw)

    # 순서 노이즈 제거: 정렬(사전순)
    normed = sorted(normed, key=lambda z: z.lower())
    return " | ".join(normed)

def infer_text_cols(df: pd.DataFrame, cols: List[str]) -> Tuple[List[str], List[str]]:
    """
    text_cols: 평균 길이가 길거나 공백/문장부호가 많은 진짜 서술형
    multi_cols: 구분자/나열형(다중응답) 가능성이 큰 열
    """
    text_cols = []
    multi_cols = []
    for c in cols:
        if df[c].dtype != "object":
            continue
        s = df[c].dropna().astype(str)
        if len(s) < 30:
            continue
        med_len = s.str.len().median()
        delim_frac = s.str.contains(r"[,/|;·•ㆍ]").mean()
        space_frac = s.str.contains(r"\s").mean()

        # multi-answer 후보
        if delim_frac >= 0.10 and med_len <= 120:
            multi_cols.append(c)

        # free-text 후보
        if (med_len >= 40 and space_frac >= 0.30) or (med_len >= 80):
            text_cols.append(c)

    # 중복 제거 (text가 더 중요하면 text 우선)
    multi_cols = [c for c in multi_cols if c not in text_cols]
    return text_cols, multi_cols

def drop_all_missing_cols(train_df, test_df):
    drop_cols = []
    for c in train_df.columns:
        if c not in test_df.columns:
            continue
        if train_df[c].isna().all() and test_df[c].isna().all():
            drop_cols.append(c)
    if drop_cols:
        print("Drop all-missing columns:", drop_cols)
        train_df = train_df.drop(columns=drop_cols)
        test_df = test_df.drop(columns=drop_cols)
    return train_df, test_df, drop_cols

def coerce_tabular_types(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    CatBoost 입력용:
    - train/test 합쳐서 완전 numeric이면 float로
    - 아니면 string categorical로
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    for c in train_df.columns:
        comb = pd.concat([train_df[c], test_df[c]], axis=0)
        comb_num = pd.to_numeric(comb, errors="coerce")
        has_non_numeric = comb.notna() & comb_num.isna()

        if not has_non_numeric.any():
            train_df[c] = pd.to_numeric(train_df[c], errors="coerce")
            test_df[c] = pd.to_numeric(test_df[c], errors="coerce")
            med = train_df[c].median()
            train_df[c] = train_df[c].fillna(med)
            test_df[c] = test_df[c].fillna(med)
        else:
            train_df[c] = train_df[c].fillna("__MISSING__").astype(str)
            test_df[c] = test_df[c].fillna("__MISSING__").astype(str)

    cat_cols = [
        c for c in train_df.columns
        if is_object_dtype(train_df[c]) or is_string_dtype(train_df[c])
    ]
    return train_df, test_df, cat_cols

def add_basic_engineering(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    - 결측 카운트
    - previous_class_* 패턴
    - class* 패턴
    - string length (categorical/text가 섞인 열에서 신호가 생기는 경우가 꽤 있음)
    """
    tr = train_df.copy()
    te = test_df.copy()

    # missing count
    tr["__missing_cnt__"] = train_df.isna().sum(axis=1)
    te["__missing_cnt__"] = test_df.isna().sum(axis=1)

    # previous_class_
    prev_cols = [c for c in train_df.columns if c.startswith("previous_class_") and c in test_df.columns]
    if prev_cols:
        tr["prev_taken_cnt"] = train_df[prev_cols].notna().sum(axis=1)
        te["prev_taken_cnt"] = test_df[prev_cols].notna().sum(axis=1)
        tr["prev_unique_cnt"] = train_df[prev_cols].astype(str).nunique(axis=1)
        te["prev_unique_cnt"] = test_df[prev_cols].astype(str).nunique(axis=1)

    # class*
    class_cols = [c for c in train_df.columns if c.startswith("class") and c in test_df.columns]
    if class_cols:
        tr["class_unique_cnt"] = train_df[class_cols].astype(str).nunique(axis=1)
        te["class_unique_cnt"] = test_df[class_cols].astype(str).nunique(axis=1)

    # string length stats (object cols)
    obj_cols = [c for c in train_df.columns if train_df[c].dtype == "object" and c in test_df.columns]
    for c in obj_cols:
        tr[f"{c}__len"] = train_df[c].astype(str).fillna("").map(len)
        te[f"{c}__len"] = test_df[c].astype(str).fillna("").map(len)

    return tr, te

def build_serialized_text(df: pd.DataFrame, cols: List[str], multi_cols: List[str], text_cols: List[str]) -> pd.Series:
    """
    TF-IDF용: 구조 토큰을 넣어서 column boundary를 강화
    - multi_cols: normalize_multi
    - text_cols: normalize_free (길면 그대로)
    - 나머지 object도 최소한의 normalize_free로 넣되 너무 길면 제외(여기서는 cols만 받으므로 호출측에서 통제)
    """
    multi_set = set(multi_cols)
    text_set = set(text_cols)

    def row_fn(row):
        segs = []
        for c in cols:
            if c in multi_set:
                v = normalize_multi(row[c])
            else:
                v = normalize_free(row[c])
            if v == "":
                continue
            # 컬럼 토큰
            segs.append(f"[COL={c}] {v}")
        return " \n ".join(segs)

    return df.apply(row_fn, axis=1)

def safe_f1(y_true, pred):
    return f1_score(y_true, pred, zero_division=0)

def search_thr(y_true, prob, thr_step=0.0025, pos_cap=None, thr_min=0.05, thr_max=0.95):
    best = (-1.0, 0.5, None)  # f1, thr, pos
    for t in np.arange(thr_min, thr_max + 1e-12, thr_step):
        pred = (prob >= t).astype(int)
        pos = float(pred.mean())
        if pos_cap is not None and pos > pos_cap:
            continue
        f1 = safe_f1(y_true, pred)
        if f1 > best[0]:
            best = (f1, float(t), pos)
    if best[0] < 0:
        t = 0.5
        pred = (prob >= t).astype(int)
        return safe_f1(y_true, pred), t, float(pred.mean())
    return best

def apply_cap_by_topk(prob, thr, pos_cap: Optional[float]):
    pred = (prob >= thr).astype(int)
    if pos_cap is None:
        return pred, thr, float(pred.mean())

    pos = float(pred.mean())
    if pos <= pos_cap:
        return pred, thr, pos

    n = len(prob)
    k = int(math.floor(pos_cap * n))
    order = np.argsort(-prob)
    pred2 = np.zeros(n, dtype=int)
    if k > 0:
        pred2[order[:k]] = 1
        eff_thr = float(prob[order[k-1]])
    else:
        eff_thr = 1.0
    return pred2, eff_thr, float(pred2.mean())


# =========================
# 2) Load data
# =========================
train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)
sub = pd.read_csv(SUB_PATH)

y = train_raw[TARGET].astype(int).values
test_id = test_raw[ID_COL].values

train_raw = train_raw.drop(columns=[TARGET])
train_raw = train_raw.drop(columns=[ID_COL])
test_raw = test_raw.drop(columns=[ID_COL])

for c in LEAK_COLS:
    if c in train_raw.columns and c in test_raw.columns:
        train_raw = train_raw.drop(columns=[c])
        test_raw = test_raw.drop(columns=[c])

# drop all-missing
train_raw, test_raw, dropped_all_missing = drop_all_missing_cols(train_raw, test_raw)

# common columns only
common_cols = [c for c in train_raw.columns if c in test_raw.columns]
train_raw = train_raw[common_cols].copy()
test_raw = test_raw[common_cols].copy()

print(f"Train shape={train_raw.shape} Test shape={test_raw.shape}")

# infer text/multi
text_cols_auto, multi_cols_auto = infer_text_cols(train_raw, common_cols)
print(f"[AUTO] text_cols={len(text_cols_auto)} multi_cols={len(multi_cols_auto)}")

# 강제 multi 후보(너가 쓰던 경험 기반)
force_multi = {
    "certificate_acquisition", "desired_certificate", "desired_job",
    "desired_job_except_data", "expected_domain", "onedayclass_topic",
    "incumbents_company_level", "incumbents_lecture", "interested_company", "major_field"
}
multi_cols = sorted(list(set(multi_cols_auto) | (force_multi & set(common_cols))))
text_cols = sorted(list(set(text_cols_auto)))

# tfidf에 넣을 컬럼 선택:
# - text_cols + multi_cols + 나머지 object 중 "짧은 범주"는 넣어도 되지만 노이즈가 커질 수 있어 제한
obj_cols = [c for c in common_cols if train_raw[c].dtype == "object"]
short_obj_cols = []
for c in obj_cols:
    s = train_raw[c].dropna().astype(str)
    if len(s) < 30:
        continue
    if s.str.len().median() <= 30 and s.nunique() >= 5:
        short_obj_cols.append(c)

tfidf_cols = sorted(list(set(text_cols) | set(multi_cols) | set(short_obj_cols)))
print(f"[TFIDF] using cols={len(tfidf_cols)} (text={len(text_cols)}, multi={len(multi_cols)}, short_obj={len(short_obj_cols)})")


# =========================
# 3) Build TF-IDF text
# =========================
train_text = build_serialized_text(train_raw, tfidf_cols, multi_cols, text_cols)
test_text = build_serialized_text(test_raw, tfidf_cols, multi_cols, text_cols)


# =========================
# 4) CatBoost tabular features
# =========================
# engineering on raw (before coercion)
train_fe, test_fe = add_basic_engineering(train_raw, test_raw)

# normalize multi cols inside tabular too (표기 노이즈 제거)
for c in multi_cols:
    if c in train_fe.columns:
        train_fe[c] = train_fe[c].map(normalize_multi)
        test_fe[c] = test_fe[c].map(normalize_multi)

# coerce types for catboost
train_cb, test_cb, cb_cat_cols = coerce_tabular_types(train_fe, test_fe)
print(f"[CatBoost] cat_cols={len(cb_cat_cols)} total_cols={train_cb.shape[1]}")

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


# =========================
# 5) CatBoost CV (OOF + test)
# =========================
def build_cat(seed):
    return CatBoostClassifier(
        iterations=CB_ITER,
        learning_rate=CB_LR,
        depth=CB_DEPTH,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=CB_ESR,
        allow_writing_files=False
    )

oof_cb = np.zeros(len(train_cb), dtype=float)
te_cb = np.zeros(len(test_cb), dtype=float)

print("\n[CatBoost] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_cb, y), 1):
    print(f"[CatBoost] Fold {fold}/{N_SPLITS}")
    tr_pool = Pool(train_cb.iloc[tr_idx], y[tr_idx], cat_features=cb_cat_cols)
    va_pool = Pool(train_cb.iloc[va_idx], y[va_idx], cat_features=cb_cat_cols)
    te_pool = Pool(test_cb, cat_features=cb_cat_cols)

    model = build_cat(SEED + fold * 19)
    model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

    oof_cb[va_idx] = model.predict_proba(va_pool)[:, 1]
    te_cb += model.predict_proba(te_pool)[:, 1] / N_SPLITS


# =========================
# 6) TF-IDF + Logistic Regression CV
# =========================
def fit_tfidf_and_oof_lr(train_text: pd.Series, test_text: pd.Series, y: np.ndarray, C: float):
    # word tfidf
    vec_w = TfidfVectorizer(
        ngram_range=TFIDF_WORD_NGRAM,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        token_pattern=r"(?u)\b\w+\b"
    )
    # char tfidf
    vec_c = TfidfVectorizer(
        analyzer="char",
        ngram_range=TFIDF_CHAR_NGRAM,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF
    )

    Xw_tr = vec_w.fit_transform(train_text.values)
    Xw_te = vec_w.transform(test_text.values)
    Xc_tr = vec_c.fit_transform(train_text.values)
    Xc_te = vec_c.transform(test_text.values)

    X_tr = sparse.hstack([Xw_tr, Xc_tr]).tocsr()
    X_te = sparse.hstack([Xw_te, Xc_te]).tocsr()

    # 고차원 안정화: SVD로 차원 축소 후 LR(종종 점수/안정성 둘 다 좋아짐)
    svd = TruncatedSVD(n_components=min(512, X_tr.shape[1]-1), random_state=SEED)
    X_tr_svd = svd.fit_transform(X_tr)
    X_te_svd = svd.transform(X_te)

    scaler = StandardScaler(with_mean=True, with_std=True)
    X_tr_svd = scaler.fit_transform(X_tr_svd)
    X_te_svd = scaler.transform(X_te_svd)

    oof = np.zeros(len(train_text), dtype=float)
    te = np.zeros(len(test_text), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_svd, y), 1):
        clf = LogisticRegression(
            C=C,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=LR_MAX_ITER,
            n_jobs=-1
        )
        clf.fit(X_tr_svd[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_tr_svd[va_idx])[:, 1]
        te += clf.predict_proba(X_te_svd)[:, 1] / N_SPLITS

    return oof, te

print("\n[TFIDF+LR] CV start (C grid search by OOF F1)")
best_lr = {"C": None, "f1": -1.0, "thr": None, "pos": None, "oof": None, "te": None}

for C in LR_C_GRID:
    oof_lr, te_lr = fit_tfidf_and_oof_lr(train_text, test_text, y, C=C)
    f1, thr, pos = search_thr(y, oof_lr, thr_step=THR_STEP, pos_cap=None, thr_min=0.05, thr_max=0.95)
    print(f"[TFIDF+LR] C={C:<4} oof_f1={f1:.6f} thr={thr:.4f} pos={pos:.4f}")
    if f1 > best_lr["f1"]:
        best_lr = {"C": C, "f1": f1, "thr": thr, "pos": pos, "oof": oof_lr, "te": te_lr}

oof_lr = best_lr["oof"]
te_lr = best_lr["te"]
print(f"[TFIDF+LR] BEST C={best_lr['C']} oof_f1={best_lr['f1']:.6f}")


# =========================
# 7) Optional: Transformer Embedding -> SVD/PCA -> KMeans -> (1) LR proba + (2) CatBoost feature
# =========================
oof_emb = None
te_emb = None
emb_features_train = None
emb_features_test = None

def get_device_torch():
    if not USE_EMB:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def mean_pool(last_hidden, attention_mask):
    # last_hidden: (B, L, H), mask: (B, L)
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom

def build_emb_text(df: pd.DataFrame, cols: List[str], multi_cols: List[str], text_cols: List[str]) -> pd.Series:
    # embedding은 너무 많은 열 넣지 말고: text + multi 중심으로
    use_cols = sorted(list(set(text_cols) | set(multi_cols)))
    if not use_cols:
        # fallback: tfidf_cols 일부
        use_cols = cols[: min(10, len(cols))]

    multi_set = set(multi_cols)

    def row_fn(row):
        segs = []
        for c in use_cols:
            if c in multi_set:
                v = normalize_multi(row[c])
            else:
                v = normalize_free(row[c])
            if v == "":
                continue
            segs.append(f"[COL={c}] {v}")
        return " \n ".join(segs)
    return df.apply(row_fn, axis=1)

def extract_embeddings(texts: pd.Series, cache_path: str):
    # cache load
    if os.path.exists(cache_path):
        arr = np.load(cache_path)
        return arr

    device = get_device_torch()
    print("[EMB] device =", device)

    tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    mdl = AutoModel.from_pretrained(EMB_MODEL)
    mdl.to(device)
    mdl.eval()

    all_vec = []
    n = len(texts)
    with torch.no_grad():
        for i in range(0, n, EMB_BATCH):
            batch = texts.iloc[i:i+EMB_BATCH].tolist()
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=EMB_MAX_LEN,
                return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = mdl(**enc, return_dict=True)
            vec = mean_pool(out.last_hidden_state, enc["attention_mask"])
            all_vec.append(vec.detach().cpu().numpy())
    arr = np.concatenate(all_vec, axis=0).astype(np.float32)
    np.save(cache_path, arr)
    return arr

def emb_to_features(emb_tr: np.ndarray, emb_te: np.ndarray):
    # SVD (PCA 유사) + scaling
    dim = min(EMB_SVD_DIM, emb_tr.shape[1]-1)
    svd = TruncatedSVD(n_components=dim, random_state=SEED)
    z_tr = svd.fit_transform(emb_tr)
    z_te = svd.transform(emb_te)

    sc = StandardScaler(with_mean=True, with_std=True)
    z_tr = sc.fit_transform(z_tr)
    z_te = sc.transform(z_te)

    feats_tr = [z_tr]
    feats_te = [z_te]

    # KMeans cluster id들 추가 (categorical로 쓰기 좋음)
    cluster_tr_list = []
    cluster_te_list = []
    for k in KMEANS_K_LIST:
        km = MiniBatchKMeans(n_clusters=k, random_state=SEED, batch_size=4096, n_init=5, max_iter=200)
        km.fit(z_tr)
        c_tr = km.predict(z_tr)
        c_te = km.predict(z_te)
        cluster_tr_list.append(c_tr.reshape(-1, 1))
        cluster_te_list.append(c_te.reshape(-1, 1))

    feats_tr.append(np.hstack(cluster_tr_list))
    feats_te.append(np.hstack(cluster_te_list))

    F_tr = np.hstack(feats_tr).astype(np.float32)
    F_te = np.hstack(feats_te).astype(np.float32)
    return F_tr, F_te

def oof_lr_on_dense(X_tr: np.ndarray, X_te: np.ndarray, y: np.ndarray, C: float = 2.0):
    oof = np.zeros(len(y), dtype=float)
    te = np.zeros(X_te.shape[0], dtype=float)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        clf = LogisticRegression(
            C=C, solver="lbfgs", class_weight="balanced", max_iter=LR_MAX_ITER, n_jobs=-1
        )
        clf.fit(X_tr[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_tr[va_idx])[:, 1]
        te += clf.predict_proba(X_te)[:, 1] / N_SPLITS
    return oof, te

if USE_EMB:
    try:
        print("\n[EMB] build texts")
        train_emb_text = build_emb_text(train_raw, common_cols, multi_cols, text_cols)
        test_emb_text = build_emb_text(test_raw, common_cols, multi_cols, text_cols)

        emb_tr = extract_embeddings(train_emb_text, f"emb_train_{OUT_PREFIX}.npy")
        emb_te = extract_embeddings(test_emb_text, f"emb_test_{OUT_PREFIX}.npy")

        emb_features_train, emb_features_test = emb_to_features(emb_tr, emb_te)
        np.save(f"emb_feat_train_{OUT_PREFIX}.npy", emb_features_train)
        np.save(f"emb_feat_test_{OUT_PREFIX}.npy", emb_features_test)

        print("[EMB] dense features:", emb_features_train.shape, emb_features_test.shape)

        # dense LR as an extra proba head
        oof_emb, te_emb = oof_lr_on_dense(emb_features_train, emb_features_test, y, C=2.0)
        f1e, thre, pose = search_thr(y, oof_emb, thr_step=THR_STEP, pos_cap=None, thr_min=0.05, thr_max=0.95)
        print(f"[EMB+LR] oof_f1={f1e:.6f} thr={thre:.4f} pos={pose:.4f}")

        # Embedding cluster id를 CatBoost에 추가(효과 좋은 편)
        # -> train_cb/test_cb가 이미 coercion이 끝난 상태라, 여기에 바로 새로운 열 추가는 위험.
        # -> 원본 train_fe/test_fe에 추가하고 다시 coerce하는 방식으로 반영.
        # 여기서는 간단히 "추가 CatBoost head"를 하나 더 만든다고 생각하고 확률만 추가해도 됨.
        # (시간 충분하다면 아래 주석을 풀고 CatBoost 2nd head를 더 돌려도 됨)
    except Exception as e:
        print("[EMB] disabled due to error:", type(e).__name__, str(e))
        USE_EMB = False
        oof_emb, te_emb = None, None


# =========================
# 8) Ensemble: blend + stack
# =========================
base_names = ["cb", "tfidf"]
oof_list = [oof_cb, oof_lr]
te_list = [te_cb, te_lr]

if USE_EMB and oof_emb is not None and te_emb is not None:
    base_names.append("emb")
    oof_list.append(oof_emb)
    te_list.append(te_emb)

B = len(base_names)
print("\n[BASE] heads =", base_names)

# save OOF
if SAVE_OOF:
    np.save(f"oof_cb_{OUT_PREFIX}.npy", oof_cb)
    np.save(f"oof_tfidf_{OUT_PREFIX}.npy", oof_lr)
    if USE_EMB and oof_emb is not None:
        np.save(f"oof_emb_{OUT_PREFIX}.npy", oof_emb)
    print("[SAVE] oof saved")

# ---------- Blend search (grid alpha for 2-3 heads) ----------
def grid_blend_search(oof_list, y, thr_step, pos_cap):
    # 간단 grid: 2-head면 alpha 하나, 3-head면 (a,b,c) with step
    best = {"f1": -1.0, "thr": None, "w": None, "pos": None}
    m = len(oof_list)

    if m == 2:
        for a in np.arange(0.0, 1.0 + 1e-12, ALPHA_STEP):
            prob = a * oof_list[0] + (1.0 - a) * oof_list[1]
            f1, thr, pos = search_thr(y, prob, thr_step=thr_step, pos_cap=pos_cap, thr_min=0.05, thr_max=0.95)
            if f1 > best["f1"]:
                best = {"f1": f1, "thr": thr, "w": [float(a), float(1.0 - a)], "pos": pos}
        return best

    if m == 3:
        # a,b step, c=1-a-b >=0
        for a in np.arange(0.0, 1.0 + 1e-12, ALPHA_STEP):
            for b in np.arange(0.0, 1.0 - a + 1e-12, ALPHA_STEP):
                c = 1.0 - a - b
                prob = a * oof_list[0] + b * oof_list[1] + c * oof_list[2]
                f1, thr, pos = search_thr(y, prob, thr_step=thr_step, pos_cap=pos_cap, thr_min=0.05, thr_max=0.95)
                if f1 > best["f1"]:
                    best = {"f1": f1, "thr": thr, "w": [float(a), float(b), float(c)], "pos": pos}
        return best

    # 4개 이상이면 여기서는 단순화: 동일가중
    prob = np.mean(np.vstack(oof_list), axis=0)
    f1, thr, pos = search_thr(y, prob, thr_step=thr_step, pos_cap=pos_cap, thr_min=0.05, thr_max=0.95)
    return {"f1": f1, "thr": thr, "w": [1.0/m]*m, "pos": pos}

# ---------- Stacking (meta LR, leakage 방지: OOF meta) ----------
def stacking_oof(oof_list, te_list, y):
    X_oof = np.vstack(oof_list).T
    X_te = np.vstack(te_list).T

    oof_meta = np.zeros(len(y), dtype=float)
    te_meta = np.zeros(X_te.shape[0], dtype=float)

    # OOF meta
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_oof, y), 1):
        meta = LogisticRegression(
            C=10.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=2000
        )
        meta.fit(X_oof[tr_idx], y[tr_idx])
        oof_meta[va_idx] = meta.predict_proba(X_oof[va_idx])[:, 1]
        te_meta += meta.predict_proba(X_te)[:, 1] / N_SPLITS

    return oof_meta, te_meta

oof_stack, te_stack = stacking_oof(oof_list, te_list, y)

# Evaluate candidates and write multiple submissions
reports = []
safe_mkdir("submissions")

for cap in POS_CAP_LIST:
    # Blend best
    best_blend = grid_blend_search(oof_list, y, THR_STEP, pos_cap=cap)
    w = best_blend["w"]
    thr = best_blend["thr"]
    prob_te = np.zeros(len(test_id), dtype=float)
    for wi, tei in zip(w, te_list):
        prob_te += wi * tei

    pred, eff_thr, te_pos = apply_cap_by_topk(prob_te, thr, cap)
    f1b = best_blend["f1"]
    fname = f"submissions/submission_{OUT_PREFIX}_blend_cap{cap if cap is not None else 'none'}_w{','.join([f'{x:.2f}' for x in w])}_thr{thr:.4f}.csv"
    out = pd.DataFrame({ID_COL: test_id, TARGET: pred.astype(int)})
    out.to_csv(fname, index=False)

    reports.append({
        "type": "blend",
        "cap": cap if cap is not None else "none",
        "oof_f1": f1b,
        "thr": thr,
        "eff_thr": eff_thr,
        "oof_pos": best_blend["pos"],
        "te_pos": te_pos,
        "weights": w,
        "file": fname
    })

    # Stack
    f1s, thrs, poss = search_thr(y, oof_stack, thr_step=THR_STEP, pos_cap=cap, thr_min=0.05, thr_max=0.95)
    pred_s, eff_thr_s, te_pos_s = apply_cap_by_topk(te_stack, thrs, cap)
    fname_s = f"submissions/submission_{OUT_PREFIX}_stack_cap{cap if cap is not None else 'none'}_thr{thrs:.4f}.csv"
    out_s = pd.DataFrame({ID_COL: test_id, TARGET: pred_s.astype(int)})
    out_s.to_csv(fname_s, index=False)

    reports.append({
        "type": "stack",
        "cap": cap if cap is not None else "none",
        "oof_f1": f1s,
        "thr": thrs,
        "eff_thr": eff_thr_s,
        "oof_pos": poss,
        "te_pos": te_pos_s,
        "weights": "meta_lr",
        "file": fname_s
    })

rep_df = pd.DataFrame(reports).sort_values(["oof_f1"], ascending=False)
rep_path = f"fast_report_{OUT_PREFIX}.csv"
rep_df.to_csv(rep_path, index=False)
print("\n[REPORT] top 12")
print(rep_df.head(12).to_string(index=False))
print("\nSaved:", rep_path)

# Pick best by OOF f1 (1st row) as final copy
best_file = rep_df.iloc[0]["file"]
final_path = f"submission_{OUT_PREFIX}_FINAL.csv"
pd.read_csv(best_file).to_csv(final_path, index=False)
print("\n[FINAL] copied best to:", final_path)
print(pd.read_csv(final_path).head())