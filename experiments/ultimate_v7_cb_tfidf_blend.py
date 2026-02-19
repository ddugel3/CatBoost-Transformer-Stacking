import os
import re
import math
import random
import unicodedata

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from catboost import CatBoostClassifier, Pool


# =========================
# 0) Config
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH  = "test.csv"
SUB_PATH   = "sample_submission.csv"

TARGET = "completed"
ID_COL  = "ID"

SEED = 42
N_SPLITS = 5

# TFIDF
TFIDF_MAX_FEATURES = 200_000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

# Ensemble search
ALPHA_GRID = np.arange(0.0, 1.0 + 1e-12, 0.05)  # alpha = weight for TFIDF model
THR_STEP = 0.0025


# =========================
# 1) Seed
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(SEED)


# =========================
# 2) Load
# =========================
train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)
sub   = pd.read_csv(SUB_PATH)

y = train[TARGET].astype(int).values
train_id = train[ID_COL].values
test_id  = test[ID_COL].values

train = train.drop(columns=[TARGET, ID_COL])
test  = test.drop(columns=[ID_COL])

# safety: remove generation both
if "generation" in train.columns:
    train = train.drop(columns=["generation"])
    test  = test.drop(columns=["generation"])


# =========================
# 3) POS_CAP (auto)
# =========================
train_pos_rate = float(y.mean())
# 상위권에서 흔히 쓰는 방식: train 양성비 근처로 제한
# 너무 높게 예측되는 걸 막으면서도, 과한 cap(0.70 고정)을 피한다.
POS_CAP = min(0.65, train_pos_rate * 1.10 + 0.02)
POS_CAP = max(POS_CAP, 0.35)  # 지나치게 낮아지는 것도 방지
print(f"[Config] train_pos_rate={train_pos_rate:.4f} -> POS_CAP={POS_CAP:.4f}")


# =========================
# 4) Common feature eng for CatBoost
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


# =========================
# 5) CatBoost preprocessing: numeric if pure numeric else categorical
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
# 6) CatBoost training: 2 models ensemble (fixed bootstrap/subsample compatibility)
# =========================
def build_model_a(seed):
    return CatBoostClassifier(
        iterations=8000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=10,
        random_strength=1.0,
        bagging_temperature=0.5,
        bootstrap_type="Bernoulli",   # <-- subsample 호환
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
        bootstrap_type="Bernoulli",   # <-- subsample 호환
        subsample=0.8,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=500,
        allow_writing_files=False
    )

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_cb = np.zeros(len(train_cb), dtype=float)
test_cb_prob = np.zeros(len(test_cb), dtype=float)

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

    oof_cb[va_idx] = p_va
    test_cb_prob += p_te / N_SPLITS


# =========================
# 7) Text serialization for TFIDF (robust + forced multi)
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
test_texts  = test.apply(build_row_text, axis=1)

print(f"[Text] feat_cols={len(feat_cols)} multi_cols={len(multi_cols)}")
print(f"[Text] example_len(train_texts[0])={len(train_texts.iloc[0])}")


# =========================
# 8) TFIDF + LogisticRegression CV
# =========================
# 중요: Vectorizer는 fold별로 fit (누수 방지)
oof_tx = np.zeros(len(train), dtype=float)
test_tx_prob = np.zeros(len(test), dtype=float)

print("\n[TFIDF+LR] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_texts, y), start=1):
    print(f"\n[TFIDF+LR] Fold {fold}/{N_SPLITS}")

    X_tr_txt = train_texts.iloc[tr_idx].tolist()
    X_va_txt = train_texts.iloc[va_idx].tolist()
    y_tr = y[tr_idx]
    y_va = y[va_idx]

    vec = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        sublinear_tf=True
    )

    X_tr = vec.fit_transform(X_tr_txt)
    X_va = vec.transform(X_va_txt)
    X_te = vec.transform(test_texts.tolist())

    clf = LogisticRegression(
        C=4.0,
        solver="liblinear",
        max_iter=3000,
        random_state=SEED + fold
    )

    clf.fit(X_tr, y_tr)
    p_va = clf.predict_proba(X_va)[:, 1]
    p_te = clf.predict_proba(X_te)[:, 1]

    oof_tx[va_idx] = p_va
    test_tx_prob += p_te / N_SPLITS


# =========================
# 9) Threshold search with POS_CAP (global OOF only)
# =========================
def search_best_threshold_with_cap(y_true, prob, pos_cap, step=0.0025):
    best_f1 = -1.0
    best_t = 0.5
    best_pos = None

    for t in np.arange(0.0, 1.0 + 1e-12, step):
        pred = (prob >= t).astype(int)
        pos_rate = float(pred.mean())
        if pos_rate > pos_cap:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if (f1 > best_f1) or (f1 == best_f1 and (best_pos is None or pos_rate < best_pos)):
            best_f1 = f1
            best_t = float(t)
            best_pos = pos_rate

    if best_f1 < 0:
        pred = (prob >= 0.5).astype(int)
        return 0.5, f1_score(y_true, pred, zero_division=0), float(pred.mean())

    return best_t, best_f1, best_pos

def apply_cap(prob, thr, pos_cap):
    pred = (prob >= thr).astype(int)
    pos_rate = float(pred.mean())
    if pos_rate <= pos_cap:
        return pred, thr, pos_rate

    n = len(prob)
    k = int(math.floor(pos_cap * n))
    order = np.argsort(-prob)
    pred2 = np.zeros(n, dtype=int)
    if k > 0:
        pred2[order[:k]] = 1
    eff_thr = float(prob[order[k-1]]) if k > 0 else 1.0
    return pred2, eff_thr, float(pred2.mean())


# =========================
# 10) Blend search (alpha + threshold) using global OOF
# =========================
best = {"alpha": None, "thr": None, "f1": -1.0, "pos": None}

print("\n[Ensemble] searching alpha, threshold (global OOF)")
for alpha in ALPHA_GRID:
    prob = alpha * oof_tx + (1.0 - alpha) * oof_cb
    thr, f1, pos = search_best_threshold_with_cap(y, prob, pos_cap=POS_CAP, step=THR_STEP)
    if f1 > best["f1"]:
        best = {"alpha": float(alpha), "thr": float(thr), "f1": float(f1), "pos": float(pos)}

print("\n=====================")
print(f"[Ensemble] best_alpha={best['alpha']:.2f} best_thr={best['thr']:.4f} best_oof_f1={best['f1']:.6f} pos_rate={best['pos']:.4f}")
print("=====================")


# =========================
# 11) Make final submission
# =========================
test_ens_prob = best["alpha"] * test_tx_prob + (1.0 - best["alpha"]) * test_cb_prob
test_pred, eff_thr, final_pos = apply_cap(test_ens_prob, best["thr"], pos_cap=POS_CAP)

out = pd.DataFrame({ID_COL: test_id, TARGET: test_pred.astype(int)})
out.to_csv("submission_v7_cb_tfidf.csv", index=False)

print("\nSaved: submission_v7_cb_tfidf.csv")
print(f"final_pos_rate={final_pos:.4f} effective_thr={eff_thr:.6f}")
print(out.head())