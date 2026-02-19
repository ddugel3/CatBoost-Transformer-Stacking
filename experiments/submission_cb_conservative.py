import os
import random
import numpy as np
import pandas as pd

from pandas.api.types import is_object_dtype, is_string_dtype
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier, Pool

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

# === 핵심 파라미터 ===
POS_RATIO_MULT = 1.05   # train 양성 비율 * 1.05 (매우 보수)
# =====================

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
test = pd.read_csv(TEST_PATH)

y = train[TARGET].astype(int).values
train_ids = train[ID_COL].values
test_ids = test[ID_COL].values

train = train.drop(columns=[TARGET, ID_COL])
test = test.drop(columns=[ID_COL])

if "generation" in train.columns:
    train = train.drop(columns=["generation"])
    test = test.drop(columns=["generation"])

train_pos_rate = y.mean()
TARGET_POS_RATE = min(0.45, train_pos_rate * POS_RATIO_MULT)

print(f"[Config] train_pos_rate={train_pos_rate:.4f} → target_pos_rate={TARGET_POS_RATE:.4f}")

# =========================
# 3) Feature Engineering
# =========================
def add_features(df):
    df = df.copy()

    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        df["prev_taken_cnt"] = df[prev_cols].notna().sum(axis=1)
        df["prev_unique_cnt"] = df[prev_cols].astype(str).nunique(axis=1)

    class_cols = [c for c in df.columns if c.startswith("class")]
    if class_cols:
        df["class_unique_cnt"] = df[class_cols].astype(str).nunique(axis=1)

    return df

train = add_features(train)
test = add_features(test)

# =========================
# 4) Type coercion
# =========================
def coerce_types(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in train_df.columns:
        combined = pd.concat([train_df[col], test_df[col]])
        num = pd.to_numeric(combined, errors="coerce")
        has_text = combined.notna() & num.isna()

        if not has_text.any():
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(train_df[col].median())
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce").fillna(train_df[col].median())
        else:
            train_df[col] = train_df[col].fillna("__MISSING__").astype(str)
            test_df[col] = test_df[col].fillna("__MISSING__").astype(str)

    return train_df, test_df

train, test = coerce_types(train, test)

cat_cols = [
    c for c in train.columns
    if is_object_dtype(train[c]) or is_string_dtype(train[c])
]

# =========================
# 5) CatBoost models
# =========================
def build_model_a(seed):
    return CatBoostClassifier(
        iterations=6000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=10,
        random_strength=1.0,
        bootstrap_type="Bayesian",
        bagging_temperature=0.6,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=200,
        early_stopping_rounds=400,
        allow_writing_files=False
    )

def build_model_b(seed):
    return CatBoostClassifier(
        iterations=8000,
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

# =========================
# 6) CV training (확률만)
# =========================
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

test_prob = np.zeros(len(test))

print("\n[CatBoost] CV start")
for fold, (tr_idx, va_idx) in enumerate(skf.split(train, y), 1):
    print(f"\n[Fold {fold}/{N_SPLITS}]")

    X_tr, X_va = train.iloc[tr_idx], train.iloc[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]

    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
    va_pool = Pool(X_va, y_va, cat_features=cat_cols)
    te_pool = Pool(test, cat_features=cat_cols)

    m1 = build_model_a(SEED + fold * 11)
    m2 = build_model_b(SEED + fold * 17)

    m1.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    m2.fit(tr_pool, eval_set=va_pool, use_best_model=True)

    p_te = 0.5 * (
        m1.predict_proba(te_pool)[:, 1] +
        m2.predict_proba(te_pool)[:, 1]
    )

    test_prob += p_te / N_SPLITS

# =========================
# 7) Conservative cutoff
# =========================
n_test = len(test_prob)
k = int(TARGET_POS_RATE * n_test)

order = np.argsort(-test_prob)
pred = np.zeros(n_test, dtype=int)
pred[order[:k]] = 1

print(f"[Final] positive={pred.mean():.4f}  (k={k})")

# =========================
# 8) Save
# =========================
out = pd.DataFrame({
    ID_COL: test_ids,
    TARGET: pred
})

out.to_csv("submission_cb_conservative.csv", index=False)
print("Saved: submission_cb_conservative.csv")