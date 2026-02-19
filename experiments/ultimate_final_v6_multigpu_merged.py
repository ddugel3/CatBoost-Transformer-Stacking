# ============================================================
# ultimate_final_v6_multigpu_merged.py
#
# - Transformer fine-tune 제거 -> Embedding only (mean pooling)
# - Multi-GPU embedding extraction (sharded processes) + fp16 + auto BS down
# - PCA + KMeans(cluster id + min_dist + margin)
# - Strong tabular preprocessing + multi-answer normalization
# - Count encoding + OOF target mean encoding
# - CatBoost(GPU, multi-device) + TFIDF(LogReg)
# - Blend/Stack + threshold search + pos-cap submission
# ============================================================

import os
import re
import math
import json
import time
import random
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy import sparse

from catboost import CatBoostClassifier, Pool

import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel


# =========================
# 0) Config
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH  = "test.csv"
SUB_PATH   = "sample_submission.csv"
TARGET     = "completed"
ID_COL     = "ID"

SEED = 42
N_SPLITS = 5

# ---- Embedding model candidates ----
EMB_MODEL_CANDIDATES = [
    "klue/roberta-base",
    "klue/roberta-small",
]
EMB_MAX_LEN = 256
EMB_BS_INIT = 64
EMB_USE_FP16 = True
EMB_POOLING = "mean"   # "mean" 권장, "cls"도 가능

# ---- PCA / KMeans ----
PCA_DIM = 32
K_LIST = [8, 16, 32, 64]
KMEANS_BATCH = 4096

# ---- CatBoost ----
CB_ITER = 15000
CB_ESR  = 1000
CB_VERBOSE = 200

# ---- TFIDF + LR ----
TFIDF_MIN_DF = 2
TFIDF_MAX_FEATURES = 250000
TFIDF_C = 6.0

# ---- Threshold / Pos cap ----
THR_STEP = 0.0025
THR_MIN = 0.05
THR_MAX = 0.95
POS_MIN = 0.05
POS_MAX = 0.95
POS_CAP = 0.70

# ---- Cache ----
CACHE_DIR = Path("cache_v6_merged")
CACHE_DIR.mkdir(exist_ok=True)
EMB_TR_PATH = CACHE_DIR / "emb_train.npy"
EMB_TE_PATH = CACHE_DIR / "emb_test.npy"
EMB_META_PATH = CACHE_DIR / "emb_meta.json"
PCA_TR_PATH = CACHE_DIR / f"pca{PCA_DIM}_train.npy"
PCA_TE_PATH = CACHE_DIR / f"pca{PCA_DIM}_test.npy"


# =========================
# 1) Seed
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(SEED)


# =========================
# 2) Normalization utilities
# =========================
MISSING_MARKERS = {
    "", " ", "  ", "\t", "\n", "\r",
    "nan", "none", "null", "n/a", "na",
    ".", "-", "–", "—", "_",
}
NONE_EQUIV = {
    "없음", "없습니다", "없어요", "없다", "해당없음", "해당 없음",
    "딱히 없음", "아직 없음", "아직없음", "무", "무응답", "미응답",
    "x", "X",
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
    sl = s.lower().strip()
    if sl in MISSING_MARKERS:
        return ""
    if s in NONE_EQUIV or sl in NONE_EQUIV:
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

    if not normed:
        return canonicalize_token(raw)

    normed = sorted(normed, key=lambda z: z.lower())
    return " | ".join(normed)

def is_probably_multi(series: pd.Series) -> bool:
    s = series.dropna().astype(str)
    if len(s) < 30:
        return False
    delim_frac = s.str.contains(r"[,/|;·•ㆍ]").mean()
    uniq = s.nunique()
    med_len = s.str.len().median()
    return (delim_frac >= 0.08) and (uniq >= 10) and (med_len <= 140)

def is_probably_text(series: pd.Series) -> bool:
    s = series.dropna().astype(str)
    if len(s) < 30:
        return False
    uniq = s.nunique()
    med_len = s.str.len().median()
    p90 = s.str.len().quantile(0.9)
    delim_frac = s.str.contains(r"[,/|;·•ㆍ]").mean()
    return (p90 >= 20) or (med_len >= 12 and uniq >= 40) or (delim_frac >= 0.12)


# =========================
# 3) Tabular feature engineering
# =========================
def add_basic_tab_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        df["prev_cnt"] = df[prev_cols].notna().sum(axis=1)
        df["prev_unique"] = df[prev_cols].astype(str).nunique(axis=1)

    class_cols = [c for c in df.columns if c.startswith("class")]
    if class_cols:
        df["class_unique"] = df[class_cols].astype(str).nunique(axis=1)

    major_cols = ["major type", "major1_1", "major1_2", "major_data", "major_field"]
    if all(c in df.columns for c in major_cols):
        df["major_combo"] = (
            df["major type"].astype(str) + "|" +
            df["major1_1"].astype(str) + "|" +
            df["major1_2"].astype(str) + "|" +
            df["major_data"].astype(str) + "|" +
            df["major_field"].astype(str)
        )
    return df

def coerce_numeric_else_str(train_df: pd.DataFrame, test_df: pd.DataFrame):
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in train_df.columns:
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        numeric = pd.to_numeric(combined, errors="coerce")
        has_non_numeric = combined.notna() & numeric.isna()

        if not has_non_numeric.any():
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
            test_df[col]  = pd.to_numeric(test_df[col], errors="coerce")
            med = train_df[col].median()
            train_df[col] = train_df[col].fillna(med)
            test_df[col]  = test_df[col].fillna(med)
        else:
            train_df[col] = train_df[col].map(canonicalize_token).replace("", "__MISSING__").astype(str)
            test_df[col]  = test_df[col].map(canonicalize_token).replace("", "__MISSING__").astype(str)

    return train_df, test_df

def add_multi_stats(df: pd.DataFrame, multi_cols):
    df = df.copy()
    for c in multi_cols:
        if c not in df.columns:
            continue
        v = df[c].astype(str)
        tok_cnt = v.apply(lambda s: 0 if s in ["__MISSING__", "nan"] else len([x for x in s.split("|") if x.strip()]))
        df[f"{c}__tok_cnt"] = tok_cnt.astype(np.float32)
        df[f"{c}__len"] = v.str.len().astype(np.float32)
    return df

def count_encode(train_df, test_df, cat_cols):
    train_df = train_df.copy()
    test_df = test_df.copy()
    for c in cat_cols:
        vc = pd.concat([train_df[c], test_df[c]], axis=0).value_counts(dropna=False)
        train_df[f"{c}__cnt"] = train_df[c].map(vc).fillna(0).astype(np.float32)
        test_df[f"{c}__cnt"]  = test_df[c].map(vc).fillna(0).astype(np.float32)
    return train_df, test_df

def oof_target_mean_encode(train_df, test_df, y, cat_cols, n_splits=5, seed=42, smooth=40.0):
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


# =========================
# 4) Text building
# =========================
def infer_cols(train: pd.DataFrame):
    obj_cols = [c for c in train.columns if train[c].dtype == "object"]

    multi_cols = set([c for c in obj_cols if is_probably_multi(train[c])])
    text_cols  = set([c for c in obj_cols if is_probably_text(train[c])])
    text_cols |= multi_cols

    # 강제 후보
    force_multi = {
        "certificate_acquisition", "desired_certificate", "desired_job",
        "desired_job_except_data", "expected_domain", "onedayclass_topic",
        "incumbents_company_level", "incumbents_lecture", "interested_company", "major_field"
    }
    force_text = {
        "incumbents_lecture_scale_reason",
        "incumbents_lecture_reason",
        "incumbents_company_reason",
        "hope_for_group",
        "what_to_gain",
        "whyBDA",
    }

    for c in force_multi:
        if c in train.columns:
            multi_cols.add(c)
            text_cols.add(c)

    for c in force_text:
        if c in train.columns:
            text_cols.add(c)

    if len(text_cols) == 0 and len(multi_cols) > 0:
        text_cols = set(multi_cols)

    return sorted(list(text_cols)), sorted(list(multi_cols))

def build_row_text(df: pd.DataFrame, all_cols, text_cols, multi_cols):
    text_cols_set = set(text_cols)
    multi_cols_set = set(multi_cols)

    def row_to_text(row):
        segs = []
        for c in all_cols:
            if c not in text_cols_set:
                continue
            if c in multi_cols_set:
                v = normalize_multi_answer(row[c])
            else:
                v = normalize_free_text(row[c])
            if v == "":
                continue
            segs.append(f"{c}: {v}")
        return "\n".join(segs)

    return df.apply(row_to_text, axis=1)


# =========================
# 5) Embedding extraction (multi-GPU sharded)
# =========================
class TextDS(Dataset):
    def __init__(self, texts_list, indices):
        self.texts_list = texts_list
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        idx = self.indices[i]
        return idx, self.texts_list[idx]

def mean_pool(last_hidden, attn_mask):
    mask = attn_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts

def _embed_worker(
    rank,
    model_name,
    texts_list,
    indices,
    out_path,
    max_len,
    bs_init,
    use_fp16,
    pooling,
    device_id,
    seed
):
    try:
        set_seed(seed + 1000 + rank)
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")

        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.to(device)
        model.eval()

        bs = bs_init
        while True:
            try:
                ds = TextDS(texts_list, indices)
                dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

                out_emb = np.zeros((len(indices), model.config.hidden_size), dtype=np.float32)
                write_ptr = 0

                with torch.no_grad():
                    for batch in dl:
                        idxs, txts = batch
                        enc = tok(
                            list(txts),
                            padding=True,
                            truncation=True,
                            max_length=max_len,
                            return_tensors="pt"
                        )
                        enc = {k: v.to(device) for k, v in enc.items()}

                        if use_fp16:
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                out = model(**enc, return_dict=True)
                                h = out.last_hidden_state
                        else:
                            out = model(**enc, return_dict=True)
                            h = out.last_hidden_state

                        if pooling == "cls":
                            pooled = h[:, 0, :]
                        else:
                            pooled = mean_pool(h, enc["attention_mask"])

                        pooled = pooled.detach().float().cpu().numpy().astype(np.float32)
                        bsz = pooled.shape[0]
                        out_emb[write_ptr:write_ptr + bsz] = pooled
                        write_ptr += bsz

                denom = np.linalg.norm(out_emb, axis=1, keepdims=True) + 1e-12
                out_emb = out_emb / denom

                np.save(out_path, out_emb)
                return

            except RuntimeError as e:
                msg = str(e).lower()
                if "out of memory" in msg and bs > 4:
                    bs = max(4, bs // 2)
                    torch.cuda.empty_cache()
                    continue
                raise

    except Exception as e:
        err_path = str(out_path).replace(".npy", ".error.txt")
        Path(err_path).write_text(f"{type(e).__name__}: {str(e)}", encoding="utf-8")

def _pick_model_that_loads(cands):
    last = None
    for m in cands:
        try:
            _ = AutoTokenizer.from_pretrained(m)
            _ = AutoModel.from_pretrained(m)
            return m
        except Exception as e:
            last = e
            continue
    raise RuntimeError(f"All embedding models failed: {last}")

def extract_embeddings_multigpu(texts: pd.Series, model_name: str, max_len, bs_init, use_fp16, pooling, cache_tag: str):
    texts_list = texts.reset_index(drop=True).tolist()
    n = len(texts_list)

    gpu_count = torch.cuda.device_count()
    if gpu_count <= 0:
        raise RuntimeError("CUDA not available for embedding extraction.")
    world = min(4, gpu_count)
    devices = list(range(world))

    all_idx = np.arange(n, dtype=int)
    splits = np.array_split(all_idx, world)

    shard_dir = CACHE_DIR / f"shards_{cache_tag}"
    shard_dir.mkdir(exist_ok=True)

    procs = []
    for rank in range(world):
        idxs = splits[rank].tolist()
        out_path = shard_dir / f"emb_rank{rank}.npy"
        dev_id = devices[rank]
        p = mp.Process(
            target=_embed_worker,
            args=(rank, model_name, texts_list, idxs, out_path, max_len, bs_init, use_fp16, pooling, dev_id, SEED)
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

    for rank in range(world):
        err_path = shard_dir / f"emb_rank{rank}.error.txt"
        if err_path.exists():
            raise RuntimeError(f"[EMB] worker failed: {err_path.read_text(encoding='utf-8')}")

    shard0 = np.load(shard_dir / "emb_rank0.npy")
    dim = shard0.shape[1]
    out_full = np.zeros((n, dim), dtype=np.float32)

    for rank in range(world):
        idxs = splits[rank].astype(int)
        shard = np.load(shard_dir / f"emb_rank{rank}.npy")
        out_full[idxs] = shard

    return out_full

def get_or_make_embeddings(train_text: pd.Series, test_text: pd.Series):
    if EMB_TR_PATH.exists() and EMB_TE_PATH.exists() and EMB_META_PATH.exists():
        meta = json.loads(EMB_META_PATH.read_text(encoding="utf-8"))
        print("[EMB] cache found:", meta.get("model"))
        return meta.get("model"), np.load(EMB_TR_PATH), np.load(EMB_TE_PATH)

    model_name = _pick_model_that_loads(EMB_MODEL_CANDIDATES)
    print("[EMB] selected:", model_name)

    print("[EMB] extracting train (multi-GPU)")
    emb_tr = extract_embeddings_multigpu(train_text, model_name, EMB_MAX_LEN, EMB_BS_INIT, EMB_USE_FP16, EMB_POOLING, "train")

    print("[EMB] extracting test (multi-GPU)")
    emb_te = extract_embeddings_multigpu(test_text, model_name, EMB_MAX_LEN, EMB_BS_INIT, EMB_USE_FP16, EMB_POOLING, "test")

    np.save(EMB_TR_PATH, emb_tr)
    np.save(EMB_TE_PATH, emb_te)
    meta = {
        "model": model_name,
        "max_len": EMB_MAX_LEN,
        "pooling": EMB_POOLING,
        "fp16": EMB_USE_FP16,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    EMB_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[EMB] saved cache")

    return model_name, emb_tr, emb_te


# =========================
# 6) PCA / KMeans
# =========================
def get_or_make_pca(emb_tr, emb_te):
    if PCA_TR_PATH.exists() and PCA_TE_PATH.exists():
        print("[PCA] cache hit")
        return np.load(PCA_TR_PATH), np.load(PCA_TE_PATH)

    print("[PCA] fitting dim =", PCA_DIM)
    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    Xtr = pca.fit_transform(emb_tr).astype(np.float32)
    Xte = pca.transform(emb_te).astype(np.float32)

    np.save(PCA_TR_PATH, Xtr)
    np.save(PCA_TE_PATH, Xte)
    print("[PCA] saved")
    return Xtr, Xte

def kmeans_features(emb_tr, emb_te, k: int):
    tr_path = CACHE_DIR / f"kmeans{k}_train.npy"
    te_path = CACHE_DIR / f"kmeans{k}_test.npy"
    if tr_path.exists() and te_path.exists():
        print(f"[KMeans{k}] cache hit")
        return np.load(tr_path), np.load(te_path)

    print(f"[KMeans{k}] fitting...")
    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=SEED,
        batch_size=KMEANS_BATCH,
        n_init="auto",
        reassignment_ratio=0.01
    )
    tr_id = km.fit_predict(emb_tr).astype(np.int32)
    te_id = km.predict(emb_te).astype(np.int32)

    tr_dist = km.transform(emb_tr).astype(np.float32)
    te_dist = km.transform(emb_te).astype(np.float32)

    tr_sorted = np.sort(tr_dist, axis=1)
    te_sorted = np.sort(te_dist, axis=1)

    tr_min = tr_sorted[:, 0]
    te_min = te_sorted[:, 0]
    tr_margin = (tr_sorted[:, 1] - tr_sorted[:, 0]).astype(np.float32)
    te_margin = (te_sorted[:, 1] - te_sorted[:, 0]).astype(np.float32)

    tr_feat = np.vstack([tr_id, tr_min, tr_margin]).T.astype(np.float32)
    te_feat = np.vstack([te_id, te_min, te_margin]).T.astype(np.float32)

    np.save(tr_path, tr_feat)
    np.save(te_path, te_feat)
    print(f"[KMeans{k}] saved")
    return tr_feat, te_feat


# =========================
# 7) TFIDF + LR
# =========================
def tfidf_train_oof(train_text, test_text, y, skf):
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
            solver="saga",
        )
        clf.fit(X_tr[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_tr[va_idx])[:, 1].astype(np.float32)
        te_prob += (clf.predict_proba(X_te)[:, 1] / N_SPLITS).astype(np.float32)

    return oof, te_prob


# =========================
# 8) Threshold utilities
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
# 9) CatBoost builders
# =========================
def _catboost_devices_str():
    if not torch.cuda.is_available():
        return None
    n = torch.cuda.device_count()
    if n <= 0:
        return None
    return ":".join([str(i) for i in range(min(4, n))])

def build_cb_a(seed):
    params = dict(
        iterations=CB_ITER,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=10,
        random_strength=1.0,
        bagging_temperature=0.6,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=CB_VERBOSE,
        early_stopping_rounds=CB_ESR,
        allow_writing_files=False,
    )
    if torch.cuda.is_available():
        params["task_type"] = "GPU"
        devs = _catboost_devices_str()
        if devs is not None:
            params["devices"] = devs
    return CatBoostClassifier(**params)

def build_cb_b(seed):
    params = dict(
        iterations=CB_ITER,
        learning_rate=0.02,
        depth=5,
        l2_leaf_reg=15,
        random_strength=1.5,
        bagging_temperature=0.8,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=CB_VERBOSE,
        early_stopping_rounds=CB_ESR,
        allow_writing_files=False,
    )
    if torch.cuda.is_available():
        params["task_type"] = "GPU"
        devs = _catboost_devices_str()
        if devs is not None:
            params["devices"] = devs
    return CatBoostClassifier(**params)


# =========================
# 10) Main
# =========================
def main():
    print("CUDA available:", torch.cuda.is_available(), "gpu_count:", torch.cuda.device_count())

    train_raw = pd.read_csv(TRAIN_PATH)
    test_raw  = pd.read_csv(TEST_PATH)

    y = train_raw[TARGET].astype(int).values
    test_id = test_raw[ID_COL].values

    train = train_raw.drop(columns=[TARGET, ID_COL], errors="ignore").copy()
    test  = test_raw.drop(columns=[ID_COL], errors="ignore").copy()

    if "generation" in train.columns:
        train.drop(columns=["generation"], inplace=True, errors="ignore")
        test.drop(columns=["generation"], inplace=True, errors="ignore")

    common_cols = [c for c in train.columns if c in test.columns]
    train = train[common_cols].copy()
    test  = test[common_cols].copy()

    all_missing = [c for c in common_cols if train[c].isna().all() and test[c].isna().all()]
    if all_missing:
        print("Drop all-missing columns:", all_missing)
        train.drop(columns=all_missing, inplace=True)
        test.drop(columns=all_missing, inplace=True)
        common_cols = [c for c in train.columns]

    print(f"Train shape={train.shape} Test shape={test.shape}")

    text_cols, multi_cols = infer_cols(train)
    print(f"[COLS] total={len(common_cols)} text_cols={len(text_cols)} multi_cols={len(multi_cols)}")

    train_text = build_row_text(train, common_cols, text_cols, multi_cols)
    test_text  = build_row_text(test,  common_cols, text_cols, multi_cols)

    # embeddings (multi-GPU)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA가 안 보임. embedding 멀티GPU 파트는 CUDA 필수.")
    model_name, emb_tr, emb_te = get_or_make_embeddings(train_text, test_text)
    print("[EMB] done:", model_name, emb_tr.shape, emb_te.shape)

    # PCA + KMeans
    pca_tr, pca_te = get_or_make_pca(emb_tr, emb_te)

    k_feat_tr_list, k_feat_te_list = [], []
    for k in K_LIST:
        ftr, fte = kmeans_features(emb_tr, emb_te, k)
        k_feat_tr_list.append(ftr)
        k_feat_te_list.append(fte)
    k_feat_tr = np.concatenate(k_feat_tr_list, axis=1).astype(np.float32)
    k_feat_te = np.concatenate(k_feat_te_list, axis=1).astype(np.float32)

    # tabular preprocessing
    train_tab = add_basic_tab_features(train)
    test_tab  = add_basic_tab_features(test)

    for c in multi_cols:
        if c in train_tab.columns:
            train_tab[c] = train_tab[c].map(normalize_multi_answer)
            test_tab[c]  = test_tab[c].map(normalize_multi_answer)

    train_tab, test_tab = coerce_numeric_else_str(train_tab, test_tab)

    cat_cols = [c for c in train_tab.columns if is_object_dtype(train_tab[c]) or is_string_dtype(train_tab[c])]
    print("[TAB] base cat_cols:", len(cat_cols), "cols:", train_tab.shape[1])

    train_tab = add_multi_stats(train_tab, multi_cols)
    test_tab  = add_multi_stats(test_tab,  multi_cols)

    cat_cols = [c for c in train_tab.columns if is_object_dtype(train_tab[c]) or is_string_dtype(train_tab[c])]
    train_tab, test_tab = count_encode(train_tab, test_tab, cat_cols)
    train_tab, test_tab = oof_target_mean_encode(train_tab, test_tab, y, cat_cols, n_splits=N_SPLITS, seed=SEED, smooth=40.0)

    for i in range(PCA_DIM):
        train_tab[f"pca_{i}"] = pca_tr[:, i]
        test_tab[f"pca_{i}"]  = pca_te[:, i]

    ptr = 0
    for k in K_LIST:
        train_tab[f"km{k}_id"] = k_feat_tr[:, ptr + 0].astype(int).astype(str)
        test_tab[f"km{k}_id"]  = k_feat_te[:, ptr + 0].astype(int).astype(str)
        train_tab[f"km{k}_mind"] = k_feat_tr[:, ptr + 1].astype(np.float32)
        test_tab[f"km{k}_mind"]  = k_feat_te[:, ptr + 1].astype(np.float32)
        train_tab[f"km{k}_marg"] = k_feat_tr[:, ptr + 2].astype(np.float32)
        test_tab[f"km{k}_marg"]  = k_feat_te[:, ptr + 2].astype(np.float32)
        ptr += 3

    cat_cols = [c for c in train_tab.columns if is_object_dtype(train_tab[c]) or is_string_dtype(train_tab[c])]
    print("[TAB] final cat_cols:", len(cat_cols), "cols:", train_tab.shape[1])

    # CatBoost CV (2-model avg)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_cb = np.zeros(len(train_tab), dtype=np.float32)
    te_cb  = np.zeros(len(test_tab), dtype=np.float32)

    print("[CatBoost] CV start")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_tab, y), start=1):
        print(f"[CatBoost] Fold {fold}/{N_SPLITS}")

        tr_pool = Pool(train_tab.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)
        va_pool = Pool(train_tab.iloc[va_idx], y[va_idx], cat_features=cat_cols)
        te_pool = Pool(test_tab, cat_features=cat_cols)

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
        te_cb += (p_te / N_SPLITS).astype(np.float32)

    # TFIDF
    print("[TFIDF] start")
    oof_tfidf, te_tfidf = tfidf_train_oof(train_text, test_text, y, skf)
    print("[TFIDF] done")

    # Ensemble: stack + blend
    X_oof = np.vstack([oof_cb, oof_tfidf]).T
    X_te  = np.vstack([te_cb, te_tfidf]).T

    meta = LogisticRegression(class_weight="balanced", max_iter=2000, C=8.0)
    meta.fit(X_oof, y)
    oof_meta = meta.predict_proba(X_oof)[:, 1].astype(np.float32)
    te_meta  = meta.predict_proba(X_te)[:, 1].astype(np.float32)

    t_stack, f1_stack, pos_stack = search_best_threshold(
        y, oof_meta, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX
    )

    best_blend = {"w_cb": None, "thr": None, "f1": -1.0, "pos": None}
    for w_cb in np.arange(0.0, 1.0 + 1e-12, 0.05):
        prob = (w_cb * oof_cb + (1.0 - w_cb) * oof_tfidf).astype(np.float32)
        thr, f1, pos = search_best_threshold(
            y, prob, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX
        )
        if f1 > best_blend["f1"]:
            best_blend = {"w_cb": float(w_cb), "thr": float(thr), "f1": float(f1), "pos": float(pos)}

    print(f"[Ensemble] stack oof_f1={f1_stack:.6f} thr={t_stack:.4f} pos={pos_stack:.4f}")
    print(f"[Ensemble] blend oof_f1={best_blend['f1']:.6f} w_cb={best_blend['w_cb']:.2f} thr={best_blend['thr']:.4f} pos={best_blend['pos']:.4f}")

    use_stack = f1_stack >= best_blend["f1"]
    if use_stack:
        chosen = "stack"
        chosen_thr = t_stack
        chosen_prob_te = te_meta
    else:
        chosen = "blend"
        chosen_thr = best_blend["thr"]
        w_cb = best_blend["w_cb"]
        chosen_prob_te = (w_cb * te_cb + (1.0 - w_cb) * te_tfidf).astype(np.float32)

    test_pred, eff_thr, final_pos = apply_pos_cap(chosen_prob_te, chosen_thr, pos_cap=POS_CAP)
    print(f"[Submit] choose={chosen} pos_cap={POS_CAP} final_pos={final_pos:.4f} effective_thr={eff_thr:.6f}")

    out = pd.DataFrame({ID_COL: test_id, TARGET: test_pred.astype(int)})
    sub_name = "submission_v6_merged.csv"
    out.to_csv(sub_name, index=False)

    np.save("oof_cb_v6_merged.npy", oof_cb)
    np.save("oof_tfidf_v6_merged.npy", oof_tfidf)
    np.save("oof_meta_v6_merged.npy", oof_meta)

    np.save("test_cb_v6_merged.npy", te_cb)
    np.save("test_tfidf_v6_merged.npy", te_tfidf)
    np.save("test_meta_v6_merged.npy", te_meta)

    rep = []
    rep.append({"type": "cb_only", "oof_f1": search_best_threshold(y, oof_cb, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX)[1]})
    rep.append({"type": "tfidf_only", "oof_f1": search_best_threshold(y, oof_tfidf, step=THR_STEP, thr_min=THR_MIN, thr_max=THR_MAX, pos_min=POS_MIN, pos_max=POS_MAX)[1]})
    rep.append({"type": "stack", "oof_f1": f1_stack})
    rep.append({"type": "blend", "oof_f1": best_blend["f1"]})
    pd.DataFrame(rep).to_csv("fast_report_v6_merged.csv", index=False)

    print("Saved:", sub_name)
    print("Saved: fast_report_v6_merged.csv")
    print(out.head())


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()