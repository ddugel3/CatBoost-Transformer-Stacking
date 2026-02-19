import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

TARGET = "completed"
ID_COL = "ID"

OOF_CB = "oof_cb_v4.npy"
OOF_TR = "oof_tr_v4.npy"
TE_CB  = "test_cb_v4.npy"
TE_TR  = "test_tr_v4.npy"

SUB_PATH = "sample_submission.csv"

# 안전장치: 극단 예측(전부 0/1) 방지용 pos-rate 범위
POS_MIN = 0.20
POS_MAX = 0.80

ALPHAS = np.arange(0.0, 1.0 + 1e-12, 0.02)  # 더 촘촘히
THRS   = np.arange(0.05, 0.95, 0.0025)

CAP_LIST = [None, 0.65, 0.70]

def best_thr(y, prob, cap=None):
    best = (-1.0, 0.5, None)  # f1, thr, pos
    for t in THRS:
        pred = (prob >= t).astype(int)
        pos = pred.mean()
        if cap is not None and pos > cap:
            continue
        if not (POS_MIN <= pos <= POS_MAX):
            continue
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best[0]:
            best = (f1, float(t), float(pos))
    # fallback
    if best[0] < 0:
        t = 0.5
        pred = (prob >= t).astype(int)
        return 0.0, t, float(pred.mean())
    return best

def apply_cap(prob, thr, cap):
    pred = (prob >= thr).astype(int)
    if cap is None:
        return pred, thr, float(pred.mean())

    pos = pred.mean()
    if pos <= cap:
        return pred, thr, float(pos)

    n = len(prob)
    k = int(np.floor(cap * n))
    order = np.argsort(-prob)
    pred2 = np.zeros(n, dtype=int)
    if k > 0:
        pred2[order[:k]] = 1
        eff_thr = float(prob[order[k-1]])
    else:
        eff_thr = 1.0
    return pred2, eff_thr, float(pred2.mean())

def save_sub(filename, test_pred):
    sub = pd.read_csv(SUB_PATH)
    sub[TARGET] = test_pred.astype(int)
    sub.to_csv(filename, index=False)
    return sub[TARGET].mean()

# load
oof_cb = np.load(OOF_CB)
oof_tr = np.load(OOF_TR)
te_cb  = np.load(TE_CB)
te_tr  = np.load(TE_TR)

# y는 v4에서 저장 안 했으니 train.csv에서 읽음
train = pd.read_csv("train.csv")
y = train[TARGET].astype(int).values

print("[FAST] start")
results = []

# 1) alpha blend
for cap in CAP_LIST:
    best_global = (-1.0, None, None, None)  # f1, alpha, thr, pos
    for a in ALPHAS:
        oof = a * oof_tr + (1 - a) * oof_cb
        f1, thr, pos = best_thr(y, oof, cap=cap)
        if f1 > best_global[0]:
            best_global = (f1, float(a), float(thr), float(pos))

    f1, a, thr, pos = best_global
    te = a * te_tr + (1 - a) * te_cb
    pred, eff_thr, pos_te = apply_cap(te, thr, cap)

    outname = f"submission_blend_cap{cap if cap is not None else 'none'}_a{a:.2f}_t{eff_thr:.4f}.csv"
    pos_rate = save_sub(outname, pred)
    results.append(("blend", cap, f1, a, thr, eff_thr, pos, pos_te, outname, pos_rate))
    print("saved:", outname)

# 2) logistic stacking (2 feature)
X_oof = np.vstack([oof_cb, oof_tr]).T
X_te  = np.vstack([te_cb, te_tr]).T

for cap in CAP_LIST:
    best_global = (-1.0, None, None, None)  # f1, C, thr, pos
    for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
        meta = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        meta.fit(X_oof, y)
        oof = meta.predict_proba(X_oof)[:, 1]
        f1, thr, pos = best_thr(y, oof, cap=cap)
        if f1 > best_global[0]:
            best_global = (f1, float(C), float(thr), float(pos))
            best_meta = meta

    f1, C, thr, pos = best_global
    te = best_meta.predict_proba(X_te)[:, 1]
    pred, eff_thr, pos_te = apply_cap(te, thr, cap)

    outname = f"submission_stack_cap{cap if cap is not None else 'none'}_C{C:.1f}_t{eff_thr:.4f}.csv"
    pos_rate = save_sub(outname, pred)
    results.append(("stack", cap, f1, C, thr, eff_thr, pos, pos_te, outname, pos_rate))
    print("saved:", outname)

# summary
df = pd.DataFrame(results, columns=[
    "type","cap","oof_f1","param","thr","eff_thr","oof_pos","te_pos","file","file_pos"
]).sort_values("oof_f1", ascending=False)

df.to_csv("fast_ensemble_report.csv", index=False)
print("\n[FAST] top 10")
print(df.head(10).to_string(index=False))
print("\nSaved: fast_ensemble_report.csv")