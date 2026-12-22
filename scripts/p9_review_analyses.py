"""Analyses asked for in the review of manuscript v5, on both page sets and both bootstrap schemes.

  groups       C3   interaction with and without vibration and speckle
  classes      C15  median interaction per region class at severity 3, and Table minus Text
  order        C10  effect of the composition order
  rq2          C4, C5, C6   within-condition Spearman correlations with intervals, for three ways to read duplicates
Output: revision_v6/results/*.csv
"""
import os, sys, itertools; from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
H = Path(__file__).resolve().parents[1]; REV = Path(os.environ.get("RDLD_REV", H.parent / "RDLD_data_rev2")); OUT = REV / "review_v6"; OUT.mkdir(exist_ok=True)
MODELS = ["yolo", "yolo26l", "yolo11m", "yolo11l", "heron", "heron101", "egret", "egretxl", "detr", "ddetr", "rfdetr"]
CL = ["Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header", "Picture", "Section-header", "Table", "Text", "Title"]
WT = {"Table": 3, "Formula": 2.5, "Picture": 2, "Section-header": 1.5, "Title": 1.5, "List-item": 1.2, "Caption": 1, "Text": 1, "Footnote": .6, "Page-header": .3, "Page-footer": .3}
w = np.array([WT[c] for c in CL])
ci = lambda v: (float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5])))
S = [(ps, sch, REV / (ps if sch == "page" else f"{ps}_doc") / "results/p3/boot") for ps in ("val", "test") for sch in ("page", "doc")]
T = lambda B, m, c: np.load(B / m / f"{c}.npy")
def mp(B, m, c):
    with np.errstate(all="ignore"): return np.nanmean(T(B, m, c), 1).astype(float)
g_rows, c_rows, o_rows, q_rows = [], [], [], []
for ps, sch, B in S:
    C = pd.read_csv(REV / ps / "degraded/configs.csv"); P = C[C.kind == "pair"]
    P = P[~((P.severity == 1) & ((P.a == "defocus") | (P.b == "defocus")))]
    X = {(m, c): mp(B, m, c) for m in MODELS for c in C.config}
    I = {(m, r.config): 100 * (X[m, f"{r.a}@{r.severity}"] * X[m, f"{r.b}@{r.severity}"] / X[m, "clean"] ** 2 - X[m, r.config] / X[m, "clean"]) for m in MODELS for r in P.itertuples()}
    cls = pd.read_csv(B.parent / "rq1/rq1_interactions.csv").set_index(["model", "config"])
    has = lambda r, *d: r.a in d or r.b in d
    G = {"all": lambda r: True, "with vibration": lambda r: has(r, "vibration"), "with speckle, no vibration": lambda r: has(r, "speckle") and not has(r, "vibration"),
         "with vibration or speckle": lambda r: has(r, "vibration", "speckle"), "without vibration": lambda r: not has(r, "vibration"), "without vibration and speckle": lambda r: not has(r, "vibration", "speckle")}
    for sev in ("all", 1, 2, 3):
        for n, f in G.items():
            k = [r.config for r in P.itertuples() if f(r) and (sev == "all" or r.severity == sev)]
            V = np.stack([I[m, c] for m in MODELS for c in k]); cc = cls.loc[[(m, c) for m in MODELS for c in k]]
            med = [np.median([I[m, c][0] for c in k]) for m in MODELS]
            a, lo, hi = ci(V.mean(0)); b, l2, h2 = ci(np.median(V, 0))
            g_rows.append(dict(pages=ps, scheme=sch, severity=sev, group=n, pairs=len(k), cells=len(V), sup=int((cc.class_mult == "super").sum()), sub=int((cc.class_mult == "sub").sum()), ns=int((cc.class_mult == "n.s.").sum()),
                               mean=a, lo=lo, hi=hi, median=b, med_lo=l2, med_hi=h2, detectors_median_pos=int(np.sum(np.array(med) > 0))))
    P3 = P[P.severity == 3]; L = []
    for m in MODELS:
        cl = T(B, m, "clean")
        for r in P3.itertuples():
            with np.errstate(all="ignore"): L.append(100 * (T(B, m, f"{r.a}@3") / cl * (T(B, m, f"{r.b}@3") / cl) - T(B, m, r.config) / cl))
    with np.errstate(all="ignore"): M = np.nanmedian(np.stack(L).astype(np.float32), 0)
    for i, c in enumerate(CL): c_rows.append(dict(pages=ps, scheme=sch, what=c, **dict(zip(("est", "lo", "hi"), ci(M[:, i])))))
    for o in ("Text", "List-item", "Picture"): c_rows.append(dict(pages=ps, scheme=sch, what=f"Table minus {o}", **dict(zip(("est", "lo", "hi"), ci(M[:, 8] - M[:, CL.index(o)])))))
    c_rows.append(dict(pages=ps, scheme=sch, what="share of resamples with Table largest (Title left out)", est=float(np.mean(np.argmax(M[1:, :10], 1) == 8)), lo=np.nan, hi=np.nan))
    if (REV / ps / "degraded/configs_order.csv").exists():
        for r in pd.read_csv(REV / ps / "degraded/configs_order.csv").itertuples():
            for m in MODELS:
                a, lo, hi = ci(100 * (mp(B, m, r.config) - X[m, r.forward])); o_rows.append(dict(pages=ps, scheme=sch, model=m, pair=r.forward, delta=a, lo=lo, hi=hi, sig=lo > 0 or hi < 0, texture="texture" in r.forward))
    # ---- RQ2
    idx = np.load(B / "resample_index.npy"); W = np.vstack([np.ones(300), [np.bincount(r[r >= 0], minlength=300) for r in idx]]).astype(np.float64)
    for tau in ((.5, .3, .7) if ps == "val" else (.5,)):
        R = pd.read_csv(REV / ps / f"results/r2/pages_tau{tau}.csv").sort_values(["config", "model", "image_id"])
        keys = list(R.groupby(["config", "model"], sort=True).groups); assert len(keys) == 407 and len(R) == 407 * 300
        A = {c: W @ R[c].to_numpy(float).reshape(407, 300).T for c in R.columns if c not in ("model", "config", "image_id")}
        a5 = {k: np.load(B.parent / "boot5075" / k[1] / f"{k[0]}.npy") for k in keys}
        def uw(k):
            t = T(B, k[1], k[0]).astype(float); m = ~np.isnan(t); return np.where(m, t, 0) @ w / (m @ w)
        Lm = {"mAP": np.stack([X[k[1], k[0]] for k in keys], 1), "mAP@0.50": np.stack([a5[k][:, 0] for k in keys], 1), "mAP@0.75": np.stack([a5[k][:, 1] for k in keys], 1),
              "UW-mAP": np.stack([uw(k) for k in keys], 1), "Correct regions": A["n_correct"] / A["n_gt"], "Duplicate share": A["n_dup"] / np.maximum(A["n_pred"], 1)}
        def within(Z): Z = Z.reshape(len(Z), 37, 11); return rankdata((Z - Z.mean(2, keepdims=True)).reshape(len(Z), 407), axis=1)
        def rho(a, b): a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True); return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
        LR = {k: within(v) for k, v in Lm.items()}; pool = rankdata(Lm["mAP"], axis=1)
        for v in ("as_is", "nodup", "once"):
            Y = {"WER": A[f"err_{v}"] / A["n_ref"], "Text precision": A[f"c_{v}"] / np.maximum(A[f"hyp_{v}"], 1), "Text recall": A[f"c_{v}"] / A["n_ref"]}
            for y, Z in Y.items():
                zr = within(Z)
                for l, lr in LR.items(): q_rows.append(dict(pages=ps, scheme=sch, tau=tau, reading=v, scope="within", layout=l, outcome=y, **dict(zip(("rho", "lo", "hi"), ci(rho(lr, zr))))))
                q_rows.append(dict(pages=ps, scheme=sch, tau=tau, reading=v, scope="pooled", layout="mAP", outcome=y, **dict(zip(("rho", "lo", "hi"), ci(rho(pool, rankdata(Z, axis=1)))))))
            d = Lm["mAP"][0].reshape(37, 11).argmax(1) == Y["WER"][0].reshape(37, 11).argmin(1)
            q_rows.append(dict(pages=ps, scheme=sch, tau=tau, reading=v, scope="best mAP has lowest WER (of 37); mean WER; mean TP", layout="", outcome="", rho=int(d.sum()), lo=Y["WER"][0].mean(), hi=Y["Text precision"][0].mean()))
    for n, r in (("groups", g_rows), ("classes", c_rows), ("order", o_rows), ("rq2", q_rows)): pd.DataFrame(r).to_csv(OUT / f"{n}.csv", index=False)
    print(ps, sch, "done", flush=True)
