"""Paired bootstrap tables with 10,000 resamples, page and document scheme, on a few CPU cores (numba).

Replaces p9_bootstrap_10k_gpu.py. COCO matching (IoU 0.50 to 0.95, at most 100 detections per class and page) and the
101-point AP are written out here and give the same tables as pycocotools + rdld.fastcoco: --check compares them with
the 1,000-resample tables, whose resamples are the first 1,000 of the new ones.

Difference from the first version of the results: pycocotools marks a detection as unmatched when the matched ground
truth has id 0, and our annotation files start at id 0, so the first box of each page set always counted as missed.
Here it counts normally. --check switches the old behaviour back on for the comparison.

Also writes the 300 leave-one-page-out rows for BCa intervals, <root>/results/p3/jack/<model>/<config>.npy (page scheme).
Writes <root>/results/p3/boot/<model>/<config>.npy, (1+B, 11) per-class AP; for clean and severity 2 also
<root>/results/p3/boot5075/<model>/<config>.npy, (1+B, 2) mAP at IoU 0.50 and 0.75.
Resumable: finished tables are skipped.   Env: numba, numpy, pandas.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from multiprocessing import Pool
import numpy as np, pandas as pd
from numba import njit
import polite

REV = Path(os.environ.get("RDLD_REV", Path(__file__).resolve().parents[2] / "RDLD_data_rev2"))
OLD = {("val", 0): "RDLD_data", ("test", 0): "RDLD_data_test", ("val", 1): "RDLD_data_docboot", ("test", 1): "RDLD_data_test_docboot"}
MODELS = ["yolo", "heron", "egret", "heron101", "egretxl", "detr", "ddetr", "rfdetr", "yolo26l", "yolo11m", "yolo11l"]
IOU = np.linspace(.5, .95, 10); THR = np.linspace(0, 1, 101)


@njit(cache=True)
def match(D, G, iou_t, skip):
    """Greedy COCO matching of score-sorted detections D to ground truth G (xywh): (10, n) true positives."""
    n, g = len(D), len(G)
    o = np.zeros((n, g))
    for i in range(n):
        for j in range(g):
            w = min(D[i, 0] + D[i, 2], G[j, 0] + G[j, 2]) - max(D[i, 0], G[j, 0])
            h = min(D[i, 1] + D[i, 3], G[j, 1] + G[j, 3]) - max(D[i, 1], G[j, 1])
            if w > 0 and h > 0:
                x = w * h
                o[i, j] = x / (D[i, 2] * D[i, 3] + G[j, 2] * G[j, 3] - x)
    tp = np.zeros((10, n), np.uint8)
    for t in range(10):
        used = np.zeros(g, np.uint8)
        for i in range(n):
            best, m = min(iou_t[t], 1 - 1e-10), -1
            for j in range(g):
                if used[j] or o[i, j] < best:
                    continue
                best, m = o[i, j], j
            if m >= 0:
                used[m] = 1; tp[t, i] = 1 if m != skip else 0
    return tp


@njit(cache=True)
def ap_all(pages, tp, npos, W, thr):
    """AP per IoU for every row of page weights W."""
    R, n = W.shape[0], len(pages)
    out = np.empty((R, 10))
    pr = np.empty(n); tc = np.empty(n)
    idx = np.empty((10, n), np.int64); cnt = np.zeros(10, np.int64)
    for t in range(10):
        for i in range(n):
            if tp[t, i]:
                idx[t, cnt[t]] = i; cnt[t] += 1
    cum = np.empty(n)
    for r in range(R):
        w = W[r]; P = 0.0
        for i in range(len(npos)):
            P += npos[i] * w[i]
        if P == 0:
            out[r] = np.nan; continue
        s = 0.0
        for i in range(n):
            s += w[pages[i]]; cum[i] = s
        for t in range(10):
            m = 0; c = 0.0
            for k in range(cnt[t]):
                i = idx[t, k]; x = w[pages[i]]
                if x > 0:
                    c += x; tc[m] = c / P; pr[m] = c / cum[i]; m += 1
            for k in range(m - 2, -1, -1):
                if pr[k] < pr[k + 1]: pr[k] = pr[k + 1]
            a = 0.0; k = 0
            for q in range(101):
                while k < m and tc[k] < thr[q]: k += 1
                if k >= m: break
                a += pr[k]
            out[r, t] = a / 101
    return out


_W, _G = {}, {}


def gt(path):
    if path not in _G:
        g = json.loads(path.read_text(encoding="utf-8")); ids = {i: k for k, i in enumerate(sorted(x["id"] for x in g["images"]))}
        by = {}; zero = None
        for a in g["annotations"]:
            key = (a["category_id"], ids[a["image_id"]])
            if a["id"] == 0: zero = key, len(by.get(key, []))
            by.setdefault(key, []).append(a["bbox"])
        if len(_G) > 3: _G.clear()
        _G[path] = ids, {k: np.array(v, float) for k, v in by.items()}, zero
    return _G[path]


def moved(b, M, size):
    x, y, w, h = b.T.astype(np.float32)
    P = np.stack([np.stack([x, y], 1), np.stack([x + w, y], 1), np.stack([x + w, y + h], 1), np.stack([x, y + h], 1)], 1).astype(np.float64)
    q = P @ M[:, :2].T + M[:, 2]; q = (q[..., :2] / q[..., 2:]).astype(np.float32)
    lo, hi = np.clip(q.min(1), 0, size), np.clip(q.max(1), 0, size)
    return np.concatenate([lo, hi - lo], 1).astype(float)


def dst(j, doc):
    ps, m, c, kind = j
    r = REV / (f"{ps}_doc" if doc else ps) / "results"
    return (r / "p8/geometric/equiv_boot" if kind == "equiv" else r / "p3/boot") / m / f"{c}.npy"


def job(a):
    j, check, sev2 = a
    ps, m, cfg, kind = j
    t0 = time.time(); root = REV / ps
    ids, G, zero = gt(root / "doclaynet/annotations.json" if kind == "main" else root / "degraded" / cfg / "annotations.json")
    d = json.loads((root / "predictions" / m / f"{'clean' if kind == 'equiv' else cfg}.json").read_text(encoding="utf-8"))
    img = np.array([ids[x["image_id"]] for x in d]); cat = np.array([x["category_id"] for x in d])
    sc = np.array([x["score"] for x in d]); bb = np.array([x["bbox"] for x in d], float).reshape(-1, 4)
    if kind == "equiv":
        T = json.loads((root / "degraded" / cfg / "transforms.json").read_text(encoding="utf-8"))
        inv = {k: str(i) for i, k in ids.items()}
        for k in np.unique(img):
            s = img == k; bb[s] = moved(bb[s], np.array(T[inv[k]]["M"]), np.array(T[inv[k]]["out_size"]))
    out = {}
    fl = []
    for c in range(1, 12):
        S, TP, PG = [], [], []; npos = np.zeros(300)
        sel = np.nonzero(cat == c)[0]
        sel = sel[np.argsort(img[sel], kind="stable")]
        cuts = np.searchsorted(img[sel], np.arange(301))
        for k in range(300):
            g = G.get((c, k), np.zeros((0, 4))); npos[k] = len(g)
            s = sel[cuts[k]:cuts[k + 1]]
            if not len(s): continue
            s = s[np.argsort(-sc[s], kind="mergesort")[:100]]
            tp = match(bb[s], g, IOU, zero[1] if check and zero and zero[0] == (c, k) else -1); area = bb[s, 2] * bb[s, 3]
            ok = tp.any(0) | ((area >= 0) & (area <= 1e10))         # COCO ignores unmatched boxes of negative area
            S.append(sc[s][ok]); TP.append(tp[:, ok]); PG.append(np.full(ok.sum(), k))
        if S:
            s = np.concatenate(S); o = np.argsort(-s, kind="mergesort")
            tp = np.concatenate(TP, 1)[:, o]; pg = np.concatenate(PG)[o]
            last = np.nonzero(tp.any(0))[0]; n = last[-1] + 1 if len(last) else 0
            fl.append((pg[:n].astype(np.int64), np.ascontiguousarray(tp[:, :n]), npos))
        else:
            fl.append((np.zeros(0, np.int64), np.zeros((10, 0), np.uint8), npos))
    msg = []
    for doc in (0, 1):
        if (ps, doc) not in _W:
            idx = np.load(REV / (f"{ps}_doc" if doc else ps) / "results/p3/boot/resample_index.npy")
            _W[ps, doc] = np.vstack([np.ones((1, 300)), [np.bincount(r[r >= 0], minlength=300) for r in idx], 1 - np.eye(300)]).astype(float)
        W = _W[ps, doc]; A = np.stack([ap_all(*f, W, THR) for f in fl], 1)          # (1+B, 11, 10)
        ap = A.mean(2).astype(np.float32); jack = ap[-300:]; ap = ap[:-300]; A = A[:-300]
        if check:
            f = REV.parent / OLD[ps, doc] / "results" / ("p8/geometric/equiv_boot" if kind == "equiv" else "p3/boot") / m / f"{cfg}.npy"
            if f.exists():
                o = np.load(f)[:1001]
                o2 = REV.parent / OLD[ps, doc] / "results/p3/jack" / m / f"{cfg}.npy"
                if not doc and o2.exists():
                    x = np.load(o2); assert x.shape == jack.shape
                    msg.append(("jack", float(np.nanmax(np.abs(jack - x))), bool(np.array_equal(np.isnan(jack), np.isnan(x)))))
                msg.append((doc, float(np.nanmax(np.abs(ap[:len(o)] - o))), bool(np.array_equal(np.isnan(ap[:len(o)]), np.isnan(o)))))
        else:
            f = dst(j, doc); f.parent.mkdir(parents=True, exist_ok=True)
            if kind == "main" and sev2:
                g = f.parents[2] / "boot5075" / m / f.name; g.parent.mkdir(parents=True, exist_ok=True)
                np.save(g, np.nanmean(A[:, :, [0, 5]], 1).astype(np.float32))
            if not doc and kind == 'main':
                g = REV / ps / 'results/p3/jack' / m / f.name; g.parent.mkdir(parents=True, exist_ok=True); np.save(g, jack)
            t = f.with_suffix(".tmp.npy"); np.save(t, ap); os.replace(t, f)
    return j, time.time() - t0, msg


def main():
    os.environ.setdefault("POLITE_CPUS", "8"); polite.CPUS = int(os.environ["POLITE_CPUS"]); polite.start()
    jobs, sev2, first = [], {}, set()
    for ps in ("test", "val"):
        rd = lambda f: pd.read_csv(REV / ps / "degraded" / f)
        C = rd("configs.csv"); first |= set(C.config); sev2[ps] = set(C.query("severity==2 or kind=='clean'").config)
        ex = [rd(f) for f in ("configs_order.csv", "configs_rep.csv", "configs_xsev.csv") if (REV / ps / "degraded" / f).exists()]
        jobs += [(ps, m, c, "main") for m in MODELS for c in dict.fromkeys(pd.concat([C] + ex).config)]
        if (REV / ps / "degraded/configs_geom.csv").exists():
            Q = rd("configs_geom.csv")
            jobs += [(ps, m, c, "geom") for c in Q.config for m in MODELS] + [(ps, m, c, "equiv") for c in Q[Q.kind == "geom_single"].config for m in MODELS]
    check = "--check" in sys.argv
    if check:
        rng = np.random.default_rng(5)
        e = [j for j in jobs if j[3] == "equiv"]; g = [j for j in jobs if j[3] == "geom"]
        jobs = [("test", "egret", "clean", "main"), ("val", "egret", "clean", "main")] + [e[3], e[15], g[7]] + [jobs[i] for i in rng.choice(len(jobs), 45, replace=False)]
    else:
        jobs = [j for j in jobs if not (dst(j, 0).exists() and dst(j, 1).exists() and
                (j[3] != "main" or j[2] not in sev2[j[0]] or all((dst(j, k).parents[2] / "boot5075" / j[1] / f"{j[2]}.npy").exists() for k in (0, 1))))]
        jobs.sort(key=lambda j: j[2] not in first)
    print("jobs", len(jobs), flush=True)
    t0, worst, n = time.time(), 0, 0
    with Pool(int(os.getenv("WORKERS", "3"))) as pool:
        for i, (j, dt, msg) in enumerate(pool.imap_unordered(job, [(j, check, j[2] in sev2[j[0]]) for j in jobs]), 1):
            for doc, d, nan in msg:
                n += 1; worst = max(worst, d if nan else 9)
                if d > 1e-6 or not nan: print("DIFF", j, doc, d, nan, flush=True)
            if i % 100 == 0 or i == len(jobs): print(f"{i}/{len(jobs)} {time.time()-t0:.0f}s last {dt:.1f}s", flush=True)
    print(f"compared {n} worst {worst} DONE" if check else "BOOT_DONE", flush=True)


if __name__ == "__main__":
    main()
