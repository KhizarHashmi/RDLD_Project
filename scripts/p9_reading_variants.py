"""Reading step per page (C4, C6): the pipeline of p5_ocr_downstream.py with three ways to treat repeated output.

  as_is   every box is read (as in the first version of the paper)
  nodup   duplicate boxes removed before reading: greedy, by score, a box is dropped when its IoU with a kept box is
          at least 0.5, whatever its class
  once    all boxes kept, but each word is read only by the first region that contains it

Also stores, per page, the counts behind the duplicate share and the correct-region rate, so that every quantity can
be recomputed on a bootstrap resample. Output: <root>/results/r2/pages_tau<t>.csv
"""
import sys, json, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np, pandas as pd

REV = Path(os.environ.get("RDLD_REV", Path(__file__).resolve().parents[2] / "RDLD_data_rev2"))
_S = {}


def lev(a, b):
    """Word-level Levenshtein distance, bit-parallel (Myers 1999, Hyyro 2003); exact."""
    if not a or not b:
        return len(a) or len(b)
    pm = defaultdict(int)
    for i, w in enumerate(a):
        pm[w] |= 1 << i
    m = len(a); mask = (1 << m) - 1; top = 1 << (m - 1)
    pv, mv, d = mask, 0, m
    for w in b:
        eq = pm.get(w, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask); mh = pv & xh
        if ph & top: d += 1
        elif mh & top: d -= 1
        ph = ((ph << 1) | 1) & mask; mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask); mv = ph & xv
    return d


def read_once(words, boxes, classes, xycut, PIC):
    keep = [i for i, c in enumerate(classes) if c != PIC]
    if not keep or not words:
        return []
    b = boxes[keep]; left = list(range(len(words))); text = []
    for r in xycut(b):
        x1, y1, x2, y2 = b[r]
        ins = [i for i in left if x1 <= words[i][1] <= x2 and y1 <= words[i][2] <= y2]
        s = set(ins); left = [i for i in left if i not in s]
        ins.sort(key=lambda i: (round(words[i][2] / 8), words[i][1]))
        text += [words[i][0] for i in ins]
    return text


def job(a):
    ps, tau, m, cfg = a
    root = REV / ps
    os.environ["RDLD_DATA"] = str(root)
    import p5_ocr_downstream as D
    import p4_structural_errors as S
    if ps not in _S:
        g = json.loads((root / "doclaynet/annotations.json").read_text(encoding="utf-8"))
        by = defaultdict(list)
        for x in g["annotations"]:
            by[x["image_id"]].append(x)
        _S[ps] = {im["id"]: (S.xyxy([x["bbox"] for x in by[im["id"]]]), [x["category_id"] for x in by[im["id"]]], im["file_name"]) for im in g["images"]}
    pred = defaultdict(list)
    for d in json.loads((root / "predictions" / m / f"{cfg}.json").read_text(encoding="utf-8")):
        if d["score"] >= tau:
            pred[d["image_id"]].append(d)
    rows = []
    for iid, (gb, gc, fn) in _S[ps].items():
        w = json.loads((root / "ocr" / cfg / fn.replace(".png", ".json")).read_text(encoding="utf-8"))
        ds = pred[iid]
        pb = S.xyxy([d["bbox"] for d in ds]) if ds else np.zeros((0, 4))
        pc = np.array([d["category_id"] for d in ds], int); sc = np.array([d["score"] for d in ds])
        k, pk = S.classify_page(gb, np.array(gc), pb, pc, sc)
        keep = []
        if len(ds):
            iou = S.overlaps(pb, pb)[0]
            for j in np.argsort(-sc, kind="mergesort"):
                if all(iou[j, i] < 0.5 for i in keep):
                    keep.append(j)
        keep = sorted(keep)
        ref = D.read(w, gb, gc); rc = Counter(ref)
        r = {"model": m, "config": cfg, "image_id": iid, "n_ref": len(ref), "n_gt": len(gb), "n_correct": int((k == "correct").sum()),
             "n_pred": len(ds), "n_dup": int((pk == "duplicate").sum()), "n_kept": len(keep)}
        for name, hyp in (("as_is", D.read(w, pb, list(pc))), ("nodup", D.read(w, pb[keep], list(pc[keep])) if keep else []),
                          ("once", read_once(w, pb, list(pc), D.xycut, D.PICTURE))):
            r[f"hyp_{name}"] = len(hyp); r[f"c_{name}"] = sum((rc & Counter(hyp)).values()); r[f"err_{name}"] = lev(ref, hyp)
        rows.append(r)
    return rows


def main():
    for ps, tau in (("val", .5), ("test", .5), ("val", .3), ("val", .7)):
        out = REV / ps / "results/r2"; out.mkdir(parents=True, exist_ok=True)
        f = out / f"pages_tau{tau}.csv"
        if f.exists(): continue
        C = pd.read_csv(REV / ps / "degraded/configs.csv").query("severity==2 or kind=='clean'").config
        ms = sorted(p.name for p in (REV / ps / "predictions").iterdir() if p.is_dir())
        with Pool(6) as pool:
            P = pd.DataFrame([r for rs in pool.imap_unordered(job, [(ps, tau, m, c) for m in ms for c in C]) for r in rs])
        P.to_csv(f, index=False)
        old = {(.5): "downstream", .3: "downstream_tau0.3", .7: "downstream_tau0.7"}[tau]
        o = pd.read_csv(REV.parent / ("RDLD_data" if ps == "val" else "RDLD_data_test") / "results/p5" / old / "downstream_pages.csv")
        J = P.merge(o, on=["model", "config", "image_id"])
        has = J.n_ref > 0
        print(ps, tau, len(P), len(J), "max |WER diff| to the old table", (J.err_as_is / J.n_ref - J.WER)[has].abs().max(),
              "hyp words equal", (J.hyp_as_is == J.n_hyp_words).all(), flush=True)
    print("READING_DONE")


if __name__ == "__main__":
    main()
