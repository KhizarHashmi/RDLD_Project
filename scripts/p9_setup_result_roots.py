"""Revision data roots: junctions to the pages, images and predictions; own results folder (old results untouched)."""
import shutil, subprocess
from pathlib import Path
B = Path(__file__).resolve().parents[2]
OUT = B / "RDLD_data_rev2"
for name, src, doc in [("val", "RDLD_data", None), ("test", "RDLD_data_test", None),
                       ("val_doc", "RDLD_data", 1), ("test_doc", "RDLD_data_test", 1)]:
    d, s = OUT / name, B / src
    (d / "results").mkdir(parents=True, exist_ok=True)
    for j in ("doclaynet", "degraded", "predictions", "ocr", "finetune"):
        if (s / j).exists() and not (d / j).exists():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(d / j), str(s / j)], check=True, stdout=subprocess.DEVNULL)
    for sub in ("p1/eda", "p2/evaluation", "p2/image_quality", "p4/structural"):
        if (s / "results" / sub).exists() and not (d / "results" / sub).exists():
            shutil.copytree(s / "results" / sub, d / "results" / sub)
    print(name, sorted(p.name for p in d.iterdir()))
