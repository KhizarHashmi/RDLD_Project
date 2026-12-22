"""Put the full-sample mAP of the new tables into the copy of metrics_long.csv (the box with id 0 now counts), then mRD."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from rdld import config
R = config.RESULTS; f = R / "p2/evaluation/metrics_long.csv"; M = pd.read_csv(f)
new = np.array([np.nanmean(np.load(R / "p3/boot" / r.model / f"{r.config}.npy", mmap_mode="r")[0]) for r in M.itertuples()])
print(config.DATA_ROOT.name, "largest change of any mAP, points:", round(100 * np.abs(new - M.mAP).max(), 3), "clean:", round(100 * np.abs(new - M.mAP)[M.config == "clean"].max(), 3))
M["mAP"] = new; M["mAP_clean"] = M.model.map(M[M.config == "clean"].set_index("model").mAP)
M["D_pts"] = 100 * (M.mAP_clean - M.mAP); M["D_rel"] = M.D_pts / (100 * M.mAP_clean); M.to_csv(f, index=False)
