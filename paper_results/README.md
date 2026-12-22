# Result tables of the paper (IJDAR revision v6)

These are the CSV tables behind every number in the paper. They were produced by `scripts/p9_run_analyses.sh` after
`scripts/p9_bootstrap_10k.py` (see `docs/PIPELINE.md`, Section 5).

| Folder | Content |
|---|---|
| `val/`, `test/` | validation and test page sets, page bootstrap (10,000 resamples) |
| `val_doc/`, `test_doc/` | the same with the two-stage document bootstrap |
| `val/lists/`, `test/lists/` | `page_list.csv` (the 300 sampled pages, with source document and category) and the condition lists (`condition_list*.csv`) |
| `review_v6/` | analyses added in the revision: groups of pairs, region classes with intervals, order effects, RQ2 correlations with intervals for three readings, and `manuscript_numbers.csv` (every number in the text) |

The bootstrap resample tables (`.npy`, several GB) are not included; `p9_bootstrap_10k.py` rebuilds them from the
predictions. The fine-tuned RF-DETR weights are available from the corresponding author on request.
