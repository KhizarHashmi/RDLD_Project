#!/bin/bash
# all analyses on the new tables; CPU only, low priority
PY=/c/Users/mahme/anaconda3/envs/rodla_layout/python.exe
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=
cd "$(dirname "$0")/.."; D=$(cd ../RDLD_data_rev2 && pwd -W); L=../RDLD_data_rev2/logs; mkdir -p $L
run(){ RDLD_DATA="$D/$1" $PY scripts/$2 ${3:-} > "$L/$1_${2%.py}.log" 2>&1 && echo "ok $1 $2" || echo "FAIL $1 $2"; }
for r in val test val_doc test_doc; do
  run $r p9_refresh_metrics.py; run $r p2_evaluate.py --mrd-only; run $r p3_rq1_interaction.py; run $r p4_rq3_rankings.py
  run $r p4_rq3_robustness.py; run $r p4_per_class.py; run $r p7_rq1_damage_bands.py; run $r p8_detector_exclusion.py
done
run val p4_seed_stability.py; run test p4_seed_stability.py; run val p7_title_sensitivity.py; run test p7_title_sensitivity.py
run test p8_cross_severity_interaction.py; run test p8_geometric_interaction.py
$PY scripts/p9_review_analyses.py > $L/r4.log 2>&1 && echo "ok r4" || echo "FAIL r4"
echo ANALYSES_DONE
