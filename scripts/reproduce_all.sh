#!/usr/bin/env bash
# One-command regeneration of every table and figure reported in the manuscript,
# including the repeated training subsets behind the stability analysis
# (step 9, about two hours on 8 cores) and the near-duplicate sensitivity analysis.
# Usage: bash scripts/reproduce_all.sh            (full pipeline, hours on 8 cores)
#        STAGE=verify bash scripts/reproduce_all.sh  (steps 1-3, 7, 10: labels + audits only, minutes)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
STAGE=${STAGE:-full}

echo "[1/10] label self-checks"
$PY scripts/verify_labels.py

echo "[2/10] dataset statistics"
$PY scripts/report_stats.py

echo "[3/10] epsilon-scaling audit"
$PY scripts/check_eps_scaling.py

if [ "$STAGE" = "verify" ]; then
  echo "[7/10] TQE P0 audits (feature ablation, zero handling, distribution shift)"
  $PY scripts/tqe_p0_audits.py
  echo "[10/10] reproducibility manifest"
  $PY scripts/build_repro_manifest.py
  exit 0
fi

echo "[4/10] four protocols, five seeds, headline configuration"
$PY scripts/train_models.py --protocols grouped loso scale crosssrc --models ridge rf xgb --tag v8

# Keep model/target sets explicit: the two-model defaults would silently shrink the published
# artefacts (stats_tests.csv 12 -> 4 rows, per_row_errors.csv, stats_bootstrap.csv and Figure 7).
echo "[5/10] targeted-removal ablations"
$PY scripts/train_models.py --protocols crosssrc --models ridge rf xgb \
    --targets logical_t_count physical_qubits --tag v8nc --drop-clifford-train
$PY scripts/train_models.py --protocols crosssrc --models ridge rf xgb \
    --targets logical_t_count physical_qubits --tag v8ndyn \
    --drop-algos-train ae dynamic_qft ghz_dynamic iqpe

echo "[6/10] statistical tests and seed variance"
$PY scripts/stats_tests.py --bootstrap 2000 --models ridge rf xgb
$PY scripts/seed_variance.py

echo "[7/10] TQE P0 audits"
$PY scripts/tqe_p0_audits.py

echo "[8/10] figures and supplementary analyses"
$PY scripts/make_figures.py
$PY scripts/make_figure7.py
$PY scripts/make_figure0.py
$PY scripts/dedup_sensitivity.py

echo "[9/10] repeated training subsets (Protocols B-D, five resamples)"
i=0
while [ $i -lt ${SHARDS:-6} ]; do
  RR_JOBS=${RR_JOBS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} \
    $PY scripts/p1_repeated_runs.py --shard "$i" --shards "${SHARDS:-6}" > "logs/p1_shard$i.log" 2>&1 &
  i=$((i+1))
done
wait
$PY scripts/p1_repeated_runs.py --merge

echo "[10/10] reproducibility manifest"
$PY scripts/build_repro_manifest.py
echo "done — paper/ contains the working manuscript draft (submission copy maintained separately)"
