#!/usr/bin/env bash
set -euo pipefail
O=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$O/../../reproductions/hypo17_unified_release_20261027_retrain_20261109" && pwd)
cd "$O/run"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$O/.mpl"
test -f "$O/direction15/evaluate_direction.py"
for seed in 43 44 45; do
  test ! -e "$O/direction15/seed$seed"
done
for seed in 43 44 45; do
  CUDA_VISIBLE_DEVICES=$((seed-42)) "$R/env/bin/python" "$O/direction15/evaluate_direction.py" --flow-checkpoint "$PWD/weights/seed$seed.pt" --pair-records "$PWD/assets/pair_records.pt" --pathway-base "$PWD/assets/pathway_base.pt" --split-manifest "$PWD/assets/context_split.csv" --output-dir "$O/direction15/seed$seed" --context-drug-count 2 --tail-fraction .10 --activity-strength 1.5 --batch-size 24 --n-ode-steps 20 --device cuda > "$O/logs/direction15_$seed.log" 2>&1
done
echo 'Direction 1.5 done'
