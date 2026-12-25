#!/usr/bin/env bash
set -Eeuo pipefail
O=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$O/../../reproductions/hypo17_unified_release_20261027_retrain_20261109" && pwd)
PY=$R/env/bin/python
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$O/.mpl" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
test ! -e "$O/run"
mkdir -p "$O/logs"
trap 'echo FAILED:$LINENO > "$O/STATUS"' ERR
echo PREPARE > "$O/STATUS"
cd "$R/run"
"$PY" hypo.py prepare --output "$O/run"
cd "$O/run"
sha256sum weights/*.pt assets/* inputs/examples* > "$O/input_hashes.txt"
echo EXTRACT_FORWARD > "$O/STATUS"
pids=()
for seed in 43 44 45; do
 (
 export CUDA_VISIBLE_DEVICES=$((seed-42))
 "$PY" hypo.py extract --seed "$seed" > "$O/logs/extract$seed.log" 2>&1
 "$PY" hypo.py forward --seed "$seed" > "$O/logs/forward$seed.log" 2>&1
 ) &
 pids+=("$!")
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
test "$failed" = 0
echo SELECT > "$O/STATUS"
"$PY" hypo.py select > "$O/logs/select.log" 2>&1
echo EVALUATE > "$O/STATUS"
"$PY" hypo.py fit-evaluate | tee "$O/logs/fit_evaluate.log"
echo SCORED > "$O/STATUS"

