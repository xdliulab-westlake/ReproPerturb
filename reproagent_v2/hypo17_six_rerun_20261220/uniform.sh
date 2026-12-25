#!/usr/bin/env bash
set -euo pipefail
O=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$O/../../reproductions/hypo17_unified_release_20261027_retrain_20261109" && pwd)
PY="$R/env/bin/python"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$O/.mpl" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$O/run"
for variant in original high low; do
 case $variant in
 original) dest="$O/uniform075";;
 high) dest="$O/uniform150";;
 low) dest="$O/uniform025";;
 esac
 mkdir "$dest"
 cp -r src inputs features SHARED_FOLDS.json SHARED_UNKNOWN_K.json hypo.py "$dest/"
 mkdir -p "$dest/experiments/combination_growth"
 cp -r experiments/combination_growth/data "$dest/experiments/combination_growth/"
 "$PY" - "$variant" "$dest" <<'PY'
import json,sys,pathlib
c=json.load(open('SHARED_CONFIG.json'))
c['variant']=sys.argv[1]
grid=json.load(open('training_selection/RELATION_GRID.json'))
items=[row for row in grid if all(row[k]==c[k] for k in ['kernel','identity_alpha','direction_alpha','variant'])]
assert len(items)==1
(pathlib.Path(sys.argv[2])/'SHARED_CONFIG.json').write_text(json.dumps(items[0],indent=2))
PY
 pids=()
 for seed in 43 44 45; do
   mkdir -p "$dest/models/seed$seed" "$dest/forward/seed$seed"
   case $variant in
   original) cp -r "forward/seed$seed/contextual" "$dest/forward/seed$seed/";;
   high) cp -r "$O/direction15/seed$seed" "$dest/forward/seed$seed/contextual";;
   low)
     CUDA_VISIBLE_DEVICES=$((seed-42)) PYTHONPATH="$PWD/src" "$PY" "$O/direction15/evaluate_direction.py" --flow-checkpoint "$PWD/weights/seed$seed.pt" --pair-records "$PWD/assets/pair_records.pt" --pathway-base "$PWD/assets/pathway_base.pt" --split-manifest "$PWD/assets/context_split.csv" --output-dir "$dest/forward/seed$seed/contextual" --context-drug-count 2 --tail-fraction .10 --activity-strength .25 --batch-size 24 --n-ode-steps 20 --device cuda > "$O/logs/direction025_$seed.log" 2>&1 &
     pids+=("$!");;
   esac
 done
 for p in "${pids[@]}"; do wait "$p"; done
 echo "$variant"
 (cd "$dest" && "$PY" hypo.py fit-evaluate) | tee "$O/logs/refit_$variant.log"
done

