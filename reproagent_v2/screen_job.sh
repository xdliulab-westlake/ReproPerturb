#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
# Preserve the BLAS thread settings used to generate the original prediction logs.
out=${1:-reports/agent_factor_v2}
if [[ $# -eq 0 ]]; then
    set -- "$out" 0 1 2
elif [[ $# -lt 2 ]]; then
    echo 'Usage: bash screen_job.sh OUTPUT_DIR SEARCH_SEED ...' >&2
    exit 2
fi
shift
mkdir -p "$out"
exec 9>"$out/screen.lock"
flock -n 9 || { echo "Another session is working on $out" >&2; exit 1; }
exec > >(tee -a "$out/screen.log") 2>&1
trap 'echo "FAILED line $LINENO $(date -Is)" > "$out/STATUS"' ERR
echo "RUNNING $(date -Is)" > "$out/STATUS"
echo "Running $out; catalog seeds $*; model seeds 43 44 45; $(date -Is)"
python -u resume_agent.py --out "$out" --seeds "$@"
python -u verify_agent.py "$out" --out "$out/verified"
python -u model_seed_report.py "$out" --out "$out/verified"
echo "COMPLETE $(date -Is)" | tee "$out/STATUS"

