#!/usr/bin/env bash
# G1 one-leg feasibility probe: default_targeted + fitness_direct, 1 seed x 100M each (~15 min each).
# Skips runs whose result.json exists (safe to requeue). usage: experiments/g1_one_leg/run_probe.sh [arms] [seeds]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$(cd "$HERE/../.." && pwd)"
ARMS="${1:-default_targeted fitness_direct}"
SEEDS="${2:-11}"
OUT="$BACKEND/runs/fair/g1_one_leg"
cd "$BACKEND"
venv-jax/bin/python "$HERE/make_specs.py" --out "$OUT" --arms "$(echo $ARMS | tr ' ' ,)" --seeds "$(echo $SEEDS | tr ' ' ,)" || exit 2
N=$(( $(echo $ARMS | wc -w) * $(echo $SEEDS | wc -w) )); i=0; rc=0
for ARM in $ARMS; do for SEED in $SEEDS; do
  D="$OUT/$ARM/s$SEED"
  echo "GFLOW_PROGRESS $i/$N"
  if [ -f "$D/result.json" ]; then echo "[probe] $ARM s$SEED done, skipping"; i=$((i+1)); continue; fi
  echo "[probe] $ARM s$SEED start $(date -Is)"; t0=$(date +%s)
  PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/spec.json" > "$D/worker.stdout.log" 2> "$D/worker.stderr.log" \
    || { echo "[probe] $ARM s$SEED FAILED (see $D/worker.stderr.log)"; rc=1; }
  echo "[probe] $ARM s$SEED end, $(( $(date +%s) - t0 ))s"
  [ -f "$D/result.json" ] && venv-jax/bin/python -c "import json,sys;r=json.load(open(sys.argv[1]));print('GFLOW_METRIC fitness=%s seed=$SEED'%(r.get('fitness') or {}).get('mean'))" "$D/result.json"
  i=$((i+1))
done; done
echo "GFLOW_PROGRESS $N/$N"
exit $rc
