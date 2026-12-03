#!/usr/bin/env bash
# Run every training seed of one arm sequentially; skips seeds whose result.json exists (safe to requeue).
# usage: experiments/go1_handstand/run_arm.sh <arm> [out_root] [seeds]
#   arm: expert_default | fitness_direct | forge_v4_scaled | <winner arm created with make_specs.py --winner>
#   seeds: space-separated subset, default "11 23 37 53 71"
set -u
ARM="${1:?usage: run_arm.sh <arm> [out_root] [seeds]}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$(cd "$HERE/../.." && pwd)"
OUT="${2:-$BACKEND/runs/fair/go1_${GO1_TASK:-handstand}}"   # GO1_TASK=footstand for Go1Footstand
SEEDS="${3:-11 23 37 53 71}"
cd "$BACKEND"
[ -f "$OUT/$ARM/s11/spec.json" ] || venv-jax/bin/python "$HERE/make_specs.py" --out "$OUT"
N=$(echo $SEEDS | wc -w); i=0; rc=0
for SEED in $SEEDS; do
  D="$OUT/$ARM/s$SEED"
  echo "GFLOW_PROGRESS $i/$N"
  if [ -f "$D/result.json" ]; then echo "[run_arm] $ARM s$SEED done, skipping"; i=$((i+1)); continue; fi
  echo "[run_arm] $ARM s$SEED start $(date -Is)"
  t0=$(date +%s)
  PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/spec.json" > "$D/worker.stdout.log" 2> "$D/worker.stderr.log" \
    || { echo "[run_arm] $ARM s$SEED FAILED (see $D/worker.stderr.log)"; rc=1; }
  echo "[run_arm] $ARM s$SEED end, $(( $(date +%s) - t0 ))s"
  [ -f "$D/result.json" ] && venv-jax/bin/python -c "import json,sys;r=json.load(open(sys.argv[1]));print('GFLOW_METRIC fitness=%s seed=$SEED'%(r.get('fitness') or {}).get('mean'))" "$D/result.json"
  i=$((i+1))
done
echo "GFLOW_PROGRESS $N/$N"
exit $rc
