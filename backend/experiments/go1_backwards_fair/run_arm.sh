#!/usr/bin/env bash
# Run every training seed of one arm sequentially; skips seeds whose result.json exists (safe to requeue).
# usage: experiments/go1_backwards_fair/run_arm.sh <arm> [out_root]
#   arm: default_cmd1.0 | default_cmd1.5 | fitness_direct | forge_unscaled | forge_scaled
set -u
ARM="${1:?usage: run_arm.sh <arm> [out_root]}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$(cd "$HERE/../.." && pwd)"
OUT="${2:-$BACKEND/runs/fair/go1_backwards}"
cd "$BACKEND"
[ -f "$OUT/$ARM/s11/spec.json" ] || venv-jax/bin/python "$HERE/make_specs.py" --out "$OUT"
rc=0
for SEED in 11 23 37 53 71; do
  D="$OUT/$ARM/s$SEED"
  if [ -f "$D/result.json" ]; then echo "[run_arm] $ARM s$SEED done, skipping"; continue; fi
  echo "[run_arm] $ARM s$SEED start $(date -Is)"
  PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/spec.json" > "$D/worker.stdout.log" 2> "$D/worker.stderr.log" \
    || { echo "[run_arm] $ARM s$SEED FAILED (see $D/worker.stderr.log)"; rc=1; }
done
exit $rc
