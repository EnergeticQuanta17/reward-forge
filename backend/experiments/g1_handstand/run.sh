#!/usr/bin/env bash
# G1 handstand (our own env, gpu_worker/custom_envs): train the env's own reward on N seeds, sequentially.
# Skips seeds whose result.json exists (safe to requeue).
# usage: experiments/g1_handstand/run.sh <G1HandstandHold|G1Handstand> [seeds] [timesteps]
set -u
NAME="${1:?usage: run.sh <G1HandstandHold|G1Handstand|G1HandstandHoldV2|G1HandstandV2> [seeds] [timesteps]}"
SEEDS="${2:-11 23 37}"
STEPS="${3:-0}"   # 0 = the env's PPO default (Hold 100M, kick-up 200M)
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$(cd "$HERE/../.." && pwd)"
OUT="$BACKEND/runs/g1_handstand/$NAME"
cd "$BACKEND"
N=$(echo $SEEDS | wc -w); i=0; rc=0
for SEED in $SEEDS; do
  D="$OUT/s$SEED"; mkdir -p "$D"
  echo "GFLOW_PROGRESS $i/$N"
  if [ -f "$D/result.json" ]; then echo "[g1hs] $NAME s$SEED done, skipping"; i=$((i+1)); continue; fi
  venv-jax/bin/python - "$NAME" "$SEED" "$STEPS" "$D" <<'PY'
import json, sys
from pathlib import Path
name, seed, steps, d = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
fit = json.loads(Path("scripts/forge_goals/g1-handstand-hold.fitness.json").read_text())
horizon = {"G1HandstandHold": 500, "G1Handstand": 750, "G1HandstandHoldV2": 500, "G1HandstandV2": 750, "G1HandstandV3": 750}[name]
spec = {"env_id": f"Playground-{name}", "output_dir": str(d.resolve()), "seed": seed, "num_envs": 8192, "reward": None,
        "fitness": {"per_step_expression": fit["per_step_expression"], "aggregate": fit["aggregate"]},
        "eval": {"seeds": [11, 23, 37, 41, 59], "horizon": horizon, "video": True}, "require_gpu": True,
        "keep_checkpoints": 0}   # every epoch checkpoint kept (ckpt/), auto-resume on rerun
if steps:
    spec["total_timesteps"] = steps
(d / "spec.json").write_text(json.dumps(spec, indent=2))
PY
  echo "[g1hs] $NAME s$SEED start $(date -Is)"; t0=$(date +%s)
  # a crash (e.g. the Warp OOM of jobs 276/277/299) is retried up to twice: the worker auto-resumes from ckpt/latest.json
  ok=0
  for attempt in 1 2 3; do
    PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/spec.json" >> "$D/worker.stdout.log" 2>> "$D/worker.stderr.log" \
      && { ok=1; break; }
    echo "[g1hs] $NAME s$SEED attempt $attempt FAILED (see $D/worker.stderr.log)"
    [ -f "$D/ckpt/latest.json" ] || break
  done
  [ $ok -eq 1 ] || rc=1
  echo "[g1hs] $NAME s$SEED end, $(( $(date +%s) - t0 ))s"
  [ -f "$D/result.json" ] && venv-jax/bin/python -c "import json,sys;r=json.load(open(sys.argv[1]));print('GFLOW_METRIC hold=%s seed=$SEED'%(r.get('fitness') or {}).get('mean'))" "$D/result.json"
  i=$((i+1))
done
echo "GFLOW_PROGRESS $N/$N"
exit $rc
