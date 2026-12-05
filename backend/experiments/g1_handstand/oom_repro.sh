#!/usr/bin/env bash
# Reproduce the Warp OOM of jobs 276/277 (every seed died when the 16th of 20 in-training evals started).
# Short run: G1HandstandHold, 20M steps, num_evals 20 (same eval count as the 100M/200M runs, 1/5 of the steps).
#  - dies at eval 16 again  -> the leak is per eval call, not per training step
#  - finishes               -> it depends on steps / episode length, not on the eval count
# nvidia-smi logs per-process VRAM every second (mem.csv). If the worker fails, it is rerun once to exercise
# the new checkpoint auto-resume on the GPU.
# usage (from backend/): experiments/g1_handstand/oom_repro.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$(cd "$HERE/../.." && pwd)"
cd "$BACKEND"
D="$BACKEND/runs/g1_handstand/oom_repro/s11"
rm -rf "$D"; mkdir -p "$D"
venv-jax/bin/python - "$D" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
fit = json.loads(Path("scripts/forge_goals/g1-handstand-hold.fitness.json").read_text())
spec = {"env_id": "Playground-G1HandstandHold", "output_dir": str(d.resolve()), "seed": 11, "num_envs": 8192,
        "total_timesteps": 20_000_000, "num_evals": 20, "reward": None, "keep_checkpoints": 0,
        "fitness": {"per_step_expression": fit["per_step_expression"], "aggregate": fit["aggregate"]},
        "eval": {"seeds": [11, 23, 37, 41, 59], "horizon": 500, "video": True}, "require_gpu": True}
(d / "spec.json").write_text(json.dumps(spec, indent=2))
PY
nvidia-smi --query-compute-apps=timestamp,pid,used_memory --format=csv,noheader,nounits -l 1 > "$D/mem_apps.csv" &
SMI1=$!
nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader,nounits -l 1 > "$D/mem_gpu.csv" &
SMI2=$!
trap 'kill $SMI1 $SMI2 2>/dev/null' EXIT

rc=0
for attempt in 1 2; do
  echo "GFLOW_PROGRESS $((attempt-1))/2"
  echo "[oom] attempt $attempt start $(date -Is)"
  PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/spec.json" \
    >> "$D/worker.stdout.log" 2>> "$D/worker.stderr.log"
  rc=$?
  echo "[oom] attempt $attempt exit $rc $(date -Is)"
  grep -o '"type": "progress", "t": [0-9.]*, "step": [0-9]*' "$D/worker.stdout.log" | tail -3
  grep -c '"type": "checkpoint"' "$D/worker.stdout.log" | sed 's/^/[oom] checkpoint events: /'
  grep -h "out of memory\|Failed to allocate" "$D/worker.stderr.log" | tail -2
  [ $rc -eq 0 ] && break
done
echo "[oom] peak whole-GPU MiB: $(cut -d, -f2 "$D/mem_gpu.csv" | sort -n | tail -1)"
[ -f "$D/result.json" ] && venv-jax/bin/python -c "import json,sys;r=json.load(open(sys.argv[1]));print('GFLOW_METRIC hold=%s resumed_from=%s'%((r.get('fitness') or {}).get('mean'), r['training'].get('resumed_from_step')))" "$D/result.json"
echo "GFLOW_PROGRESS 2/2"
exit $rc
