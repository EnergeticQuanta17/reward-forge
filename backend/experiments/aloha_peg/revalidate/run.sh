#!/usr/bin/env bash
# Peg forge (forge_bb1934fe4158) re-validation: the forge's exact validation job specs (arms.json: winner reward
# "reach_socket", fitness_direct, Playground default) on 5 FRESH training seeds, 200M steps, 5 test episodes each.
# Combined with the forge's own 5 seeds this gives 10 per arm; the fresh 5 alone are free of the finalist-selection bias.
# Resumable: finished runs (result.json) are skipped; a crashed run resumes from its checkpoints.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; BACKEND="$(cd "$HERE/../../.." && pwd)"; cd "$BACKEND"
OUT="$BACKEND/runs/aloha_peg/revalidate"; SEEDS="71 83 97 101 113"; ARMS="reach_socket fitness_direct default"
N=15; i=0; rc=0
for SEED in $SEEDS; do for ARM in $ARMS; do
  D="$OUT/$ARM/s$SEED"; mkdir -p "$D"; echo "GFLOW_PROGRESS $i/$N"
  if [ ! -f "$D/result.json" ]; then
    venv-jax/bin/python - "$HERE/arms.json" "$ARM" "$SEED" "$D" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["template"]
a.update(seed=int(sys.argv[3]), output_dir=sys.argv[4], keep_checkpoints=2, auto_resume=True)
open(sys.argv[4] + "/job_spec.json", "w").write(json.dumps(a, indent=2))
PY
    echo "[reval] $ARM s$SEED start $(date -Is)"
    PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/job_spec.json" > "$D/worker.log" 2>&1 \
      || PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/job_spec.json" >> "$D/worker.log" 2>&1 || rc=1
  fi
  i=$((i+1))
done; done
echo "GFLOW_PROGRESS $N/$N"
venv-jax/bin/python "$HERE/analyze.py" | tee "$OUT/summary.txt"
exit $rc
