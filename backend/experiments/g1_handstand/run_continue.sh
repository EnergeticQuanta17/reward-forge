#!/usr/bin/env bash
# Continue finished G1 handstand runs for more steps from their final params (network + obs normalizer restored;
# optimizer state restarts, see gpu_worker/train.py "resume"). Writes to a new run dir; the source run is untouched.
# A crashed/requeued seed restarts from the newest checkpoint of the continuation itself (ckpt/latest.json).
# usage: experiments/g1_handstand/run_continue.sh <Env> <dst_name> [seeds] [extra_steps]
#   e.g. run_continue.sh G1HandstandV2 G1HandstandV2_400m "11 23" 200000000
#   source = runs/g1_handstand/<Env>/s<seed>, dest = runs/g1_handstand/<dst_name>/s<seed>
set -u
NAME="${1:?usage: run_continue.sh <Env> <dst_name> [seeds] [extra_steps]}"
DST="${2:?dst_name}"
SEEDS="${3:-11 23}"
EXTRA="${4:-200000000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$(cd "$HERE/../.." && pwd)"
cd "$BACKEND"
N=$(echo $SEEDS | wc -w); i=0; rc=0
for SEED in $SEEDS; do
  S="$BACKEND/runs/g1_handstand/$NAME/s$SEED"; D="$BACKEND/runs/g1_handstand/$DST/s$SEED"; mkdir -p "$D"
  echo "GFLOW_PROGRESS $i/$N"
  if [ -f "$D/result.json" ]; then echo "[g1cont] $DST s$SEED done, skipping"; i=$((i+1)); continue; fi
  [ -f "$S/result.json" ] && [ -f "$S/params.msgpack" ] || { echo "[g1cont] missing source run $S"; rc=1; i=$((i+1)); continue; }
  echo "[g1cont] $DST s$SEED start $(date -Is)"; t0=$(date +%s)
  ok=0
  for attempt in 1 2 3; do
    # (re)write the spec: from the source's final params, or from this run's own newest checkpoint after a crash
    venv-jax/bin/python - "$S" "$D" "$EXTRA" <<'PY'
import json, sys
from pathlib import Path
s, d, extra = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
src = json.loads((s / "result.json").read_text())
base = int(src["training"]["timesteps_done"])
spec = json.loads((s / "spec.json").read_text())
spec["output_dir"] = str(d.resolve())
params, done = str((s / "params.msgpack").resolve()), 0
latest = d / "ckpt" / "latest.json"
if latest.exists():
    lj = json.loads(latest.read_text())
    params, done = lj["params_path"], int(lj["step"])
spec["total_timesteps"] = max(extra - done, 1)
spec["resume"] = {"params_path": params, "steps_before": base + done, "source_run": str(s.resolve()),
                  "continuation_steps_done_before_this_attempt": done}
spec["auto_resume"] = False
(d / "spec.json").write_text(json.dumps(spec, indent=2))
print(f"[g1cont] resume from {params} (total before = {base + done}), training {spec['total_timesteps']} more")
PY
    PYTHONPATH="$BACKEND" venv-jax/bin/python -m gpu_worker "$D/spec.json" >> "$D/worker.stdout.log" 2>> "$D/worker.stderr.log" \
      && { ok=1; break; }
    echo "[g1cont] $DST s$SEED attempt $attempt FAILED (see $D/worker.stderr.log)"
  done
  [ $ok -eq 1 ] || rc=1
  echo "[g1cont] $DST s$SEED end, $(( $(date +%s) - t0 ))s"
  [ -f "$D/result.json" ] && venv-jax/bin/python -c "import json,sys;r=json.load(open(sys.argv[1]));print('GFLOW_METRIC hold=%s seed=$SEED'%(r.get('fitness') or {}).get('mean'))" "$D/result.json"
  i=$((i+1))
done
echo "GFLOW_PROGRESS $N/$N"
exit $rc
