#!/usr/bin/env bash
# gflow job wrapper: ONE full Reward Forge on a GPU (mjx) env with the LOCAL designer/judge (llama-server),
# through the real app stack (uvicorn + one RQ worker + Redis), then export it as a website showcase.
#   gbatch --gpus 1 --time 03:00:00 -P rl-studio --name rl-studio-train-forge-go1 \
#     scripts/run_gpu_forge_local.sh --env Playground-Go1JoystickFlatTerrain --slug go1-trot-backwards \
#       --goal "Trot backwards steadily while keeping the body level"
# Args go to scripts/forge_local_gpu.py (--env --goal --slug [--preset quick] [--fitness-json f] [--tag t]).
# Env knobs: FORGE_GPU_SEARCH_TIMESTEPS (per-candidate PPO steps, validation uses 2x), FORGE_MJX_NUM_ENVS,
#            E2E_PORT, FORGE_LOCAL_JUDGE_MODEL, FORGE_STOP_SCORE (stop once a full-budget candidate reaches it),
#            FORGE_SEARCH_SEEDS (training seeds per candidate/rung, scored on the mean; default 1),
#            FORGE_PLATEAU_PATIENCE / FORGE_PLATEAU_MIN_DELTA (stop after N generations without improving the best
#            fitness by > delta or the funnel depth; default off / 0.01).
#
# Preemption (gflow --preemptible --preempt-grace 5m): safe. The driver (forge_local_gpu.py) watches
# $GFLOW_PREEMPT_FILE / SIGTERM, leaves the forge running-but-resumable (never cancelled), writes
# <logdir>/resume_state.json and exits 0; this wrapper then stops the stack (uvicorn first so the orchestrator shuts
# down cleanly, then the RQ worker + its training horse, then llama-server) and exits 0. gflow requeues the job
# under the same id with GFLOW_RESTART_COUNT > 0: the driver re-attaches to the SAME forge (the backend's
# resume_all() restarts its loop) and training jobs that died with the worker are re-enqueued from scratch
# (FORGE_REQUEUE_ORPHANS=1, set below on restarts). This wrapper cannot `exec` the driver because it owns the
# child processes (uvicorn, rq worker, llama-server); instead it traps TERM/INT, forwards TERM to the driver only,
# and keeps waiting for it so the driver can save its state inside the grace period.
# The GPU is handed over inside the forge: llama-server (exclusive GPU lock) <-> mjx training (exclusive lock);
# the driver logs every owner change to <logdir>/gpu_timeline.jsonl (GET /api/gpu/telemetry + nvidia-smi).
set -u
cd "$(dirname "$0")/.."
TAG=""; ARGS=("$@")
for ((i=0;i<${#ARGS[@]};i++)); do [ "${ARGS[$i]}" = "--tag" ] && TAG="${ARGS[$((i+1))]}"; done
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
LOGDIR="logs/gpu-forge-local/$TAG"; mkdir -p "$LOGDIR"
PORT="${E2E_PORT:-8124}"
RESTARTS="${GFLOW_RESTART_COUNT:-0}"
if [ "$RESTARTS" -gt 0 ] 2>/dev/null; then
  export FORGE_REQUEUE_ORPHANS=1   # the whole previous stack is dead: re-enqueue forge jobs it left in "started"
  # a previous segment killed with SIGKILL may have left its own children behind (same port / worker name only)
  pkill -f "llama-server.*--port ${FORGE_LOCAL_PORT:-8081}" 2>/dev/null
  pkill -f "rq worker.*forge-$TAG-" 2>/dev/null
  pkill -f "uvicorn main:app --port $PORT" 2>/dev/null
  sleep 3
fi
export FORGE_LLM_PROVIDER=local
export FORGE_LOCAL_LLAMA_SERVER="${FORGE_LOCAL_LLAMA_SERVER:-/home/preetham/Desktop/Experiments/LLM_Workspace/1_inference_and_serving/qwen_3.8_27b_inference_optimization/llama.cpp/build/bin/llama-server}"
export FORGE_LOCAL_MODELS_DIR="${FORGE_LOCAL_MODELS_DIR:-/home/preetham/models/gguf/qwen3.8-27b}"
export FORGE_LOCAL_MODELS_FILE="${FORGE_LOCAL_MODELS_FILE:-$PWD/scripts/forge_goals/local-models-forge.json}"
export FORGE_LOCAL_JUDGE_MODEL="${FORGE_LOCAL_JUDGE_MODEL:-qwen3.8-27b-iq4xs-offload}"
export FORGE_LOCAL_STARTUP_TIMEOUT_S="${FORGE_LOCAL_STARTUP_TIMEOUT_S:-900}"
export WEBSOCKET_PORT="$PORT" MUJOCO_GL=egl FORGE_MJX_NUM_ENVS="${FORGE_MJX_NUM_ENVS:-2048}"
export FORGE_GPU_SEARCH_TIMESTEPS="${FORGE_GPU_SEARCH_TIMESTEPS:-5000000}"
unset PYTHONPATH
{
  echo "=== $(date -Is) forge-local job ${GFLOW_JOB_ID:-?} restart=$RESTARTS tag=$TAG args=$*"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
  df -h / | tail -1
  env | grep -E '^(FORGE_|WEBSOCKET_PORT|MUJOCO_GL)' | sort
} | tee -a "$LOGDIR/job_start.txt"
python3 - <<'PY' || { echo "redis not reachable on :6379"; exit 1; }
import socket; socket.create_connection(("localhost", 6379), 2).close()
PY
# nothing else may hold the model port or the GPU lock
pgrep -af llama-server && { echo "a llama-server is already running; refusing to start"; exit 1; }
PIDS=()
kill_tree() { local sig=$1 pid=$2 c; for c in $(pgrep -P "$pid" 2>/dev/null); do kill_tree "$sig" "$c"; done; kill "-$sig" "$pid" 2>/dev/null; }
cleanup() {
  # uvicorn first (PIDS[0]): its shutdown hook stops the forge loops WITHOUT touching forge status, and nothing
  # is calling llama-server / the worker any more when they die (no half-failed judge call is recorded).
  kill -TERM "${PIDS[0]}" 2>/dev/null
  for _ in $(seq 1 20); do kill -0 "${PIDS[0]}" 2>/dev/null || break; sleep 1; done
  for p in "${PIDS[@]}"; do kill_tree TERM "$p"; done; sleep 3; for p in "${PIDS[@]}"; do kill_tree KILL "$p"; done
  pkill -f "llama-server.*--port ${FORGE_LOCAL_PORT:-8081}" 2>/dev/null; rm -f MUJOCO_LOG.TXT; }
trap cleanup EXIT
DRIVER_PID=""; PREEMPTED=0
on_term() { PREEMPTED=1; echo "wrapper: TERM/INT received, forwarding to driver ${DRIVER_PID:-?}"; [ -n "$DRIVER_PID" ] && kill -TERM "$DRIVER_PID" 2>/dev/null; }
trap on_term TERM INT
venv/bin/python -m uvicorn main:app --port "$PORT" >> "$LOGDIR/backend.log" 2>&1 & PIDS+=($!)
PYTHONPATH="$(pwd)" venv/bin/rq worker high normal low --name "forge-$TAG-$$-w1" --log-format "[w1] %(asctime)s %(message)s" >> "$LOGDIR/rq_worker.log" 2>&1 & PIDS+=($!)
for _ in $(seq 1 90); do curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
venv/bin/python -u scripts/forge_local_gpu.py --base "http://localhost:$PORT" --out "$LOGDIR" "$@" &
DRIVER_PID=$!
# `wait` returns early (>128) when a trapped signal arrives; keep waiting until the driver itself is gone
wait "$DRIVER_PID"; RC=$?
while kill -0 "$DRIVER_PID" 2>/dev/null; do wait "$DRIVER_PID"; RC=$?; done
# driver killed by the forwarded TERM before it could exit by itself: its state file was written when the forge id
# became known, so the run is still resumable -> report a clean stop
if [ "$PREEMPTED" = 1 ] && { [ "$RC" = 143 ] || [ "$RC" = 130 ]; }; then RC=0; fi
echo "driver exit code $RC (preempted=$PREEMPTED)"
cp -f logs/local-model-*.log "$LOGDIR/" 2>/dev/null
nvidia-smi --query-gpu=memory.used --format=csv | tee -a "$LOGDIR/nvidia-smi-end.txt"
exit $RC
