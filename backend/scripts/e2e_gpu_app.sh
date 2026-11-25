#!/usr/bin/env bash
# gflow job wrapper: starts the real app stack (uvicorn backend + one RQ worker, Redis from docker compose),
# runs scripts/e2e_gpu_app.py against it over REST/WebSocket, tears everything down.
#   gbatch --gpus 1 --time 01:30:00 -P rl-studio --name rl-studio-test-e2e-gpu-app scripts/e2e_gpu_app.sh --stages train
# Extra args go to e2e_gpu_app.py (--stages listing,train,forge,cpu  --tag <name>).
set -u
cd "$(dirname "$0")/.."
TAG=""; ARGS=("$@")
for ((i=0;i<${#ARGS[@]};i++)); do [ "${ARGS[$i]}" = "--tag" ] && TAG="${ARGS[$((i+1))]}"; done
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
LOGDIR="logs/e2e-gpu-app/$TAG"; mkdir -p "$LOGDIR"
PORT="${E2E_PORT:-8123}"
export E2E_FORGE_ENVS="${E2E_FORGE_ENVS:-Brax-Hopper}"
export WEBSOCKET_PORT="$PORT" MUJOCO_GL=egl FORGE_MJX_NUM_ENVS="${FORGE_MJX_NUM_ENVS:-1024}"
unset PYTHONPATH
redis-cli -h localhost ping >/dev/null 2>&1 || python3 - <<'PY' || { echo "redis not reachable on :6379"; exit 1; }
import socket; socket.create_connection(("localhost", 6379), 2).close()
PY
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; sleep 3; for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null; done; rm -f MUJOCO_LOG.TXT; }
trap cleanup EXIT
venv/bin/python -m uvicorn main:app --port "$PORT" > "$LOGDIR/backend.log" 2>&1 & PIDS+=($!)
PYTHONPATH="$(pwd)" venv/bin/rq worker high normal low --name "e2e-$TAG-$$-w1" --log-format "[w1] %(asctime)s %(message)s" > "$LOGDIR/rq_worker.log" 2>&1 & PIDS+=($!)
for _ in $(seq 1 90); do curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
venv/bin/python scripts/e2e_gpu_app.py --base "http://localhost:$PORT" --out "$LOGDIR" "$@"
RC=$?
echo "client exit code $RC"
exit $RC
