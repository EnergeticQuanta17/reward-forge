#!/usr/bin/env bash
# gflow job: verifies, on the real GPU through the real app stack, (1) domain randomisation + the robustness
# evaluation and (2) successive halving, on a Go1 forge (fake designer: no LLM tokens). NOT submitted automatically.
#
#   gbatch --gpus 1 --time 03:00:00 -P rl-studio --name rl-studio-test-gpu-dr-halving scripts/run_gpu_dr_halving_check.sh
#
# Preset "standard" = 4 candidates per generation, so each generation runs rungs 4 -> 2 -> 1 at 25% / 50% / 100% of
# the budget (200k steps by default; override with E2E_TIMESTEPS). Env: E2E_PORT, FORGE_MJX_NUM_ENVS (default 1024),
# E2E_PRESET. Results: logs/e2e-gpu-dr-halving/<tag>/results.json (+ backend.log, rq_worker.log).
# Requires Redis on :6379 (docker compose up redis) and backend/venv-jax.
set -u
cd "$(dirname "$0")/.."
TAG="${E2E_TAG:-$(date +%Y%m%d-%H%M%S)}"
LOGDIR="logs/e2e-gpu-dr-halving/$TAG"; mkdir -p "$LOGDIR"
PORT="${E2E_PORT:-8124}"
export WEBSOCKET_PORT="$PORT" MUJOCO_GL=egl FORGE_MJX_NUM_ENVS="${FORGE_MJX_NUM_ENVS:-1024}" FORGE_LLM_PROVIDER=fake
unset PYTHONPATH
python3 - <<'PY' || { echo "redis not reachable on :6379"; exit 1; }
import socket; socket.create_connection(("localhost", 6379), 2).close()
PY
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; sleep 3; for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null; done; rm -f MUJOCO_LOG.TXT; }
trap cleanup EXIT
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sleep 10; done ) > "$LOGDIR/vram.log" 2>&1 &
PIDS+=($!)
venv/bin/python -m uvicorn main:app --port "$PORT" > "$LOGDIR/backend.log" 2>&1 & PIDS+=($!)
PYTHONPATH="$(pwd)" venv/bin/rq worker high normal low --name "dr-halving-$TAG-$$-w1" --log-format "[w1] %(asctime)s %(message)s" > "$LOGDIR/rq_worker.log" 2>&1 & PIDS+=($!)
for _ in $(seq 1 90); do curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
venv/bin/python scripts/e2e_gpu_dr_halving.py --base "http://localhost:$PORT" --out "$LOGDIR" \
  --preset "${E2E_PRESET:-standard}" --timesteps "${E2E_TIMESTEPS:-200000}"
RC=$?
echo "client exit code $RC"
exit $RC
