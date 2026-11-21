#!/bin/bash

# ==============================================================================
# RQ Worker Startup Script
# ==============================================================================
# This script starts multiple RQ workers for the job queue system.
# Each worker can process jobs from high, normal, and low priority queues.
#
# Usage:
#   ./start_workers.sh [num_workers]                 # background daemons (nohup)
#   ./start_workers.sh --foreground [num_workers]    # attached to the terminal
#
# Examples:
#   ./start_workers.sh                 # Start 3 background workers (default)
#   ./start_workers.sh 5               # Start 5 background workers
#   ./start_workers.sh --foreground 2  # 2 workers in the foreground (used by `make dev-workers`)
#
# Code reloading: the default RQ worker forks a fresh "work horse" process per job and the
# horse imports jobs.worker (and everything it uses) itself, so every NEW job already runs the
# current code on disk without restarting workers. `make dev-workers` additionally restarts
# the foreground workers on *.py changes (via watchfiles).
#
# Foreground shutdown semantics (Ctrl-C, or a watchfiles restart): the first SIGINT/SIGTERM
# is forwarded once to every worker as a WARM shutdown -- idle workers exit immediately, a
# busy worker stops taking jobs and exits after its in-flight training job FINISHES (jobs are
# not re-queued). A second signal (sent more than 2s later) forces a COLD shutdown, which
# kills in-flight jobs; RQ then marks them failed and the forge records the failure.
# ==============================================================================

FOREGROUND=0
if [ "${1:-}" = "--foreground" ]; then
    FOREGROUND=1
    shift
fi

# Number of workers to start (default: 3)
NUM_WORKERS=${1:-3}

# Color codes for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  RQ Worker Startup Script${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Check if Redis is running
echo -e "${YELLOW}Checking Redis connection...${NC}"
if redis-cli ping > /dev/null 2>&1; then
    echo -e "${GREEN}✓ Redis is running${NC}"
else
    echo -e "${RED}✗ Redis is not running!${NC}"
    echo -e "${YELLOW}Please start Redis first:${NC}"
    echo -e "  ${BLUE}redis-server${NC}"
    exit 1
fi

# Check if rq is installed
RQ_BIN="rq"
if [ -f "venv/bin/rq" ]; then
    RQ_BIN="venv/bin/rq"
elif ! command -v rq &> /dev/null; then
    echo -e "${RED}✗ RQ is not installed!${NC}"
    echo -e "${YELLOW}Please install dependencies:${NC}"
    echo -e "  ${BLUE}pip install -r requirements.txt${NC}"
    exit 1
fi

REDIS_URL="redis://${REDIS_HOST:-localhost}:${REDIS_PORT:-6379}/${REDIS_DB:-0}"

if [ "$FOREGROUND" = "1" ]; then
    # Unique names, so no clash with daemon workers or stale registrations (no cleanup needed:
    # dead workers' keys expire on their own).
    TAG="dev-$(hostname -s 2>/dev/null || echo host)-$$"
    # Job control puts every worker in its own process group, so a terminal Ctrl-C reaches
    # only this script; the trap below forwards exactly one signal per stage. (Two signals in
    # a row would make RQ cold-shutdown and kill the running job.)
    set -m
    PIDS=()
    FIRST_SIGNAL_AT=""
    on_signal() {
        if [ -z "$FIRST_SIGNAL_AT" ]; then
            FIRST_SIGNAL_AT=$SECONDS
            echo -e "${YELLOW}Warm shutdown: workers finish their current job, then exit (signal again to force).${NC}"
            kill -INT "${PIDS[@]}" 2>/dev/null
        elif [ $((SECONDS - FIRST_SIGNAL_AT)) -ge 2 ]; then
            echo -e "${RED}Cold shutdown: killing in-flight jobs.${NC}"
            kill -TERM "${PIDS[@]}" 2>/dev/null
        fi
    }
    trap on_signal INT TERM

    for i in $(seq 1 "$NUM_WORKERS"); do
        NAME="${TAG}-${i}"
        env PYTHONPATH="$(pwd):${PYTHONPATH:-}" OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES "$RQ_BIN" worker high normal low \
            --url "$REDIS_URL" --name "$NAME" \
            --log-format "[worker-${i}] %(asctime)s %(message)s" --date-format "%H:%M:%S" &
        WORKER_PID=$!
        PIDS+=("$WORKER_PID")
        echo -e "${GREEN}✓ worker-${i} started in foreground as ${NAME} (PID: ${WORKER_PID})${NC}"
    done

    # `wait` returns early whenever a trapped signal arrives; keep waiting until all exit.
    while :; do
        ALIVE=0
        for pid in "${PIDS[@]}"; do
            kill -0 "$pid" 2>/dev/null && ALIVE=1
        done
        [ "$ALIVE" = "0" ] && break
        wait 2>/dev/null
    done
    echo -e "${GREEN}All foreground workers exited.${NC}"
    exit 0
fi

# Clean up stale registrations for the worker names we are about to use (a leftover
# rq:worker:<name> key makes RQ refuse to start a worker with that name). Only these names
# are touched, so foreground dev workers and other daemons keep their registrations.
echo -e "${YELLOW}Cleaning up stale RQ worker registrations...${NC}"
for i in $(seq 1 $NUM_WORKERS); do
    redis-cli -n "${REDIS_DB:-0}" DEL "rq:worker:worker-$i" > /dev/null
    redis-cli -n "${REDIS_DB:-0}" SREM rq:workers "rq:worker:worker-$i" > /dev/null
done
echo -e "${GREEN}✓ Done${NC}"

echo ""
echo -e "${YELLOW}Starting ${NUM_WORKERS} RQ workers...${NC}"
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# Start workers in background
for i in $(seq 1 $NUM_WORKERS); do
    WORKER_NAME="worker-$i"
    LOG_FILE="logs/worker-$i.log"

    echo -e "${YELLOW}Starting ${WORKER_NAME}...${NC}"

    # Start worker in background, logging to file
    # Set OBJC_DISABLE_INITIALIZE_FORK_SAFETY for macOS compatibility and set PYTHONPATH
    nohup env PYTHONPATH="$(pwd):${PYTHONPATH:-}" OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES "$RQ_BIN" worker high normal low \
        --name "$WORKER_NAME" \
        --verbose \
        > "$LOG_FILE" 2>&1 &

    WORKER_PID=$!
    disown $WORKER_PID 2>/dev/null
    echo -e "${GREEN}✓ ${WORKER_NAME} started (PID: $WORKER_PID)${NC}"
    echo -e "  ${BLUE}Log file: $LOG_FILE${NC}"
done

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  All workers started successfully!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${YELLOW}Worker Management:${NC}"
echo -e "  ${BLUE}View all workers:${NC}"
echo -e "    rq info"
echo -e "  ${BLUE}Monitor workers:${NC}"
echo -e "    rq info --interval 1"
echo -e "  ${BLUE}View worker logs:${NC}"
echo -e "    tail -f logs/worker-*.log"
echo -e "  ${BLUE}Stop all workers:${NC}"
echo -e "    ./stop_workers.sh"
echo ""
echo -e "${YELLOW}Queue Monitoring:${NC}"
echo -e "  ${BLUE}View queue status:${NC}"
echo -e "    rq info --only-queues"
echo -e "  ${BLUE}View failed jobs:${NC}"
echo -e "    rq info --only-failed"
echo ""
