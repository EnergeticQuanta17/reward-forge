#!/bin/bash

# ==============================================================================
# RQ Worker Stop Script
# ==============================================================================
# This script stops all running RQ workers gracefully.
#
# Usage:
#   ./stop_workers.sh            # warm shutdown: busy workers finish their current job
#   ./stop_workers.sh --force    # cold shutdown: in-flight jobs are killed (RQ marks them failed)
#
# STOP_TIMEOUT (default 15s) is how long to wait for workers to exit before reporting.
# ==============================================================================

FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1
STOP_TIMEOUT=${STOP_TIMEOUT:-15}

# Color codes for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  RQ Worker Stop Script${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Find all RQ worker processes
echo -e "${YELLOW}Finding RQ worker processes...${NC}"
WORKER_PIDS=$(ps aux | grep '[r]q worker' | awk '{print $2}')

if [ -z "$WORKER_PIDS" ]; then
    echo -e "${YELLOW}No RQ workers found running.${NC}"
    exit 0
fi

echo -e "${YELLOW}Found worker PIDs: $WORKER_PIDS${NC}"
echo ""

# Stop each worker gracefully
for PID in $WORKER_PIDS; do
    echo -e "${YELLOW}Stopping worker (PID: $PID)...${NC}"
    kill -TERM $PID 2>/dev/null

    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Worker $PID stopped${NC}"
    else
        echo -e "${RED}✗ Failed to stop worker $PID${NC}"
    fi
done

if [ "$FORCE" = "1" ]; then
    # A second SIGTERM makes RQ cold-shutdown: it kills the work horse and fails the job.
    sleep 1
    for PID in $WORKER_PIDS; do kill -TERM $PID 2>/dev/null; done
fi

# Wait for shutdown (a warm shutdown lasts as long as the in-flight training job)
echo ""
echo -e "${YELLOW}Waiting up to ${STOP_TIMEOUT}s for workers to shut down...${NC}"
for _ in $(seq 1 "$STOP_TIMEOUT"); do
    REMAINING_PIDS=$(ps aux | grep '[r]q worker' | awk '{print $2}')
    [ -z "$REMAINING_PIDS" ] && break
    sleep 1
done

REMAINING_PIDS=$(ps aux | grep '[r]q worker' | awk '{print $2}')
if [ -z "$REMAINING_PIDS" ]; then
    echo -e "${GREEN}✓ All workers stopped successfully${NC}"
elif [ "$FORCE" = "1" ]; then
    echo -e "${RED}Workers still running after cold shutdown. Killing: $REMAINING_PIDS${NC}"
    for PID in $REMAINING_PIDS; do kill -9 $PID 2>/dev/null; done
else
    echo -e "${YELLOW}Still running (finishing their current job): $REMAINING_PIDS${NC}"
    echo -e "${YELLOW}They exit on their own when the job is done. To kill in-flight jobs: ./stop_workers.sh --force${NC}"
fi

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Worker shutdown complete${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
