#!/bin/bash

# ==============================================================================
# RQ Worker Stop Script
# ==============================================================================
# This script stops all running RQ workers gracefully.
#
# Usage:
#   ./stop_workers.sh
# ==============================================================================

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

# Wait a moment for graceful shutdown
echo ""
echo -e "${YELLOW}Waiting for workers to shut down gracefully...${NC}"
sleep 2

# Check if any workers are still running
REMAINING_PIDS=$(ps aux | grep '[r]q worker' | awk '{print $2}')

if [ -z "$REMAINING_PIDS" ]; then
    echo -e "${GREEN}✓ All workers stopped successfully${NC}"
else
    echo -e "${RED}Some workers are still running. Forcing shutdown...${NC}"
    for PID in $REMAINING_PIDS; do
        echo -e "${YELLOW}Force stopping worker (PID: $PID)...${NC}"
        kill -9 $PID 2>/dev/null
    done
    echo -e "${GREEN}✓ All workers forcefully stopped${NC}"
fi

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Worker shutdown complete${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
