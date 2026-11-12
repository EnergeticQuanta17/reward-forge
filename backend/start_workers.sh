#!/bin/bash

# ==============================================================================
# RQ Worker Startup Script
# ==============================================================================
# This script starts multiple RQ workers for the job queue system.
# Each worker can process jobs from high, normal, and low priority queues.
#
# Usage:
#   ./start_workers.sh [num_workers]
#
# Examples:
#   ./start_workers.sh       # Start 3 workers (default)
#   ./start_workers.sh 5     # Start 5 workers
# ==============================================================================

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

# Clean up any stale worker registrations from previous runs
echo -e "${YELLOW}Cleaning up stale RQ workers...${NC}"
STALE_WORKERS=$(redis-cli --scan --pattern 'rq:worker:*')
if [ -n "$STALE_WORKERS" ]; then
    echo "Found stale workers: $STALE_WORKERS"
    redis-cli --scan --pattern 'rq:worker:*' | xargs redis-cli DEL
    echo -e "${GREEN}✓ Cleaned up stale workers${NC}"
else
    echo -e "${GREEN}✓ No stale workers found${NC}"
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
