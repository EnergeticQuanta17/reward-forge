#!/usr/bin/env bash
set -u

export PATH="/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SERVICES_DIR="$REPO_ROOT/output/services"
LOG_FILE="$SERVICES_DIR/watchdog.log"

mkdir -p "$SERVICES_DIR" "$REPO_ROOT/backend/logs"

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $1"
  echo "$msg"
  echo "$msg" >> "$LOG_FILE"
}

log "=== Service Watchdog Check Initiated ==="

ALL_HEALTHY=true

# ---------------------------------------------------------
# 1. Check & Repair Redis (Port 6379)
# ---------------------------------------------------------
if redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
  log "[OK] Redis is responding (port 6379)."
else
  log "[WARN] Redis is down. Attempting repair..."
  ALL_HEALTHY=false
  if command -v brew >/dev/null 2>&1; then
    brew services start redis >/dev/null 2>&1 || true
  fi
  if ! redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
    redis-server --daemonize yes >/dev/null 2>&1 || true
  fi

  # Wait up to 5 seconds
  for i in {1..5}; do
    if redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
      log "[REPAIRED] Redis successfully started."
      break
    fi
    sleep 1
  done

  if ! redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
    log "[ERROR] Failed to bring Redis up."
  fi
fi

# ---------------------------------------------------------
# 2. Check & Repair Backend (Port 8000)
# ---------------------------------------------------------
backend_ok=false
if curl -s -f -m 5 http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
  backend_ok=true
  log "[OK] Backend is healthy at http://127.0.0.1:8000/api/health."
else
  log "[WARN] Backend health check failed. Attempting repair..."
  ALL_HEALTHY=false

  # Kill any hung process listening on port 8000
  pids="$(lsof -sTCP:LISTEN -ti :8000 2>/dev/null || true)"
  if [ -n "$pids" ]; then
    log "[INFO] Freeing port 8000 (terminating PID: $pids)..."
    kill -9 $pids 2>/dev/null || true
    sleep 1
  fi

  # Start backend
  PYTHON_BIN="$REPO_ROOT/backend/venv/bin/python"
  if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
  fi

  log "[INFO] Launching backend server..."
  (cd "$REPO_ROOT/backend" && nohup "$PYTHON_BIN" main.py >> "$SERVICES_DIR/backend.log" 2>&1 & echo $! > "$SERVICES_DIR/backend.pid")

  # Wait up to 15 seconds for startup
  for i in {1..15}; do
    if curl -s -f -m 2 http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
      backend_ok=true
      log "[REPAIRED] Backend is up and healthy."
      break
    fi
    sleep 1
  done

  if [ "$backend_ok" != "true" ]; then
    log "[ERROR] Failed to start backend within 15s. Check $SERVICES_DIR/backend.log."
  fi
fi

# ---------------------------------------------------------
# 3. Check & Repair RQ Workers
# ---------------------------------------------------------
worker_count=$(pgrep -f "rq worker" 2>/dev/null | wc -l | tr -d ' ')
if [ "$worker_count" -ge 2 ]; then
  log "[OK] RQ Workers are running ($worker_count active workers)."
else
  log "[WARN] Only $worker_count RQ workers active (expected >= 2). Attempting repair..."
  ALL_HEALTHY=false
  if redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
    (cd "$REPO_ROOT/backend" && ./start_workers.sh 3 >/dev/null 2>&1)
    sleep 2
    new_count=$(pgrep -f "rq worker" 2>/dev/null | wc -l | tr -d ' ')
    log "[REPAIRED] RQ Workers started (now $new_count active workers)."
  else
    log "[ERROR] Cannot start RQ workers because Redis is not reachable."
  fi
fi

# ---------------------------------------------------------
# 4. Check & Repair Frontend (Port 8080)
# ---------------------------------------------------------
frontend_ok=false
if curl -s -f -m 5 http://127.0.0.1:8080/ >/dev/null 2>&1; then
  frontend_ok=true
  log "[OK] Frontend is responding at http://127.0.0.1:8080/."
else
  log "[WARN] Frontend check failed. Attempting repair..."
  ALL_HEALTHY=false

  # Kill any hung process listening on port 8080
  pids="$(lsof -sTCP:LISTEN -ti :8080 2>/dev/null || true)"
  if [ -n "$pids" ]; then
    log "[INFO] Freeing port 8080 (terminating PID: $pids)..."
    kill -9 $pids 2>/dev/null || true
    sleep 1
  fi

  log "[INFO] Launching Vite frontend server..."
  (cd "$REPO_ROOT/frontend" && nohup npm run dev >> "$SERVICES_DIR/frontend.log" 2>&1 & echo $! > "$SERVICES_DIR/frontend.pid")

  # Wait up to 15 seconds for startup
  for i in {1..15}; do
    if curl -s -f -m 2 http://127.0.0.1:8080/ >/dev/null 2>&1; then
      frontend_ok=true
      log "[REPAIRED] Frontend is up and responding."
      break
    fi
    sleep 1
  done

  if [ "$frontend_ok" != "true" ]; then
    log "[ERROR] Failed to start frontend within 15s. Check $SERVICES_DIR/frontend.log."
  fi
fi

# ---------------------------------------------------------
# Summary
# ---------------------------------------------------------
if [ "$ALL_HEALTHY" = "true" ]; then
  log "=== All required services verified healthy! ==="
else
  log "=== Watchdog check & repair completed ==="
fi

exit 0
