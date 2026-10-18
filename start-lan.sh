#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")" && pwd)"
lan_ip="$(ipconfig getifaddr en0 2>/dev/null || true)"
if [ -z "$lan_ip" ]; then lan_ip="$(ipconfig getifaddr en1 2>/dev/null || true)"; fi
if [ -z "$lan_ip" ]; then lan_ip="localhost"; fi

frontend_port="${VITE_PORT:-8080}"
backend_port="${BACKEND_PORT:-8000}"
backend_pid=""

cleanup() {
  if [ -n "$backend_pid" ]; then
    pkill -P "$backend_pid" 2>/dev/null || true
    kill -9 "$backend_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if ! command -v redis-server >/dev/null 2>&1; then
  echo "Redis is required but redis-server was not found. Install it once with:"
  echo "  brew install redis"
  exit 1
fi

if ! redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
  echo "Starting the native Redis service..."
  brew services start redis >/dev/null
fi

if ! redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
  echo "Redis did not become available on 127.0.0.1:6379."
  echo "Try: brew services info redis"
  exit 1
fi

backend_python="$repo_root/backend/venv/bin/python"
if [ ! -x "$backend_python" ]; then
  echo "Creating the backend Python environment..."
  python3 -m venv "$repo_root/backend/venv"
  "$backend_python" -m pip install -r "$repo_root/backend/requirements.txt"
fi

if ! "$backend_python" -c "import fastapi, redis, rq" >/dev/null 2>&1; then
  echo "Installing missing backend dependencies..."
  "$backend_python" -m pip install -r "$repo_root/backend/requirements.txt"
fi

for port in "$backend_port" "$frontend_port"; do
  existing_pids="$(lsof -ti :"$port" 2>/dev/null || true)"
  if [ -n "$existing_pids" ]; then
    echo "Freeing port $port (terminating PID(s): $existing_pids)..."
    kill -9 $existing_pids 2>/dev/null || true
    sleep 0.5
  fi
done

echo "Starting the RL backend..."
(cd "$repo_root/backend" && WEBSOCKET_HOST=0.0.0.0 WEBSOCKET_PORT="$backend_port" \
  ALLOWED_ORIGINS_EXTRA="http://${lan_ip}:${frontend_port},http://${lan_ip}:8081" "$backend_python" main.py) &
backend_pid=$!

echo "RL Studio: http://localhost:${frontend_port}"
echo "LAN URL:  http://${lan_ip}:${frontend_port}"
echo "Press Ctrl-C to stop the frontend and backend. Redis remains managed by Homebrew."

cd "$repo_root/frontend"
RL_STUDIO_BACKEND_URL="${RL_STUDIO_BACKEND_URL:-http://127.0.0.1:${backend_port}}" \
  VITE_PORT="$frontend_port" VITE_ALLOWED_HOSTS="$lan_ip" npm run dev -- --host 0.0.0.0
