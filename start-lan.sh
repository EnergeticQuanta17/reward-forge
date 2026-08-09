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
  if [ -n "$backend_pid" ] && kill -0 "$backend_pid" 2>/dev/null; then kill "$backend_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  echo "Starting Redis and RL backend with Docker..."
  ALLOWED_ORIGINS_EXTRA="http://${lan_ip}:${frontend_port}" BACKEND_PORT="$backend_port" \
    docker compose -f "$repo_root/docker-compose.yml" up --build -d redis backend
else
  echo "Docker Compose not found; starting the backend with backend/start.sh..."
  (cd "$repo_root/backend" && WEBSOCKET_HOST=0.0.0.0 WEBSOCKET_PORT="$backend_port" \
    ALLOWED_ORIGINS_EXTRA="http://${lan_ip}:${frontend_port}" ./start.sh) &
  backend_pid=$!
fi

echo "RL Studio: http://localhost:${frontend_port}"
echo "LAN URL:  http://${lan_ip}:${frontend_port}"
echo "Press Ctrl-C to stop the frontend."

cd "$repo_root/frontend"
VITE_PORT="$frontend_port" VITE_ALLOWED_HOSTS="$lan_ip" npm run dev -- --host 0.0.0.0
