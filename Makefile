.PHONY: install dev dev-backend dev-workers dev-frontend start-workers stop-workers lint-frontend build-frontend up down logs build help

# ------------------------------------------------------------------------------
# Dev workflow (nothing needs a manual restart while you edit):
#   make dev            backend + RQ workers + frontend in one terminal (Ctrl-C stops all)
#   make dev-backend    uvicorn with auto-reload on backend *.py changes. tests/, venv/ and
#                       everything training writes (runs/, models/, videos/, *.db, *.jsonl,
#                       logs) are excluded. Reload takes ~5-15s (torch/SB3 import); running
#                       forges resume on their own after it (training keeps going in the workers).
#   make dev-workers    DEV_WORKERS (default 2) foreground RQ workers, restarted by watchfiles
#                       on backend *.py changes. A restart is a warm shutdown: workers stop
#                       taking jobs, a busy worker finishes its in-flight job (never killed or
#                       re-queued), then all restart. Each job already runs in a freshly forked
#                       process that imports the current code, so new jobs see edits regardless.
#   make dev-frontend   vite dev server with HMR (polling watcher)
#
# Daemon workers (no auto-restart): make start-workers / make stop-workers
# ------------------------------------------------------------------------------

DEV_WORKERS ?= 2
WORKER_WATCH_IGNORE = tests,venv,.venv,runs,models,videos,metrics,evaluations,reward_policies,logs,demo,scripts,__pycache__

install:
	cd backend && uv venv venv --python python3 && uv pip install --python venv/bin/python -r requirements.txt
	cd frontend && npm install

dev:
	make -j3 dev-backend dev-workers dev-frontend

dev-backend:
	cd backend && source venv/bin/activate && python main.py

# watchfiles sends SIGINT to start_workers.sh, which forwards one warm-shutdown signal to the
# workers; the long --sigint-timeout lets an in-flight training job finish (RQ job timeout is 4h).
dev-workers:
	cd backend && venv/bin/watchfiles --filter python --ignore-paths '$(WORKER_WATCH_IGNORE)' \
		--sigint-timeout 14400 --sigkill-timeout 10 \
		'./start_workers.sh --foreground $(DEV_WORKERS)' .

dev-frontend:
	cd frontend && npm run dev

start-workers:
	cd backend && ./start_workers.sh

stop-workers:
	cd backend && ./stop_workers.sh

lint-frontend:
	cd frontend && npm run lint

build-frontend:
	cd frontend && npm run build

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f backend

build:
	docker compose build

help:
	@sed -n '/^# Dev workflow/,/^# Daemon workers/p' Makefile | sed 's/^# \{0,1\}//'
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:' Makefile | awk -F: '{print "  " $$1}' | sort
