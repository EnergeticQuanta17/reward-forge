.PHONY: install dev dev-backend dev-frontend start-workers stop-workers lint-frontend build-frontend up down logs build help

install:
	cd backend && uv venv venv --python python3 && uv pip install --python venv/bin/python -r requirements.txt
	cd frontend && npm install

dev:
	make -j2 dev-backend dev-frontend

dev-backend:
	cd backend && source venv/bin/activate && python main.py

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
	@grep -E '^[a-zA-Z_-]+:' Makefile | awk -F: '{print $$1}' | sort
