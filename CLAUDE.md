# Project Structure - RL Studio

## Important: Project Organization

The active project is at `/Users/preetham/Projects/Project-RL/rl-studio/`.

### Project Structure

```
rl-studio/
├── frontend/    ← React/TypeScript/Vite app
└── backend/     ← Python/FastAPI/WebSocket server (fully refactored)
```

### frontend/
- **Location**: `/Users/preetham/Projects/Project-RL/rl-studio/frontend/`
- **Technology**: React, TypeScript, Vite
- **Key Pages**:
  - `src/pages/Dashboard.tsx` - Main training dashboard
  - `src/pages/ExplainableRL.tsx` - AI decision analysis page
  - `src/pages/EnvironmentSelection.tsx`
  - `src/pages/AlgorithmSelection.tsx`
- **Routing**: `src/App.tsx`

### backend/
- **Location**: `/Users/preetham/Projects/Project-RL/rl-studio/backend/`
- **Technology**: Python, FastAPI, WebSocket, Redis, RQ
- **Main Entry**: `main.py` (~35 lines, entry point only)

#### Backend Package Structure (refactored March 2026)
The backend was reorganized from ~54 flat root-level files into domain packages:

```
backend/
├── main.py                  # Entry point: create_app() + uvicorn
├── app/                     # FastAPI application layer
│   ├── application.py       # App factory, CORS, routers, lifecycle events
│   ├── state.py             # Shared singleton instances (rl_manager, manager, etc.)
│   ├── api/                 # REST routers: health, sessions, environments, algorithms, models, xrl, jobs
│   └── websocket/           # WebSocket transport + 8 handler files (training, demo, model_io, etc.)
├── core/                    # App-wide config (config.py)
├── training/                # Single-agent RL: rl_manager, algorithm_manager, environment_manager, etc.
├── multiagent/              # Multi-agent RL: algorithm_manager, rl_manager_ext, pettingzoo_adapter, etc.
├── rewards/                 # Custom reward policies: policy_manager, templates, env_wrapper
├── explainability/          # Explainable RL: handler.py
├── jobs/                    # Job queue: models, queue_manager, integration, worker
├── rendering/               # Frame capture: frame_cache, mujoco_renderer
├── schemas/                 # Pydantic models: xrl.py
├── utils/                   # Shared utilities (serialization, monitoring, redis_utils, etc.)
├── scripts/                 # Dev utilities: example_client.py, generate_preview.py
└── tests/                   # All tests including tests/refactor/ verification suite
```

All 8 refactor verification test suites pass (89 file checks, 42 import checks, 39 WS handler checks, etc.).

## Git Instructions

**DO NOT** initialize git in the parent folder `/Users/preetham/Projects/Project-RL`.

The project at `rl-studio/` has its own git repository.

The old repos (`AutoRL/` and `rl-playhouse/`) are kept as local archives — do not modify them.

## Dev Shortcuts

```bash
cd rl-studio
make dev-backend      # start backend
make dev-frontend     # start frontend
make up               # docker compose (backend + redis)
```

## Navigation Flow

1. User trains model on `/dashboard` page
2. User clicks "Analyze Model" button
3. Navigate to `/explainable-rl` page with session_id
4. ExplainableRL page fetches real data from backend
5. Display step-by-step action explanations for the trained agent
