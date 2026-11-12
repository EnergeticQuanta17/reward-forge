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
- **Key Navigation**:
  - `src/pages/forge/ForgeHome.tsx` - Reward Forge composer & contract builder
  - `src/pages/forge/ForgeRun.tsx` - Active forge runs, candidate grid, reflections, report
  - `src/pages/ExperimentsPage.tsx` - Unified experiments hub (lineage, runs, compare)
  - `src/pages/PolicyLibrary.tsx` - Production policy library
  - `src/pages/Lab.tsx` - Deep-dive manual tools hub
  - `src/pages/showcase/ShowcasePlayer.tsx` - Zero-backend replay mode
- **Routing**: `src/App.tsx`

### backend/
- **Location**: `/Users/preetham/Projects/Project-RL/rl-studio/backend/`
- **Technology**: Python, FastAPI, WebSocket, Redis, RQ
- **Main Entry**: `main.py` (~35 lines, entry point only)

#### Backend Package Structure
The backend is organized into domain packages:

```
backend/
├── main.py                  # Entry point: create_app() + uvicorn
├── app/                     # FastAPI application layer
│   ├── application.py       # App factory, CORS, routers, lifecycle events
│   ├── state.py             # Shared singleton instances (rl_manager, manager, etc.)
│   ├── api/                 # REST routers: health, sessions, environments, algorithms, models, xrl, jobs, forge
│   └── websocket/           # WebSocket transport + handlers
├── core/                    # App-wide config (config.py)
├── forge/                   # Reward Forge: models, designer, validator, diagnostics, judge, orchestrator, report
├── database/                # SQLite storage: forge_store, policy_store, lineage_store
├── training/                # Single-agent RL: rl_manager, algorithm_manager, environment_manager, etc.
├── multiagent/              # Multi-agent RL: algorithm_manager, rl_manager_ext, pettingzoo_adapter, etc.
├── rewards/                 # Custom reward policies: policy_manager, templates, env_wrapper, expression
├── explainability/          # Explainable RL: handler.py
├── jobs/                    # Job queue: models, queue_manager, integration, worker
├── rendering/               # Frame capture: frame_cache, mujoco_renderer
├── schemas/                 # Pydantic models: xrl.py
├── utils/                   # Shared utilities (serialization, monitoring, redis_utils, etc.)
├── scripts/                 # Dev utilities: example_client.py, generate_preview.py
└── tests/                   # All tests including tests/forge/ and integration suites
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

## Results Integrity Rule

Any number shown in the README, docs, landing page or showcase must be traceable to a `forge_id` in `forge.db` (or an exported bundle with that id) produced by a real run. Test fixtures live only under `e2e/fixtures/` or `backend/tests/` and are labeled as fixtures. Never serve fabricated or unverified numbers to users.
