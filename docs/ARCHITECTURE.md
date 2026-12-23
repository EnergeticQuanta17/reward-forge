# Architecture

```
frontend (React)  --REST /api, WebSocket /ws-->  backend (FastAPI)
                                                    |
                        forge/orchestrator.py  one resumable task per active run
                          |        |         |           |
                     designer   validator  job queue  diagnostics + judge
                     (LLM)      (parse,    (Redis, RQ  (scores, hacking
                                dry run)    workers)    flags, video check)
                                              |
                              CPU: Stable-Baselines3   GPU: gpu_worker (MuJoCo MJX)
```

## Backend packages

| Package | Role |
|---|---|
| `app/` | FastAPI app, REST routers, WebSocket handlers, access control |
| `forge/` | Reward Forge: LLM prompts, formula validation, orchestration, statistics, reports |
| `rewards/` | The restricted reward formula language and the environment wrapper that applies it |
| `training/`, `multiagent/` | Single-agent and multi-agent training |
| `gpu_worker/` | GPU training and evaluation; runs as a separate process in its own environment |
| `jobs/` | Redis/RQ queue and workers |
| `database/` | SQLite stores for runs, policies, lineage and sessions |
| `explainability/` | Tools for inspecting a trained agent's decisions |

## How generated rewards are kept safe

Model output is never executed as Python. Each reward term is parsed and checked against a whitelist: arithmetic,
comparisons, simple logic and a few math functions over named inputs such as observations and actions. Terms then run
briefly in a separate process, and any that fail or give non-finite values go back for repair before training starts.

## How a winner is judged

The search uses one training seed per candidate. The winner is then retrained from scratch on several new seeds and
compared with controls: the environment's own reward and, on newer runs, training directly on the success score. The
report gives 95% confidence intervals and corrects for multiple comparisons.

## Data

Runs live in `backend/database/forge.db`, which is not in the repository. `backend/scripts/export_results.py` turns it
into `frontend/src/lib/results-data.json`, the only source for the public results table. Recorded runs for the site are
exported bundles in `frontend/public/showcase/`.
