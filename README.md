# RL Studio — Reward Forge

> **Describe a behavior in natural language. Get a verified reinforcement learning policy.**

[![CI](https://github.com/EnergeticQuanta17/reward-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/EnergeticQuanta17/reward-forge/actions/workflows/ci.yml)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.2-blue.svg)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.11-green.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why Reward Forge?

1. **Reward design is the bottleneck of RL**: Manual reward shaping requires days of trial-and-error balancing arbitrary scalars, only for agents to discover unintended loopholes.
2. **Reward hacking is endemic and subtle**: Agents routinely exploit reward functions—free-falling to truncate early, oscillating joints to exploit velocities, or stalling indefinitely to collect survival bonuses.
3. **LLMs need rigorous sandboxing and statistical verification**: Generative models should never execute arbitrary code or make ungrounded claims. Reward Forge synthesizes rewards in a restricted AST domain-specific language, trains policies in parallel, flags suspected hacks automatically, and reports 95% bootstrap confidence intervals across training seeds. Results so far are exploratory (see Status of results).

---

## How It Works

```
                         ┌──────────────────────────── frontend ─────────────────────────────┐
                         │ /forge  GoalComposer → ContractReview                               │
                         │ /forge/:id  CandidateGrid · ReflectionFeed · EvolutionTree · Report │
                         └───────▲───────────────────────────────▲─────────────────────────────┘
                                 │ REST /api/forge/*             │ WS  forge_* events
┌────────────────────────────────┴───────────────────────────────┴──────────────── backend ──┐
│ app/api/forge.py ──► forge/orchestrator.py (asyncio task per active forge, resumable)       │
│                         │        │                │                    │                     │
│                         ▼        ▼                ▼                    ▼                     │
│              forge/designer.py  forge/validator.py  jobs/queue_manager  forge/diagnostics.py  │
│              (LLM: contract,    (parse + dry-run    (RQ workers train   (fitness, hacking     │
│               candidates,        every formula)      with reward_policy) signals, VLM judge)  │
│               reflection)                                   │                                │
│                    │                                        ▼                                │
│              forge/llm.py ──► Claude API          policy_loop/evaluator (generic path)       │
│              (provider: anthropic | fake)                                                    │
│ database/forge_store.py (SQLite)   rewards/* (policies, wrapper)   lineage_store, policy_store│
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### The Autonomous Evolution Loop
1. **Contract Drafting**: You provide a natural-language goal (e.g. *"Jump as high as possible while landing stably on feet"*). The LLM designer formalizes this into an immutable objective **fitness function** and initial reward formulas.
2. **Sandboxed AST Validation & Dry-Runs**: Formulas are parsed through a restrictive AST validator and evaluated for 100 steps in an isolated subprocess. Non-finite values or syntax errors are repaired before consuming GPU/CPU training time.
3. **Parallel Queue Training**: Candidates train concurrently using Redis/RQ workers across configurable budgets.
4. **Reward-Hacking Diagnostics**: Post-training traces are analyzed for 6 automated failure flags (divergence, dominance, early termination suicide, stalling, action jitter, and VLM visual disagreement). Serious flags sort a candidate below unflagged ones, but when every candidate is flagged the flag does not change the ranking (this happened in several recorded runs, and the report says so).
5. **Evolutionary Reflection**: An LLM reflection agent inspects evaluation telemetry and hacking flags, mutating promising traits and dampening exploited terms.
6. **Multi-Seed Statistical Validation**: The winning candidate and the environment default baseline train from scratch across independent training seeds (3 in early runs, 5 planned in later ones). Results report 95% confidence intervals. With so few seeds the intervals are small-sample and no run is claim-ready.

---

## Core Features

- **Reward Forge**: Natural language goal composer, contract approval with ambiguity analysis, interactive candidate grids, and live WebSocket progress.
- **Automated Reward-Hacking Detector**: 6 built-in algorithmic checks detecting proxy gaming, action jitter, and early truncation loopholes.
- **Rigorous Evaluation Engine**: Adheres to [Agarwal et al. (NeurIPS 2021)](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) statistical recommendations. 10,000 percentile bootstrap draws calculate 95% confidence intervals on paired seeds.
- **Evolutionary Pedigree Graph**: Interactive `@xyflow/react` node tree visualizing candidate ancestry, fitness scores, hacking disqualifications, and winning lineages.
- **Explainable RL (XRL)**: Integrated action-level saliency and decision explanation engine across state variables.
- **Showcase Player**: Interactive timeline replay engine (`/showcase/:slug`) for viewing recorded forges offline without a live backend.
- **Policy Library**: One-click promotion of verified candidates to a production policy registry with complete provenance.

---

## Status of results

These results are exploratory. Read them as "the pipeline ran and produced something", not as evidence that it beats a tuned reward.

- Every number on the site and here traces to a `forge_id` in `backend/database/forge.db`; the table is generated by `backend/scripts/export_results.py` and shown at `/results`, losses included. Test-fixture runs (fake engine) are excluded.
- Runs used one search seed per candidate and 3 to 5 training seeds for the final comparison. None is claim-ready.
- **Handstand (Go1, `forge_37f20a833e80`)**: Forge 0.987, the environment's hand-tuned expert reward 0.987, training directly on the scoring rule 0.990. A tie, with every arm near the ceiling.
- **Stand like a meerkat (Go1, `forge_959add87c7fb`)**: Forge 0.968, expert reward 0.000 (it sits instead of standing, and it was not tuned for this scoring rule), training directly on the scoring rule 0.983. One of the 5 planned seeds timed out in every arm.
- **Two-arm peg insertion (`forge_bb1934fe4158`)**: Forge first looked better than the built-in reward (0.28 vs 0.08 on 5 seeds). With 5 more seeds per arm it is 0.26 vs 0.18 (p=0.59), so there is no clear difference (`backend/experiments/aloha_peg/revalidate/summary.txt`).
- In the runs that include that control, Forge has tied or slightly trailed training directly on the scoring rule. It has not clearly beaten it yet.
- Where a run has no expert reward, the built-in reward often optimises a different objective (for the Go1 trot-backwards run, joystick tracking), so a higher score there is not evidence of superiority.
- In the Go1 trot-backwards run every candidate carried a serious flag (including the winner), so the flag did not influence selection. A fairer re-test of that run is on hold.
- Earlier showcase pages for HalfCheetah backflips, HalfCheetah front-leg lift and Hopper hop-backwards have been removed because their forge_ids cannot be found in `forge.db`.

## Empirical Results & Case Studies

See the table at `/results` (source: `forge.db`, generated by `backend/scripts/export_results.py`). Humanoid-standing case study: `docs/case-studies/humanoid-standing.md`.

Prior empirical research study on humanoid balance:
- [Humanoid Standing Case Study](docs/case-studies/humanoid-standing.md) (Multi-seed baseline vs curriculum evaluation)

---

## Quickstart

### Prerequisites
- Node.js 20+ & npm
- Python 3.11+
- Redis (optional for single-process testing; required for parallel worker jobs)

### 1. Automated Setup via Makefile
```bash
# Clone the repository
git clone https://github.com/EnergeticQuanta17/reward-forge.git
cd reward-forge

# Start all services with Docker Compose (backend, frontend, Redis, RQ worker)
make up

# OR run locally:
make install
make dev
```

### 2. Configure LLM Provider
Set your Anthropic API key in `backend/.env` or export it:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

**Offline / Zero-Cost Mode**:
To run Forge without API costs or an Anthropic account, use the deterministic fake provider:
```bash
export FORGE_LLM_PROVIDER=fake
```

### 3. Static Showcase Build (Zero-Backend Demo)
To deploy the interactive showcase player as a static web application:
```bash
cd frontend
npm run build:showcase
# Output will be generated in frontend/dist ready for Vercel, Netlify, or GitHub Pages
```

---

## Safety & Sandboxed DSL Architecture

Reward Forge strictly avoids executing arbitrary Python code generated by LLMs:
- **Abstract Syntax Tree (AST) Whitelist**: Reward terms must parse into restricted Python AST expressions allowing only basic arithmetic (`+`, `-`, `*`, `/`, `**`), logic (`and`, `or`, `not`, `<`, `<=`, `>`, `>=`), and safe math functions (`sin`, `cos`, `exp`, `log`, `abs`, `sqrt`, `max`, `min`).
- **Bounded Variable Names**: Formulas can only query `obs[i]`, `prev_obs[i]`, `action[i]`, discovered scalar keys in `info["key"]`, and time index `t`.
- **Subprocess Isolation**: MuJoCo and Gymnasium dry-runs execute in detached `ProcessPoolExecutor` worker processes with strict timeout limits, preventing segfaults from destabilizing the web server.

For full architectural specifications, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Limitations

1. **Search-Seed Stochasticity**: During evolutionary search, candidates are evaluated on a single seed to conserve compute. Only the final winner undergoes multi-seed validation.
2. **Fitness Function Visibility**: The LLM prompt receives the approved objective fitness definition. While necessary for reward shaping, future work includes blind validation on unshared auxiliary benchmarks.
3. **Simulation-to-Reality Gap**: Policies are validated in Gymnasium and MuJoCo simulation environments; transfer to physical hardware requires additional domain randomization.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
