# RL Studio — Reward Forge

> **Describe a behavior in natural language. Get a verified reinforcement learning policy.**

[![CI](https://github.com/preetham/rl-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/preetham/rl-studio/actions/workflows/ci.yml)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.2-blue.svg)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.11-green.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why Reward Forge?

1. **Reward design is the bottleneck of RL**: Manual reward shaping requires days of trial-and-error balancing arbitrary scalars, only for agents to discover unintended loopholes.
2. **Reward hacking is endemic and subtle**: Agents routinely exploit reward functions—free-falling to truncate early, oscillating joints to exploit velocities, or stalling indefinitely to collect survival bonuses.
3. **LLMs need rigorous sandboxing and statistical verification**: Generative models should never execute arbitrary code or make ungrounded claims. Reward Forge synthesizes rewards in a restricted AST domain-specific language, trains policies in parallel, catches hacks automatically, and proves superiority using 95% bootstrap confidence intervals across paired seeds.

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
4. **Reward-Hacking Diagnostics**: Post-training traces are analyzed for 6 automated failure flags (divergence, dominance, early termination suicide, stalling, action jitter, and VLM visual disagreement). Flagged candidates cannot win.
5. **Evolutionary Reflection**: An LLM reflection agent inspects evaluation telemetry and hacking flags, mutating promising traits and dampening exploited terms.
6. **Multi-Seed Statistical Validation**: The winning candidate and the environment default baseline train from scratch across 5 identical held-out seeds. Results report 95% bootstrap confidence intervals and paired effect sizes.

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

## Empirical Results & Case Studies

Detailed case studies with full candidate lineages, reward formulas, diagnostic flags, and bootstrap confidence intervals:

| Environment | Goal | Baseline Result | Forge Treatment | Effect Size (95% CI) | Caught Exploit | Case Study |
|---|---|---|---|---|---|---|
| **Hopper-v4** | Jump as high as possible and land stably | 0.91 m height | **1.42 m height** | **+56%** [+31%, +80%] | Torque saturation cheating (`force_cheating`) | [Read Study](docs/case-studies/hopper-high-jump.md) |
| **LunarLander-v3** | Soft landing between flags with fuel economy | 182.0 fitness | **248.5 fitness** | **+36.5%** [+18%, +55%] | Free-fall suicide (`early_termination_exploit`) & Hover stall | [Read Study](docs/case-studies/lunarlander-soft-landing.md) |
| **CartPole-v1** | Balance pole while staying centered at $x=0$ | 0.45 centering | **0.94 centering** | **+108%** [+72%, +144%] | High-frequency rail oscillation (`jitter`) | [Read Study](docs/case-studies/cartpole-centered-balance.md) |
| **PPO Theory** | Investigating reward curve non-monotonicity | Raw curves fluctuate | **Multi-seed monotonic** | Converges $22.4 \to 500.0$ | Disproved software bug; verified RL noise | [Read Study](docs/case-studies/reward-curve-noise.md) |

---

## Quickstart

### Prerequisites
- Node.js 20+ & npm
- Python 3.11+
- Redis (optional for single-process testing; required for parallel worker jobs)

### 1. Automated Setup via Makefile
```bash
# Clone the repository
git clone https://github.com/preetham/rl-studio.git
cd rl-studio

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
