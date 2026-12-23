# RL Studio: Reward Forge

[![CI](https://github.com/EnergeticQuanta17/reward-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/EnergeticQuanta17/reward-forge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Describe what a robot should do. A language model writes the rewards, the studio trains them, and an honest re-test says whether they were any good.**

[See the live site](https://energeticquanta17.github.io/reward-forge/) · [All 16 recorded runs](https://energeticquanta17.github.io/reward-forge/results)

![Two simulated Go1 robot dogs asked to stand up like a meerkat. On the left, trained with the environment's hand-tuned reward, it sits. On the right, trained with a Reward Forge reward, it stands on its hind feet.](docs/images/meerkat.webp)

*Goal: "Stand up tall on the hind legs like a meerkat." Left: the environment's own expert reward, which was not tuned for this goal. Right: the reward Forge wrote. Run `forge_959add87c7fb`.*

## The idea

A reinforcement learning agent does what its reward pays for, not what you meant. Writing a good reward takes days of trial and error, and agents are quick to find loopholes.

Reward Forge automates that loop:

1. **You state a goal** in plain language and approve how success will be measured.
2. **A language model writes several rewards** in a small, restricted formula language. No generated Python is ever run.
3. **Each reward trains its own agent** in simulation, on CPU or on the GPU with MuJoCo MJX.
4. **Automatic checks look for reward hacking**, such as falling early, stalling or jittering. A vision model can also watch the video.
5. **The model reads the results** and writes the next generation of rewards.
6. **The winner is retrained from scratch** on new seeds and compared with controls.

![A finished run in the studio: candidate rewards with their scores, videos and reward-hacking flags, next to the model's notes on each generation](docs/images/studio-run.png)

## What it found

The rewards work, but the important control is simple: skip the language model and train directly on the success score. So far Forge has tied that control or trailed it slightly. It has not clearly beaten it.

| Goal | Forge | Built-in reward | Trained directly on the score |
|---|---:|---:|---:|
| Go1 handstand (`forge_37f20a833e80`) | 0.987 | 0.987 | 0.990 |
| Go1 stand like a meerkat (`forge_959add87c7fb`) | 0.968 | 0.000 | 0.983 |
| Two-arm peg insertion (`forge_bb1934fe4158`), 10 seeds | 0.26 | 0.18 | not run |

- Higher is better. The handstand and meerkat scores are the fraction of the episode spent holding the pose.
- The built-in meerkat reward scores 0 because the robot it trains sits instead of standing. It was never tuned for this measure.
- One of the five meerkat seeds timed out in every arm.
- The peg result first looked like a win: 0.28 against 0.08 on 5 seeds. Five more seeds per arm brought it to 0.26 against 0.18 (p = 0.59), which is no clear difference.
- Every result is exploratory: one seed per candidate during the search and a handful for the final comparison.

The [results page](https://energeticquanta17.github.io/reward-forge/results) lists every recorded run, losses included. It is generated from the run database by [`export_results.py`](backend/scripts/export_results.py), and each number carries its run id.

## Run it

You need Python 3.11, Node 20, [uv](https://docs.astral.sh/uv/) and Redis on port 6379.

```bash
git clone https://github.com/EnergeticQuanta17/reward-forge.git
cd reward-forge
make install
export ANTHROPIC_API_KEY=...        # or: export FORGE_LLM_PROVIDER=fake
make dev
```

`make dev` starts the API, two training workers and the web app at http://localhost:8080. The `fake` provider returns canned rewards, so you can try the whole flow without an API key.

**Docker.** `make up` starts only the API and Redis, on ports 8000 and 6379. The web app and the training workers are not in Docker; start them with `make dev-frontend` and `make dev-workers`.

**GPU robots.** The Go1, G1 and ALOHA tasks need a CUDA GPU and a second environment, described in [`requirements-jax.txt`](backend/requirements-jax.txt).

**Static site.** `cd frontend && npm run build:showcase` builds the public site into `frontend/dist`. It needs no backend.

## Tests

```bash
cd backend && uv pip install --python venv/bin/python -r requirements-dev.txt && venv/bin/python -m pytest tests
cd frontend && npx tsc --noEmit -p tsconfig.app.json && npx playwright test
```

## Find your way around

| Path | What is there |
|---|---|
| [`backend/forge/`](backend/forge) | The loop: reward writing, validation, hacking checks, statistics, reports |
| [`backend/gpu_worker/`](backend/gpu_worker) | GPU training with MuJoCo MJX, plus custom robot tasks |
| [`backend/experiments/`](backend/experiments) | Fair-comparison experiments and their summaries |
| [`frontend/`](frontend) | The studio and the public site (React, TypeScript) |
| [`integrations/mcp/`](integrations/mcp) | Lets a coding agent act as the reward writer |
| [`docs/`](docs) | [Architecture](docs/ARCHITECTURE.md), hosting and a humanoid case study |

The app also includes a policy library, an experiment lineage view and tools for inspecting why a trained agent acted as it did.

## Limits

- Everything is simulated. Nothing here has run on a physical robot.
- The model sees the success measure when it writes rewards.
- Sample sizes are small, so treat close scores as ties.

## License

[MIT](LICENSE)
