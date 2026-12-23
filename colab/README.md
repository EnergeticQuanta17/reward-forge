# RL Studio on Google Colab

`rl_studio_colab.ipynb` runs the project's GPU training path (Brax PPO on MJX / MuJoCo Playground, the `backend/gpu_worker` subprocess) on a Colab T4/L4/A100: pick a catalog env, train with its default reward, write a custom reward expression with named state, compare, and optionally run a small Reward Forge with Claude as designer and judge.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EnergeticQuanta17/reward-forge/blob/feat/reward-forge/colab/rl_studio_colab.ipynb)

The badge and `REPO_URL` work once the GitHub repo is public; switch the branch in the link to `main` after merging. Template:
`https://colab.research.google.com/github/<org>/<repo>/blob/<branch>/colab/rl_studio_colab.ipynb`

## Use
1. Open the notebook, **Runtime > Change runtime type > T4 GPU**.
2. Parameters cell: keep `REPO_URL` (needs the repo to be public) **or** `USE_UPLOAD = True` and upload a zip of the repo root (`git archive -o rl-studio.zip HEAD`).
3. Forge (section d): add a Colab secret `ANTHROPIC_API_KEY` (left sidebar key icon, enable notebook access). Without a key the cell skips itself. Never paste a key into a cell.

Files: `rls_colab.py` (setup, worker runner with live progress, plots), `forge_lite.py` (mini forge), `requirements-colab.txt` (pins mirroring `backend/requirements-jax.txt`).

## What it installs
A private venv (`/content/venv-jax`, via `uv`) with `jax[cuda12]==0.12.1` (or `cuda13` when the driver is >= 580), `mujoco`/`mujoco-mjx` 4.0.1, `brax` 0.14.2, `playground` 0.2.0, `flax` 0.12.12, `orbax-checkpoint` 0.12.12, `numpy` 2.5.5. Colab's own packages are untouched. Training runs as `python -m gpu_worker` from `backend/` exactly as in the app.

## Known limits
- **Free tier**: sessions idle out and are capped (roughly 12 h, often less, no guarantee of a GPU). Defaults are sized for about 15 min of GPU for (a)-(c). Runs are not resumable across a recycled VM: download `WORK_DIR` (zip + `files.download`) before it expires, or mount Drive and point `WORK_DIR` there.
- **VRAM**: T4 has 16 GB (15 usable). `NUM_ENVS` 1024-2048 is fine for Brax envs and the planar dm_control tasks; heavy Playground envs (humanoid/G1/manipulation with their default 8192+ envs) may OOM: lower `NUM_ENVS`.
- **T4 is sm_75 (Turing)**: no bf16 tensor cores, roughly 3-5x slower than an RTX 5070 Ti-class card for this workload. JAX CUDA wheels support sm_75, but that was **not verified on a real T4** by us.
- First PPO call JIT-compiles for 1-3 min before the first progress line; this is normal.
- Rendering uses MuJoCo EGL (GPU runtimes) or OSMesa (CPU); videos are best-effort and the run still succeeds without them.
- Locomotion envs (Go1, G1, Humanoid) need tens of millions of steps to look good: out of reach in a 15 min free-tier budget.

## Why only a "lite" forge, and no full UI
The real forge orchestrator (`backend/forge/orchestrator.py`) needs the app stack: Redis + RQ workers, SQLite stores, WebSocket broadcast, and (for the Gymnasium tiers) torch/SB3. `backend/requirements.txt` pins `numpy==1.24.3`, `box2d-py`, `swig` and others that do not install on Colab's Python 3.12, and the repo keeps JAX out of that environment on purpose. `forge_lite.py` reuses the designer, Anthropic provider and judge from `backend/forge/` plus the GPU worker, but skips multi-seed validation, random-baseline calibration, hacking diagnostics, domain randomisation/halving and persistence. Its numbers are demo-grade and must not be quoted (Results Integrity rule).
The web UI is not served: it needs the full backend + Redis and uses WebSockets, which Colab's kernel port proxy (`serve_kernel_port_as_window`) is not known to pass; only the static showcase build can be served (optional cell).

## Open questions
See the report that accompanied this change (Colab CUDA driver/wheel choice, repo visibility, API-cost guardrails, whether to run the real orchestrator via a Docker-less Redis build).
