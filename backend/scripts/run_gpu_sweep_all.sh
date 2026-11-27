#!/usr/bin/env bash
# gflow job wrapper for gpu_sweep_all.py (main venv drives the JAX worker in venv-jax). Run from anywhere.
# Submit with: gbatch --gpus 1 --time 05:00:00 --requeue -P rl-studio --name rl-studio-sweep-mjx-all-envs scripts/run_gpu_sweep_all.sh --resume
set -e
cd "$(dirname "$0")/.."
MUJOCO_GL=egl env -u PYTHONPATH venv/bin/python scripts/gpu_sweep_all.py "$@"
