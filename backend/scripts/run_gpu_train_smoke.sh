#!/usr/bin/env bash
# gflow job wrapper for gpu_train_smoke.py (main venv drives the JAX worker in venv-jax). Run from anywhere.
set -e
cd "$(dirname "$0")/.."
MUJOCO_GL=egl env -u PYTHONPATH venv/bin/python scripts/gpu_train_smoke.py "$@"
