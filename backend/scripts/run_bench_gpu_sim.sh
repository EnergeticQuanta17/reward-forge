#!/usr/bin/env bash
# gflow job wrapper for bench_gpu_sim.py (run from backend/)
set -e
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
env -u PYTHONPATH venv-jax/bin/python scripts/bench_gpu_sim.py "$@"
