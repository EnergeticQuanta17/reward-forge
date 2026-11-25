#!/usr/bin/env bash
# gflow job: Go1Getup + H1JoystickGaitTracking + Brax-Hopper back-to-back through the sweep code path (separate
# results file), with an nvidia-smi sampler to see per-process VRAM (JAX + Warp).
# gbatch --gpus 1 --time 00:40:00 -P rl-studio --name rl-studio-test-mjx-hardening scripts/run_gpu_hardening_check.sh
set -e
cd "$(dirname "$0")/.."
OUT=logs/gpu-sweep-hardening
mkdir -p "$OUT"
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sleep 5; done ) > "$OUT/vram.log" 2>&1 &
SAMP=$!
trap 'kill $SAMP 2>/dev/null || true' EXIT
MUJOCO_GL=egl env -u PYTHONPATH venv/bin/python scripts/gpu_sweep_all.py \
  --only Playground-Go1Getup,Playground-H1JoystickGaitTracking,Brax-Hopper --results "$OUT/results.json" "$@"
