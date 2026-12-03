#!/usr/bin/env bash
# Preemptible-safe (resumes the same forge after a gflow requeue; see run_gpu_forge_local.sh). Submit with:
#   --preemptible --preempt-grace 5m
# Unitree G1 stand on one leg (humanoid stepping stone toward a handstand). Standard preset (4 rewards x 3 rounds),
# search 100M -> validation 200M (Playground's G1 joystick budget). No expert reward exists for this task;
# arms = forge finalists vs fitness_direct, default_targeted (zero command = stand still) and default.
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=100000000 FORGE_MJX_NUM_ENVS=8192
exec scripts/run_gpu_forge_local.sh --tag g1-one-leg --env Playground-G1JoystickFlatTerrain --preset standard --slug g1-one-leg \
  --fitness-json scripts/forge_goals/g1-one-leg.fitness.json \
  --goal "Stand still on one leg: keep the body upright and balanced on one foot with the other foot lifted well off the ground"
