#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=30000000 FORGE_MJX_NUM_ENVS=4096
exec scripts/run_gpu_forge_local.sh --tag go1-handstand --env Playground-Go1Handstand --preset quick --slug go1-handstand \
  --fitness-json scripts/forge_goals/go1-handstand.fitness.json \
  --goal "Do a handstand: balance the robot dog upside down on its front legs with its hind legs straight up in the air"
