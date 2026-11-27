#!/usr/bin/env bash
# Go1 gets up from a fall and stands; contract fitness evaluated on the MJX env (no Gymnasium twin).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=20000000 FORGE_MJX_NUM_ENVS=4096
exec scripts/run_gpu_forge_local.sh --tag go1-getup --env Playground-Go1Getup --preset quick --slug go1-getup \
  --fitness-json scripts/forge_goals/go1-getup.fitness.json \
  --goal "Get up from lying on the ground and stand upright on all four legs as quickly as possible"
