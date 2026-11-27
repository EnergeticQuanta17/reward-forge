#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=4000000 FORGE_MJX_NUM_ENVS=4096
exec scripts/run_gpu_forge_local.sh --tag humanoid --env Brax-Humanoid --preset quick --slug humanoid-walk-forward \
  --goal "Walk forward with an upright torso"
