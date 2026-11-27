#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=20000000 FORGE_MJX_NUM_ENVS=2048
exec scripts/run_gpu_forge_local.sh --tag go1 --env Playground-Go1JoystickFlatTerrain --preset quick --slug go1-trot-backwards \
  --goal "Trot backwards steadily while keeping the body level"
