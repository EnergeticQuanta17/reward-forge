#!/usr/bin/env bash
# Re-run of go1.sh now that the contract fitness is evaluated on the MJX env (previously the native return was the
# score, so the default reward won by construction) and with the fitness sign fixed (backward = -base_lin_vel[0]).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=30000000 FORGE_MJX_NUM_ENVS=2048
exec scripts/run_gpu_forge_local.sh --tag go1-v2 --env Playground-Go1JoystickFlatTerrain --preset quick --slug go1-trot-backwards-v2 \
  --fitness-json scripts/forge_goals/go1-trot-backwards.fitness.json \
  --goal "Trot backwards steadily while keeping the body level"
