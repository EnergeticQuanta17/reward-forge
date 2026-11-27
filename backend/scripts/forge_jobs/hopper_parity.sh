#!/usr/bin/env bash
# Same goal text and fitness as the CPU/sb3 showcase hopper-hop-backwards (forge_002234cb1dfe), now on Brax-Hopper (mjx).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=5000000 FORGE_MJX_NUM_ENVS=2048
exec scripts/run_gpu_forge_local.sh --tag hopper-parity --env Brax-Hopper --preset quick --slug hopper-hop-backwards-mjx \
  --fitness-json scripts/forge_goals/hopper-hop-backwards.fitness.json \
  --goal "$(cat scripts/forge_goals/hopper-hop-backwards.goal.txt)"
