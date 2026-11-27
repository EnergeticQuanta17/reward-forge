#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=15000000 FORGE_MJX_NUM_ENVS=4096
exec scripts/run_gpu_forge_local.sh --tag leap-cube --env Playground-LeapCubeRotateZAxis --preset quick --slug leap-cube-spin \
  --fitness-json scripts/forge_goals/leap-cube-spin.fitness.json \
  --goal "Spin the cube in the robot hand as fast as possible, counter-clockwise about the vertical axis, without dropping it"
