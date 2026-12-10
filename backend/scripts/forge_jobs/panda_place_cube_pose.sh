#!/usr/bin/env bash
# Factory: pick a cube and hold it at a goal position and orientation. Playground recipe 20M / 2048; search uses 40M.
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=40000000 FORGE_MJX_NUM_ENVS=2048 FORGE_STOP_SCORE=0.9 \
       FORGE_PLATEAU_PATIENCE=3 FORGE_PRESET_OVERRIDES='{"eureka": {"generations": 6}}' E2E_PORT=8127
exec scripts/run_gpu_forge_local.sh --tag panda-place-cube-pose --env Playground-PandaPickCubeOrientation --preset eureka --slug panda-place-cube-pose \
  --run-timeout 17000 --fitness-json scripts/forge_goals/panda-place-cube-pose.fitness.json \
  --goal "Pick up the cube and hold it at the goal position, rotated to the goal orientation, like placing a part into a fixture"
