#!/usr/bin/env bash
# Household: open a cabinet drawer to a target opening. Playground recipe 40M steps / 2048 envs.
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=40000000 FORGE_MJX_NUM_ENVS=2048 FORGE_STOP_SCORE=0.9 \
       FORGE_PLATEAU_PATIENCE=3 FORGE_PRESET_OVERRIDES='{"eureka": {"generations": 6}}' E2E_PORT=8125
exec scripts/run_gpu_forge_local.sh --tag panda-open-drawer --env Playground-PandaOpenCabinet --preset eureka --slug panda-open-drawer \
  --run-timeout 17000 --fitness-json scripts/forge_goals/panda-open-drawer.fitness.json \
  --goal "Open the cabinet drawer: grab the handle and pull the drawer open until the handle reaches its target"
