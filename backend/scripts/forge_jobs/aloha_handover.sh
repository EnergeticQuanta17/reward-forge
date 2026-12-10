#!/usr/bin/env bash
# Factory: bimanual hand-over (left arm picks, hands to right arm, right arm places). Playground recipe 100M / 2048.
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=100000000 FORGE_MJX_NUM_ENVS=2048 FORGE_STOP_SCORE=0.9 \
       FORGE_PLATEAU_PATIENCE=3 FORGE_PRESET_OVERRIDES='{"eureka": {"generations": 6}}' E2E_PORT=8126
exec scripts/run_gpu_forge_local.sh --tag aloha-handover --env Playground-AlohaHandOver --preset eureka --slug aloha-handover \
  --run-timeout 17000 --fitness-json scripts/forge_goals/aloha-handover.fitness.json \
  --goal "Two robot arms: the left arm picks up the box and hands it to the right arm, which places it at the target"
