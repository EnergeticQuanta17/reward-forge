#!/usr/bin/env bash
# Bimanual peg insertion forge (Aloha, MuJoCo Warp): mid-air insertion test with a 4-step funnel and 2 cheat checks.
# Playground's own reward at its 150M recipe (job 448) lifts the peg 14 cm but never the socket past 3.4 cm: fitness 0,
# funnel 0.175. Budget: 100M search steps (rungs 25/50/100M), validation 200M, 1024 envs (Playground's PPO setting,
# ~600k steps/s measured), up to 6 rounds, plateau stop after 3 rounds without progress, early stop at 0.9.
# Estimate ~4 h: ~10 min training + ~15 min coach/eval per round, ~75 min validation (3 arms x 5 seeds x 200M).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=100000000 FORGE_MJX_NUM_ENVS=1024 FORGE_STOP_SCORE=0.9 \
       FORGE_PLATEAU_PATIENCE=3 FORGE_PRESET_OVERRIDES='{"eureka": {"generations": 6}}'
exec scripts/run_gpu_forge_local.sh --tag aloha-peg --env Playground-AlohaSinglePegInsertion --preset eureka --slug aloha-peg \
  --run-timeout 19000 --fitness-json scripts/forge_goals/aloha-peg-insertion.fitness.json \
  --goal "Two robot arms: the left arm picks up the blue socket, the right arm picks up the red peg, and they insert the peg into the socket in mid-air"
