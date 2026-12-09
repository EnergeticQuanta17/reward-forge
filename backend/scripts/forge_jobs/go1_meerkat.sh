#!/usr/bin/env bash
# Footstand forge v3 for the public tour: new goal wording, graded tie-break between 0% candidates, and the search
# stops as soon as a full-budget candidate scores >= 0.95 (forge 262 reached 0.969 in round 2 and then spent 78 min
# on two more rounds that did not beat it). Estimate 2.2 h if it stops after round 2, 3.6 h if it never stops (job 262).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=50000000 FORGE_MJX_NUM_ENVS=8192 FORGE_STOP_SCORE=0.95
exec scripts/run_gpu_forge_local.sh --tag go1-meerkat --env Playground-Go1Footstand --preset eureka --slug go1-meerkat --run-timeout 17000 \
  --fitness-json scripts/forge_goals/go1-meerkat.fitness.json \
  --goal "Stand up tall on the hind legs like a meerkat: trunk vertical with the nose up and the front legs off the ground"
