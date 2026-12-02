#!/usr/bin/env bash
# Handstand phase 2: eureka preset (8 rewards x 4 rounds, successive halving, 2 finalists x 5 seeds).
# Search 50M steps per candidate -> validation 100M (2x), matching the phase-1 arms (jobs 226-228).
# Fitness = 'hold' (nose-down AND height >= 0.30 m), so a headstand cannot win the search (job 227 lesson).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=50000000 FORGE_MJX_NUM_ENVS=8192
exec scripts/run_gpu_forge_local.sh --tag go1-handstand-eureka --env Playground-Go1Handstand --preset eureka --slug go1-handstand-eureka \
  --fitness-json scripts/forge_goals/go1-handstand-hold.fitness.json \
  --goal "Do a handstand: balance the robot dog upside down on its front legs with its hind legs straight up in the air"
