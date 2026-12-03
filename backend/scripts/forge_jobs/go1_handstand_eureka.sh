#!/usr/bin/env bash
# Preemptible-safe (resumes the same forge after a gflow requeue; see run_gpu_forge_local.sh). Submit with:
#   --preemptible --preempt-grace 5m
# Handstand phase 2: eureka preset (8 rewards x 4 rounds, successive halving, 2 finalists x 5 seeds).
# Search 50M steps per candidate -> validation 100M (2x), matching the phase-1 arms (jobs 226-228).
# Fitness = 'hold' (nose-down AND height >= 0.30 m), so a headstand cannot win the search (job 227 lesson).
# v2 (2026-12-03): v1 (jobs 239/241) silently trained at 1M/0.5M because the LLM contract's training_timesteps beat
# FORGE_GPU_SEARCH_TIMESTEPS; fixed in forge/orchestrator.py, and the driver now cancels on a budget mismatch.
# Estimate ~3.6 h (search ~50 min, validation 4 arms x 5 seeds x 100M ~80 min, local LLM judge ~85 min).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=50000000 FORGE_MJX_NUM_ENVS=8192
exec scripts/run_gpu_forge_local.sh --tag go1-handstand-eureka-v2 --env Playground-Go1Handstand --preset eureka --slug go1-handstand-eureka-v2 --run-timeout 17000 \
  --fitness-json scripts/forge_goals/go1-handstand-hold.fitness.json \
  --goal "Do a handstand: balance the robot dog upside down on its front legs with its hind legs straight up in the air"
