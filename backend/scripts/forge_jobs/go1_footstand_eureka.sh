#!/usr/bin/env bash
# Preemptible-safe (resumes the same forge after a gflow requeue; see run_gpu_forge_local.sh). Submit with:
#   --preemptible --preempt-grace 5m
# Go1 footstand (stand on hind legs), eureka preset, search 50M -> validation 100M (Playground's tuned budget).
# Fitness = 'hold' (nose-up AND height >= 0.30 m). The forge's 'default' arm is Playground's expert reward.
# v2 (2026-12-03): v1 (jobs 239/241) silently trained at 1M/0.5M because the LLM contract's training_timesteps beat
# FORGE_GPU_SEARCH_TIMESTEPS; fixed in forge/orchestrator.py, and the driver now cancels on a budget mismatch.
# Estimate ~3.6 h (search ~50 min, validation 4 arms x 5 seeds x 100M ~80 min, local LLM judge ~85 min).
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=50000000 FORGE_MJX_NUM_ENVS=8192
exec scripts/run_gpu_forge_local.sh --tag go1-footstand-eureka-v2 --env Playground-Go1Footstand --preset eureka --slug go1-footstand-eureka-v2 --run-timeout 17000 \
  --fitness-json scripts/forge_goals/go1-footstand-hold.fitness.json \
  --goal "Stand up on the hind legs like a begging dog: trunk vertical with the nose up and the front legs off the ground"
