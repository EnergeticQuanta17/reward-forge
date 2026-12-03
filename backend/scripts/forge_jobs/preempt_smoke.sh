#!/usr/bin/env bash
# Preemption smoke: the tiny Hopper handoff forge, submitted --preemptible and preempted by hand (gjob preempt <id>)
# mid-training, to prove the forge resumes the SAME forge id with no failed seeds. Not exported, not a result.
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=500000 FORGE_MJX_NUM_ENVS=1024
export FORGE_LOCAL_MODELS_FILE="$PWD/scripts/forge_goals/local-models-smoke.json"
exec scripts/run_gpu_forge_local.sh --tag preempt-smoke --env Brax-Hopper --preset quick --no-export --slug _smoke \
  --goal "Hop forward as fast as possible without falling over"
