#!/usr/bin/env bash
# Cheap GPU-handoff smoke: a tiny full forge on Brax-Hopper with the local model (designer thinking capped so it
# is fast). Proves llama-server <-> mjx training handoffs inside one forge. Not exported, not a result.
cd "$(dirname "$0")/../.."
export FORGE_GPU_SEARCH_TIMESTEPS=500000 FORGE_MJX_NUM_ENVS=1024
export FORGE_LOCAL_MODELS_FILE="$PWD/scripts/forge_goals/local-models-smoke.json"
exec scripts/run_gpu_forge_local.sh --tag handoff-smoke --env Brax-Hopper --preset quick --no-export --slug _smoke \
  --goal "Hop forward as fast as possible without falling over"
