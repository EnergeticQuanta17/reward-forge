import os
from typing import Dict, Any

FORGE_LLM_PROVIDER = os.getenv("FORGE_LLM_PROVIDER", "anthropic")   # "anthropic" | "fake"
FORGE_LLM_MODEL = os.getenv("FORGE_LLM_MODEL", "claude-opus-5-5")
FORGE_JUDGE_ENABLED = os.getenv("FORGE_JUDGE_ENABLED", "true").lower() == "true"

FORGE_SUPPORTED_ENVS: Dict[str, str] = {
    "CartPole-v1": "PPO",
    "LunarLander-v3": "PPO",
    "Hopper-v5": "PPO",
    "HalfCheetah-v5": "PPO",
}

PRESETS: Dict[str, Dict[str, int]] = {
    "quick":    {"candidates": 3, "generations": 2, "eval_episodes": 5,  "validation_seeds": 3},
    "standard": {"candidates": 4, "generations": 3, "eval_episodes": 10, "validation_seeds": 5},
    "thorough": {"candidates": 6, "generations": 4, "eval_episodes": 10, "validation_seeds": 5},
}

SEARCH_TIMESTEPS: Dict[str, int] = {
    "CartPole-v1": 30_000,
    "LunarLander-v3": 150_000,
    "Hopper-v5": 200_000,
    "HalfCheetah-v5": 200_000,
}

VALIDATION_TIMESTEPS: Dict[str, int] = {k: v * 2 for k, v in SEARCH_TIMESTEPS.items()}
VALIDATION_SEEDS = [11, 23, 37, 41, 59]

MAX_TERMS_PER_CANDIDATE = 6
MAX_REPAIR_ROUNDS = 2
PROMPT_VERSION = "forge-v1"
