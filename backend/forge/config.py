import os
from typing import Dict, Any

FORGE_LLM_PROVIDER = os.getenv("FORGE_LLM_PROVIDER", "agent")   # "agent" | "anthropic" | "fake"
FORGE_LLM_MODEL = os.getenv("FORGE_LLM_MODEL", "claude-opus-5-5")
FORGE_JUDGE_ENABLED = os.getenv("FORGE_JUDGE_ENABLED", "true").lower() == "true"
FORGE_AGENT_TIMEOUT_S = int(os.getenv("FORGE_AGENT_TIMEOUT_S", "1800"))
FORGE_AGENT_JUDGE = os.getenv("FORGE_AGENT_JUDGE", "true").lower() == "true"
RL_STUDIO_AGENT_TOKEN = os.getenv("RL_STUDIO_AGENT_TOKEN", "")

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
PROMPT_VERSION = "forge-v2"

# Per-million-token pricing: (input_price_per_mtok, output_price_per_mtok)
LLM_PRICING: Dict[str, Dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.40},
    "claude-3-5-sonnet": {"input": 3.0, "output": 15.0, "cache_read": 0.30},
    "claude-3-haiku": {"input": 0.25, "output": 1.25, "cache_read": 0.025},
    "default": {"input": 4.0, "output": 20.0, "cache_read": 0.40},
}
