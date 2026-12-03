import os
from typing import Dict, Any, Optional

FORGE_LLM_PROVIDER = os.getenv("FORGE_LLM_PROVIDER", "agent")   # "agent" | "anthropic" | "local" | "fake"
FORGE_LLM_MODEL = os.getenv("FORGE_LLM_MODEL", "claude-opus-5-5")
# Judge with the telemetry-overlaid composite packet (forge/judge_frames.py) when one exists.
FORGE_JUDGE_COMPOSITES = os.getenv("FORGE_JUDGE_COMPOSITES", "true").lower() == "true"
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

# Search presets. `validation_seeds` is the number of independent TRAINING seeds per validation arm: claims need >= 5.
# `search_seeds` > 1 trains each candidate on that many seeds and ranks by the mean (non-halving search only; costs
# proportionally more GPU). `successive_halving` cuts weak candidates at partial budgets on GPU envs (explicit
# contract halving still wins). `finalists` = how many top search candidates get the multi-seed validation.
# Override any key globally with FORGE_PRESET_OVERRIDES='{"eureka": {"candidates": 12}}' or per forge via
# forge.settings["preset_overrides"].
PRESETS: Dict[str, Dict[str, Any]] = {
    "quick":    {"candidates": 3, "generations": 2, "eval_episodes": 5,  "validation_seeds": 5, "search_seeds": 1},
    "standard": {"candidates": 4, "generations": 3, "eval_episodes": 10, "validation_seeds": 5, "search_seeds": 1},
    "thorough": {"candidates": 6, "generations": 4, "eval_episodes": 10, "validation_seeds": 5, "search_seeds": 1},
    # Eureka-style: many candidates per generation, weak ones cut early by successive halving.
    "eureka":   {"candidates": 8, "generations": 4, "eval_episodes": 10, "validation_seeds": 5, "search_seeds": 1,
                 "successive_halving": True, "finalists": 2},
}


def _apply_preset_overrides() -> None:
    import json
    raw = os.getenv("FORGE_PRESET_OVERRIDES", "")
    if not raw:
        return
    try:
        for name, cfg in (json.loads(raw) or {}).items():
            if isinstance(cfg, dict):
                PRESETS[name] = {**PRESETS.get(name, PRESETS["standard"]), **cfg}
    except (ValueError, TypeError):
        pass


_apply_preset_overrides()


def preset_config(preset: str, overrides: Optional[Dict[str, Any]] = None,
                  presets: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Resolved preset (unknown name -> standard) with optional per-forge overrides applied."""
    table = presets if presets is not None else PRESETS
    cfg = dict(table.get(preset) or table.get("standard") or PRESETS["standard"])
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    cfg["validation_seeds"] = max(1, min(int(cfg.get("validation_seeds", 5)), len(VALIDATION_SEEDS_ALL)))
    return cfg


SEARCH_TIMESTEPS: Dict[str, int] = {
    "CartPole-v1": 30_000,
    # Default PPO is still in the "hover" phase at 150k (every candidate looked identical);
    # touchdowns appear around 250-300k.
    "LunarLander-v3": 300_000,
    "Hopper-v5": 200_000,
    # Offline probes (default SB3 PPO, single env) on the front-leg-lift goal: fitness was still
    # at the random baseline at 200k steps and only reached the 0.35 m target around 1M.
    "HalfCheetah-v5": 1_000_000,
}

VALIDATION_TIMESTEPS: Dict[str, int] = {k: v * 2 for k, v in SEARCH_TIMESTEPS.items()}
# 2x of 1M would make each HalfCheetah validation run ~35 min; validate at the search budget.
VALIDATION_TIMESTEPS["HalfCheetah-v5"] = SEARCH_TIMESTEPS["HalfCheetah-v5"]
VALIDATION_TIMESTEPS["LunarLander-v3"] = 400_000
VALIDATION_SEEDS_ALL = [11, 23, 37, 41, 59, 71, 83, 97]
VALIDATION_SEEDS = VALIDATION_SEEDS_ALL[:5]
# Every forge evaluation episode (search, validation, random baseline) is capped at this many steps,
# so "sum"/"final" fitness values are comparable across all of them.
FORGE_EVAL_MAX_STEPS = 500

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


# ---- GPU (mjx) catalog envs: forge-supported when the catalog marks them ("forge.supported": a state schema exists)
# Per-candidate Brax PPO budget when the contract sets none (the contract field is capped at 2M; this default
# applies only to it). Validation runs use 2x. Override per run with FORGE_GPU_SEARCH_TIMESTEPS (recorded in the
# forge settings via the job's totalTimesteps, so the report shows what was actually used).
import os as _os


def _gpu_search_default() -> int:
    import os
    try:
        v = int(float(os.getenv("FORGE_GPU_SEARCH_TIMESTEPS", "") or 0))
    except ValueError:
        v = 0
    return v if v >= 100_000 else 5_000_000


GPU_SEARCH_TIMESTEPS_DEFAULT = _gpu_search_default()
# Set when the operator passed FORGE_GPU_SEARCH_TIMESTEPS: on GPU envs that budget then beats the LLM contract's
# training_timesteps (capped at 2M for the CPU envs), which otherwise silently shrank 50M runs to 1M (forge 239/241).
GPU_SEARCH_TIMESTEPS_OPERATOR_SET = bool(_os.getenv("FORGE_GPU_SEARCH_TIMESTEPS"))


# GPU envs whose native reward is the hand-tuned expert reward FOR THE TASK itself (e.g. Playground Go1Handstand):
# their `default` arm is a fair baseline, not a reference. Marked by "forge.nativeRewardIsTaskExpert" in the config.
TASK_EXPERT_ENVS: set = set()


def _gpu_forge_envs() -> list:
    import json
    from pathlib import Path
    out = []
    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "environments"
    for p in sorted(cfg_dir.glob("*.json")):
        if not p.name.startswith(("Brax-", "Playground-")):
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if (d.get("forge") or {}).get("supported"):
            out.append(d.get("id") or p.stem)
            if (d.get("forge") or {}).get("nativeRewardIsTaskExpert"):
                TASK_EXPERT_ENVS.add(d.get("id") or p.stem)
    return out


for _env in _gpu_forge_envs():
    FORGE_SUPPORTED_ENVS[_env] = "PPO"
    SEARCH_TIMESTEPS[_env] = GPU_SEARCH_TIMESTEPS_DEFAULT
    VALIDATION_TIMESTEPS[_env] = GPU_SEARCH_TIMESTEPS_DEFAULT * 2
