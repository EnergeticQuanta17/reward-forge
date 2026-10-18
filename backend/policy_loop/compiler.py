"""Transparent, deterministic compilation of the bounded CartPole task."""

import hashlib
import json
import re
from typing import Any, Dict, List


class UnsupportedTaskError(ValueError):
    """Raised when a description falls outside the deliberately narrow compiler."""


def _stable_hash(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return f"cfg_{hashlib.sha256(encoded).hexdigest()[:12]}"


def compile_task_description(description: str, seeds: List[int] | None = None) -> Dict[str, Any]:
    normalized = " ".join(description.strip().split())
    lowered = normalized.lower()
    if not normalized or not ("cartpole" in lowered or ("pole" in lowered and "balance" in lowered)):
        raise UnsupportedTaskError(
            "This compiler currently supports CartPole balancing only. Mention CartPole and the balancing goal explicitly."
        )

    seed_set = seeds or [11, 23, 37, 41, 59]
    if len(seed_set) > 20 or len(set(seed_set)) != len(seed_set) or any(seed < 0 for seed in seed_set):
        raise ValueError("Evaluation seeds must be 1-20 unique non-negative integers.")

    threshold_match = re.search(r"(?:at least|threshold(?: of)?|>=?|≥)\s*(\d+(?:\.\d+)?)", lowered)
    threshold = float(threshold_match.group(1)) if threshold_match else 195.0
    budget_match = re.search(r"(?:train(?:ing)?(?: for)?|budget(?: of)?)\s*(\d[\d,]*)\s*(?:steps|timesteps)", lowered)
    training_steps = int(budget_match.group(1).replace(",", "")) if budget_match else 50_000

    plan: Dict[str, Any] = {
        "schema": "rl-studio-run-plan/v1",
        "description": normalized,
        "environment": {"id": "CartPole-v1", "revision": "gymnasium-1.2.0"},
        "algorithm": {"id": "DQN", "revision": "sb3-2.7.0"},
        "training": {
            "total_timesteps": training_steps,
            "hyperparameters": {
                "learning_rate": 0.0001,
                "buffer_size": 50_000,
                "batch_size": 32,
                "gamma": 0.99,
                "exploration_fraction": 0.1,
            },
        },
        "evaluation": {
            "protocol_revision": "cartpole-deterministic-v1",
            "metric": "mean_episode_return",
            "threshold": threshold,
            "seeds": seed_set,
            "max_steps": 500,
            "deterministic": True,
        },
        "compiler_notices": [
            "Environment fixed to CartPole-v1 for this release.",
            "DQN selected as the supported discrete-action baseline.",
            "Defaults remain editable in the canonical plan before training.",
        ],
    }
    plan["config_hash"] = _stable_hash(plan)
    return plan
