"""Pluggable trainer backends for forge candidates.

Only ``sb3`` (Stable-Baselines3 on Gymnasium, CPU env stepping, optional parallel envs and
CUDA/CPU learner) is implemented. ``mjx`` is a reserved slot for GPU-parallel rollouts
(MuJoCo MJX / Brax PPO). It is intentionally not implemented: see
``.claude/plans/workstation/gpu-parallel-training.md`` section 2b for what a working port needs.

Contract every backend must honour (so forge fitness stays comparable):
  * it trains on the candidate's reward policy (rewards/expression.py semantics, per env),
  * it produces an SB3-loadable checkpoint OR a policy adapter usable by
    ``policy_loop.evaluator.evaluate_generic``, because fitness is ALWAYS measured by rolling the
    policy out in the Gymnasium v5 env with ``FORGE_EVAL_MAX_STEPS`` and the fixed forge seeds,
  * it releases all GPU memory when the job ends (the VLM judge loads next).
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Protocol

logger = logging.getLogger(__name__)

IMPLEMENTED_BACKENDS = ("sb3",)
RESERVED_BACKENDS = ("mjx",)


class TrainerBackend(Protocol):
    name: str

    def supports(self, environment_id: str, algorithm: str) -> bool: ...

    def train(self, *, environment_id: str, algorithm: str, reward_policy: Any, total_timesteps: int,
              seed: int, compute: Dict[str, Any]) -> Dict[str, Any]:
        """Train and return {"checkpoint_path": str, "episode_terms": list, ...}."""
        ...


def resolve_trainer_backend(requested: str | None = None) -> str:
    """Return the backend name to use. Unknown or unimplemented values fail loudly.

    Failing (instead of silently falling back to sb3) matters for the Results Integrity Rule:
    a run must never claim to have used a backend it did not use.
    """
    value = (requested if requested is not None else os.getenv("FORGE_TRAINER_BACKEND", "sb3")).strip().lower() or "sb3"
    if value in IMPLEMENTED_BACKENDS:
        return value
    if value in RESERVED_BACKENDS:
        raise NotImplementedError(
            f"FORGE_TRAINER_BACKEND={value!r} is reserved but not implemented. GPU-parallel MJX/Brax "
            "training needs a JAX reward-expression compiler and Gymnasium-side fitness evaluation; "
            "see .claude/plans/workstation/gpu-parallel-training.md. Use 'sb3' (with FORGE_N_ENVS) for now.")
    raise ValueError(f"Unknown FORGE_TRAINER_BACKEND={value!r}; expected one of {IMPLEMENTED_BACKENDS}")
