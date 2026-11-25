"""Pluggable trainer backends for forge candidates.

* ``sb3``  - Stable-Baselines3 on Gymnasium (CPU env stepping, optional parallel envs, CUDA/CPU learner).
* ``mjx``  - GPU-native training: Brax PPO on MJX / MuJoCo Playground envs, run in a separate JAX
             process (``backend/venv-jax`` + ``backend/gpu_worker``; see ``training/backends/brax_mjx.py``).
             ``brax_mjx`` is accepted as an alias.

Selecting the backend:
  * GPU catalog envs (``Brax-*``, ``Playground-*``) always use ``mjx`` (they have no Gymnasium env).
  * ``FORGE_TRAINER_BACKEND=mjx`` trains the Tier A Gymnasium envs (``Hopper-v5`` ...) on their Brax/MJX twin;
    fitness is still measured by rolling the policy out in the Gymnasium v5 env when the twin's
    observation layout is verified identical (otherwise MJX evaluation only, stated in the report).
  * everything else uses ``sb3``.

Contract every backend must honour (so forge fitness stays comparable):
  * it trains on the candidate's reward policy (rewards/expression.py semantics, per env),
  * it produces an SB3-loadable checkpoint OR a policy adapter usable by
    ``policy_loop.evaluator.evaluate_generic``, because fitness is ALWAYS measured by rolling the
    policy out in the Gymnasium v5 env with ``FORGE_EVAL_MAX_STEPS`` and the fixed forge seeds,
    where a Gymnasium twin exists,
  * it releases all GPU memory when the job ends (the VLM judge loads next).
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Protocol

logger = logging.getLogger(__name__)

IMPLEMENTED_BACKENDS = ("sb3", "mjx")
RESERVED_BACKENDS: tuple = ()
ALIASES = {"brax_mjx": "mjx", "brax": "mjx"}
GPU_ENV_PREFIXES = ("Brax-", "Playground-")


class TrainerBackend(Protocol):
    name: str

    def supports(self, environment_id: str, algorithm: str) -> bool: ...

    def train(self, *, environment_id: str, algorithm: str, reward_policy: Any, total_timesteps: int,
              seed: int, compute: Dict[str, Any]) -> Dict[str, Any]:
        """Train and return {"checkpoint_path": str, "episode_terms": list, ...}."""
        ...


def is_gpu_env(environment_id: Optional[str]) -> bool:
    return bool(environment_id) and str(environment_id).startswith(GPU_ENV_PREFIXES)


def gpu_twin_of(environment_id: Optional[str]) -> Optional[str]:
    """GPU catalog id that trains the same robot as a Gymnasium env (``Hopper-v5`` -> ``Brax-Hopper``)."""
    from rewards.state_schema_mjx import GYM_TWINS
    for gpu_id, gym_id in GYM_TWINS.items():
        if gym_id == environment_id:
            return gpu_id
    return None


def resolve_trainer_backend(requested: str | None = None, environment_id: str | None = None) -> str:
    """Return the backend name to use. Unknown or impossible choices fail loudly.

    Failing (instead of silently falling back to sb3) matters for the Results Integrity Rule:
    a run must never claim to have used a backend it did not use.
    """
    explicit = requested is not None
    value = (requested if explicit else os.getenv("FORGE_TRAINER_BACKEND", "sb3")).strip().lower() or "sb3"
    value = ALIASES.get(value, value)
    if value not in IMPLEMENTED_BACKENDS:
        raise ValueError(f"Unknown FORGE_TRAINER_BACKEND={value!r}; expected one of {IMPLEMENTED_BACKENDS}")
    if is_gpu_env(environment_id):
        if value == "sb3" and explicit:
            raise ValueError(f"{environment_id} is a GPU-only environment and cannot be trained with the sb3 backend")
        return "mjx"
    if value == "mjx" and environment_id is not None and gpu_twin_of(environment_id) is None:
        raise ValueError(f"FORGE_TRAINER_BACKEND=mjx but {environment_id} has no Brax/MJX twin; Tier A twins: "
                         "Hopper, HalfCheetah, Walker2d, Ant, Humanoid, HumanoidStandup (v5). "
                         "Use sb3 for this environment.")
    return value


def get_trainer_backend(name: str) -> "TrainerBackend":
    name = resolve_trainer_backend(name)
    if name == "mjx":
        from training.backends.brax_mjx import BraxMJXBackend
        return BraxMJXBackend()
    raise ValueError("The sb3 backend runs through RLManager/AlgorithmManager, not a TrainerBackend object")
