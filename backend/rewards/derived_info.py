"""Derived info keys computed from simulator state.

Some goals need quantities the observation vector does not contain. For example, the
HalfCheetah-v5 observation has no front-foot height: ``obs[0]`` is the torso's ``rootz``
slide joint and ``obs[1]`` the torso pitch (``rooty``). These helpers read MuJoCo
``data`` directly and add the values to the step ``info`` dict so reward terms and
fitness expressions can use them as ``info["front_foot_z"]`` etc.

Every key added here must also be listed under ``forge.infoVariables`` for the
environment in ``frontend/src/config/environment-reference.json`` so the validator and the
designer prompt know about it.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


def _half_cheetah(env: Any) -> Dict[str, float]:
    u = env.unwrapped
    m, d = u.model, u.data
    torso = m.body("torso").id
    return {
        "front_foot_z": float(d.geom_xpos[m.geom("ffoot").id][2]),
        "back_foot_z": float(d.geom_xpos[m.geom("bfoot").id][2]),
        "head_z": float(d.geom_xpos[m.geom("head").id][2]),
        "torso_z": float(d.xpos[torso][2]),
        "torso_angle": float(d.qpos[2]),
    }


_DERIVERS: Dict[str, Callable[[Any], Dict[str, float]]] = {
    "HalfCheetah-v5": _half_cheetah,
}


def _env_id(env: Any) -> Optional[str]:
    spec = getattr(env, "spec", None) or getattr(getattr(env, "unwrapped", None), "spec", None)
    return getattr(spec, "id", None)


def add_derived_info(env: Any, info: Dict[str, Any]) -> Dict[str, Any]:
    """Add derived keys for ``env`` to ``info`` in place (no-op for unsupported envs)."""
    derive = _DERIVERS.get(_env_id(env) or "")
    if derive is None or not isinstance(info, dict):
        return info
    try:
        info.update(derive(env))
    except Exception as e:  # never break a rollout over an optional metric
        logger.debug(f"Could not derive info for {_env_id(env)}: {e}")
    return info
