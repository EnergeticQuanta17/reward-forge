"""Named state schemas for the GPU (``mjx``) backend: Brax/MJX and MuJoCo Playground envs.

Same idea as the Gymnasium schemas in ``state_schema.py`` (reward expressions read
``state["torso_z"]`` instead of ``obs[i]``) but the variables are resolved from the simulator
state (MJX ``Data``: ``qpos``/``qvel``/``xpos``/``sensordata``/``info`` ...) instead of the observation vector, so they
work for envs whose observation is a dict or has hundreds of dimensions.

Importing this package is cheap and needs neither JAX nor MuJoCo; the extractors import
``jax.numpy`` / ``mujoco`` lazily and only run inside the JAX worker (``backend/gpu_worker``).

Env ids are the app-level catalog ids: ``Brax-Hopper`` ... and ``Playground-<RegistryName>``. Every one of the
64 GPU envs (10 Brax + 54 MuJoCo Playground 0.2.0) has a schema:

* ``_classic``      Brax Tier A, dm_control cheetah / walker / humanoid
* ``legged``        all locomotion robots (Go1, Spot, Barkour, G1, H1, T1, Op3, Berkeley, Apollo) via one family builder
* ``dm_control``    the remaining dm_control tasks
* ``manipulation``  Panda, Aloha, Leap and Aero hands

Variable names mirror the Gymnasium schemas (``torso_z``, ``forward_vel``, ``joint_pos`` ...) where the quantity is the
same, so one reward text means the same thing on both backends of a robot.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from ..state_schema import StateSchema, register_schema
from . import _classic, dm_control, legged, manipulation  # noqa: F401  (register the specs)
from ._classic import BRAX_ENVS, GYM_TWINS, TWIN_OBS_SHIFT, TWIN_QPOS_OFFSET  # noqa: F401
from ._core import MJX, SPECS, V  # noqa: F401

# Envs that have a schema: used by the catalog ("forge": true).
SCHEMA_ENV_IDS = sorted(SPECS)

_REGISTERED: Dict[str, StateSchema] = {
    eid: register_schema(StateSchema(eid, MJX, {v.name: v for v in spec.variables}, spec.notes))
    for eid, spec in SPECS.items()
}


def mjx_schema(env_id: str) -> Optional[StateSchema]:
    return _REGISTERED.get(env_id)


def build_extractor(env_id: str, mj_model) -> Callable[..., Dict[str, Any]]:
    """Return ``f(data, prev_data=None, info=None, dt=None) -> {name: array}`` for ``env_id``.

    ``data``/``prev_data`` are MJX ``Data`` (or Brax's mjx pipeline state); ``info`` is the env's ``state.info`` dict.
    Model-dependent ids (bodies, sites, sensors, joint addresses) are resolved once, here, from ``mj_model``.
    The returned function is pure ``jnp`` and safe under ``jit`` / ``vmap``.
    """
    spec = SPECS.get(env_id)
    if spec is None:
        raise KeyError(f"No mjx state extractor for {env_id!r}; schema envs: {SCHEMA_ENV_IDS}")
    return spec.factory(mj_model)
