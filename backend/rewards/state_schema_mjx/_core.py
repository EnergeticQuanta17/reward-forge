"""Shared plumbing for the mjx state schemas: ``V``, the spec registry and model-lookup / quaternion helpers.

Everything here is import-cheap (no JAX / MuJoCo at import time). Extractors import ``jax.numpy`` and
``mujoco`` lazily, inside the factory functions that run in the JAX worker.

An extractor has the signature ``f(data, prev_data=None, info=None, dt=None) -> {name: array}``. It is
traced inside ``jit``/``vmap`` (see ``gpu_worker/reward.py``) so it must be pure ``jnp``; every model id
(body / site / sensor / joint address) is resolved ONCE in the factory from the ``MjModel``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..state_schema import StateVar

MJX = "mjx"


def V(name: str, n: Optional[int], units: str, desc: str) -> StateVar:
    """Scalar (``n`` is None) or vector variable."""
    return StateVar(name, () if n is None else (n,), units, desc, source=None)


@dataclass
class Spec:
    env_id: str
    variables: List[StateVar]
    notes: str
    factory: Callable[[Any], Callable[..., Dict[str, Any]]]   # mj_model -> extractor


SPECS: Dict[str, Spec] = {}


def define(env_id: str, variables: List[StateVar], notes: str, factory) -> None:
    if env_id in SPECS:
        raise ValueError(f"duplicate mjx schema for {env_id}")
    names = [v.name for v in variables]
    if len(set(names)) != len(names):
        raise ValueError(f"{env_id}: duplicate variable names in {names}")
    SPECS[env_id] = Spec(env_id, list(variables), notes, factory)


# ---------------------------------------------------------------------------- model lookups (build time)
def _kind(name: str):
    import mujoco
    return getattr(mujoco.mjtObj, "mjOBJ_" + name.upper())


def obj_id(m, kind: str, name: str) -> int:
    import mujoco
    i = mujoco.mj_name2id(m, _kind(kind), name)
    if i < 0:
        raise KeyError(f"{kind} {name!r} not found in the MuJoCo model")
    return int(i)


def obj_ids(m, kind: str, names) -> List[int]:
    return [obj_id(m, kind, n) for n in names]


def sensor_slice(m, name: str) -> Tuple[int, int]:
    """(adr, dim) of a named sensor in ``data.sensordata``."""
    i = obj_id(m, "sensor", name)
    return int(m.sensor_adr[i]), int(m.sensor_dim[i])


def sensor_names(m) -> List[str]:
    import mujoco
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i) or "" for i in range(m.nsensor)]


def joint_names(m) -> List[Optional[str]]:
    import mujoco
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]


def qpos_adr(m, joint: str) -> int:
    return int(m.jnt_qposadr[obj_id(m, "joint", joint)])


def dof_adr(m, joint: str) -> int:
    return int(m.jnt_dofadr[obj_id(m, "joint", joint)])


def free_joint_adr(m, body: str) -> Tuple[int, int]:
    """(qpos address, dof address) of the free joint of ``body``."""
    import mujoco
    b = obj_id(m, "body", body)
    j = int(m.body_jntadr[b])
    if j < 0 or int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError(f"body {body!r} has no free joint")
    return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])


def mocap_id(m, body: str) -> int:
    mid = int(m.body_mocapid[obj_id(m, "body", body)])
    if mid < 0:
        raise ValueError(f"body {body!r} is not a mocap body")
    return mid


# ---------------------------------------------------------------------------- quaternion math (jnp; [w, x, y, z])
def quat_up_z(q):
    """World-up component of the body z axis (1 = upright)."""
    return 1.0 - 2.0 * (q[..., 1] ** 2 + q[..., 2] ** 2)


def rot_inv(q, v):
    """Express world-frame vector ``v`` in the frame of quaternion ``q`` (R(q)^T v)."""
    import jax.numpy as jnp
    w, x, y, z = q[0], q[1], q[2], q[3]
    qv = jnp.array([-x, -y, -z])
    t = 2.0 * jnp.cross(qv, v)
    return v + w * t + jnp.cross(qv, t)


def rot(q, v):
    """Rotate body-frame vector ``v`` into the world frame (R(q) v)."""
    import jax.numpy as jnp
    w, x, y, z = q[0], q[1], q[2], q[3]
    qv = jnp.array([x, y, z])
    t = 2.0 * jnp.cross(qv, v)
    return v + w * t + jnp.cross(qv, t)


def quat_yaw(q):
    """Heading angle (rotation of the body x axis about world z), rad, counter-clockwise from above."""
    import jax.numpy as jnp
    return jnp.arctan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))


def quat_angle(q1, q2):
    """Smallest rotation angle (rad, 0..pi) between two unit quaternions."""
    import jax.numpy as jnp
    d = jnp.abs(jnp.sum(q1 * q2))
    return 2.0 * jnp.arccos(jnp.clip(d, 0.0, 1.0))


def f32(x):
    import jax.numpy as jnp
    return jnp.asarray(x, jnp.float32)


def any_positive(vals):
    """1.0 if any of the (scalar) values is > 0 else 0.0."""
    import jax.numpy as jnp
    return jnp.max(jnp.stack([jnp.asarray(v, jnp.float32).reshape(()) for v in vals]) > 0).astype(jnp.float32)
