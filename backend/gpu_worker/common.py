"""Process setup + the JSON-lines event protocol shared by the worker modules."""
from __future__ import annotations

import json
import os
import sys
import time

EVENT_PREFIX = "RLS_EVENT "


def configure_xla_env(require_gpu: bool = True) -> None:
    """Must run before ``import jax``."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
    os.environ.setdefault("MUJOCO_GL", "egl")
    if require_gpu and os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
        # an inherited cpu override must not silently turn a GPU job into a CPU job
        raise RuntimeError("JAX_PLATFORMS=cpu is set but the job requires a GPU (spec.require_gpu=true)")


_T0 = time.time()


def emit(event_type: str, **payload) -> None:
    """One event = one stdout line ``RLS_EVENT {json}``. Other stdout lines (library noise) are ignored."""
    payload = {"type": event_type, "t": round(time.time() - _T0, 3), **payload}
    sys.stdout.write(EVENT_PREFIX + json.dumps(payload, default=_default, allow_nan=False) + "\n")
    sys.stdout.flush()


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def finite(x, default=None):
    """JSON-safe float (``allow_nan=False`` is used for events)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return x if x == x and x not in (float("inf"), float("-inf")) else default


def install_brax_jax_shims() -> None:
    """brax 0.14.2 PPO calls ``jax.device_put_replicated``, removed in jax 0.12 (single-device stack shim)."""
    import jax
    import jax.numpy as jnp

    def _dpr(tree, devices):
        return jax.tree_util.tree_map(
            lambda v: jax.device_put(jnp.stack([jnp.asarray(v)] * len(devices)), devices[0]
                                     if len(devices) == 1 else None), tree)
    jax.device_put_replicated = _dpr
    _install_clip_shim()


def _install_clip_shim() -> None:
    """jax 0.12 removed the numpy-style ``a_min``/``a_max`` keywords of ``jnp.clip`` that some Playground envs
    (LeapCubeReorient, PandaRobotiqPushCube) still use; map them to ``min``/``max``."""
    import jax.numpy as jnp
    orig = jnp.clip
    if getattr(orig, "_rls_compat", False):
        return

    def clip(arr=None, /, *args, a_min=None, a_max=None, **kw):
        if a_min is not None:
            kw.setdefault("min", a_min)
        if a_max is not None:
            kw.setdefault("max", a_max)
        return orig(arr, *args, **kw)
    clip._rls_compat = True
    jnp.clip = clip


def versions() -> dict:
    import importlib.metadata as md
    out = {}
    for pkg in ("jax", "jaxlib", "jax-cuda13-plugin", "mujoco", "mujoco-mjx", "brax", "playground", "flax",
                "numpy"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def sanitize(obj):
    """Recursively replace non-finite floats by None and numpy scalars/arrays by Python values."""
    import math
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            obj = obj.item()
        elif isinstance(obj, np.ndarray):
            obj = obj.tolist()
    except Exception:
        pass
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj
