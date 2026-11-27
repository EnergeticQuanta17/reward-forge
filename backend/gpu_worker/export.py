"""Save Brax PPO params and export the deterministic policy as a numpy-inferable MLP."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional


def save_params(params, out_dir: str) -> Dict[str, str]:
    """``params.msgpack`` (flax serialization of the whole (normalizer, policy, value) tuple)."""
    import os
    import flax.serialization as fs
    import jax
    path = os.path.join(out_dir, "params.msgpack")
    with open(path, "wb") as f:
        f.write(fs.to_bytes(jax.device_get(params)))
    return {"params_msgpack": path}


def export_numpy_policy(params, policy_obs_key: Optional[str], path: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Write ``policy_numpy.npz``: obs_mean/obs_std + MLP kernels/biases of the policy network.

    Inference (see training/backends/numpy_policy.py): ``x = (obs - mean) / std``; hidden layers use swish;
    the last layer outputs ``2*action_size`` values and the deterministic action is ``tanh(out[:action_size])``.
    """
    import jax
    import numpy as np
    norm, policy_params = params[0], params[1]
    mean, std = norm.mean, norm.std
    if isinstance(mean, dict):
        key = policy_obs_key or "state"
        mean, std = mean[key], std[key]
    p = jax.device_get(policy_params)["params"]
    names = sorted(p, key=lambda n: int(n.rsplit("_", 1)[1]))
    arrays: Dict[str, Any] = {"obs_mean": np.asarray(mean, np.float32).reshape(-1),
                              "obs_std": np.asarray(std, np.float32).reshape(-1)}
    for i, n in enumerate(names):
        arrays[f"W{i}"] = np.asarray(p[n]["kernel"], np.float32)
        arrays[f"b{i}"] = np.asarray(p[n]["bias"], np.float32)
    action_size = arrays[f"b{len(names) - 1}"].shape[0] // 2
    full_meta = {**meta, "layers": len(names), "activation": "swish", "action_size": action_size,
                 "action": "tanh(out[:action_size])", "obs_norm": "(obs-mean)/std",
                 "policy_obs_key": policy_obs_key}
    arrays["meta_json"] = np.array(json.dumps(full_meta))
    np.savez(path, **arrays)
    return full_meta


def numpy_forward(npz_path: str, obs):
    """Reference numpy forward pass used for the exporter self-check (main-venv version: numpy_policy.py)."""
    import numpy as np
    z = np.load(npz_path)
    n = int(json.loads(str(z["meta_json"]))["layers"])
    x = (np.asarray(obs, np.float32) - z["obs_mean"]) / z["obs_std"]
    for i in range(n):
        x = x @ z[f"W{i}"] + z[f"b{i}"]
        if i < n - 1:
            x = x * (1.0 / (1.0 + np.exp(-x)))
    a = x.shape[-1] // 2
    return np.tanh(x[..., :a])


def load_params(path: str):
    """Inverse of ``save_params``: the (normalizer, policy, value) tuple for ``ppo.train(restore_params=...)``."""
    import flax.serialization as fs
    import jax
    import jax.numpy as jnp
    from brax.training.acme import running_statistics
    with open(path, "rb") as f:
        raw = fs.msgpack_restore(f.read())
    to_jnp = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    from brax.training import types as training_types
    norm = dict(raw["0"])
    count = norm.pop("count")
    if isinstance(count, dict):       # Brax keeps the sample count as two uint32 halves (UInt64)
        count = training_types.UInt64(hi=jnp.asarray(count["hi"]), lo=jnp.asarray(count["lo"]))
    else:
        count = jnp.asarray(count)
    return (running_statistics.RunningStatisticsState(count=count, **to_jnp(norm)), to_jnp(raw["1"]),
            to_jnp(raw["2"]))
