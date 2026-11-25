"""Numpy inference for policies exported by the JAX worker (``policy_numpy.npz``), usable in the main venv.

``NumpyMLPPolicy.predict`` mimics SB3's ``model.predict(obs, deterministic=True)`` so
``policy_loop.evaluator.evaluate_generic`` can roll a GPU-trained policy out in the Gymnasium v5 twin.

``check_obs_parity`` decides whether that is legitimate: it replays recorded MJX states (qpos, qvel) into
the Gymnasium env and compares the Gymnasium observation with the observation the policy actually saw on
the GPU. Only if they agree is the twin evaluation reported; otherwise the report says why it is unavailable
(never an invented number).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

import numpy as np


class NumpyMLPPolicy:
    def __init__(self, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]):
        self.meta = meta
        self.mean = arrays["obs_mean"].astype(np.float64)
        self.std = arrays["obs_std"].astype(np.float64)
        n = int(meta["layers"])
        self.weights = [arrays[f"W{i}"].astype(np.float64) for i in range(n)]
        self.biases = [arrays[f"b{i}"].astype(np.float64) for i in range(n)]
        self.action_size = int(meta["action_size"])
        # Gymnasium obs -> Brax obs offset for twin evaluation (e.g. Hopper torso height: Gymnasium is absolute)
        self.shift = np.zeros_like(self.mean)
        for k, v in (meta.get("gym_obs_shift") or {}).items():
            self.shift[int(k)] = float(v)

    @classmethod
    def load(cls, path) -> "NumpyMLPPolicy":
        z = np.load(str(path), allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        return cls({k: z[k] for k in z.files if k != "meta_json"}, meta)

    @property
    def obs_size(self) -> int:
        return int(self.mean.shape[0])

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = True
                ) -> Tuple[np.ndarray, Optional[Any]]:
        if not deterministic:
            raise NotImplementedError("Only the deterministic (mode) action is exported")
        x = (np.asarray(observation, dtype=np.float64) - self.shift - self.mean) / self.std
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < last:
                x = x * (1.0 / (1.0 + np.exp(-x)))  # swish
        return np.tanh(x[..., :self.action_size]).astype(np.float32), None


# Gymnasium kwargs that make the v5 observation layout match the Brax env of the same robot.
TWIN_ENV_KWARGS: Dict[str, Dict[str, Any]] = {
    "Ant-v5": {"include_cfrc_ext_in_observation": False},
    "Humanoid-v5": {"include_cfrc_ext_in_observation": False},
    "HumanoidStandup-v5": {"include_cfrc_ext_in_observation": False},
}


def check_obs_parity(trace_path, gym_env_id: str, env_kwargs: Optional[Dict[str, Any]] = None,
                     n_states: int = 60, tol: float = 1e-2) -> Dict[str, Any]:
    """Compare Gymnasium observations at recorded MJX states with the observations the policy saw.

    Tolerance 1e-2: Brax's mjx pipeline reports body positions (``xpos``, used e.g. for the Hopper torso height in
    the observation) from before the last physics substep, so even identical models differ by about velocity * 2 ms
    (1.6e-3 to 5.3e-3 measured on Hopper). Anything larger (other layout, other model) fails and disables the twin evaluation.
    """
    import gymnasium as gym
    tr = np.load(str(trace_path), allow_pickle=False)
    qpos, qvel, obs = tr["qpos"], tr["qvel"], tr["obs"]          # [T+1,K,nq], [T+1,K,nv], [T,K,D]
    length = int(tr["length"][0])
    from rewards.state_schema_mjx import TWIN_OBS_SHIFT, TWIN_QPOS_OFFSET
    kwargs = TWIN_ENV_KWARGS.get(gym_env_id, {}) if env_kwargs is None else env_kwargs
    qoff = np.zeros(qpos.shape[-1])
    for k, v in TWIN_QPOS_OFFSET.get(gym_env_id, {}).items():
        qoff[int(k)] = v
    oshift = np.zeros(obs.shape[-1])
    for k, v in TWIN_OBS_SHIFT.get(gym_env_id, {}).items():
        oshift[int(k)] = v
    out: Dict[str, Any] = {"gym_env_id": gym_env_id, "env_kwargs": kwargs, "tolerance": tol}
    try:
        env = gym.make(gym_env_id, **kwargs)
    except Exception as e:  # noqa: BLE001
        return {**out, "ok": False, "reason": f"cannot create {gym_env_id}: {type(e).__name__}: {e}"}
    try:
        env.reset(seed=0)
        u = env.unwrapped
        if qpos.shape[-1] != u.model.nq or qvel.shape[-1] != u.model.nv:
            return {**out, "ok": False,
                    "reason": f"model size mismatch: MJX nq/nv={qpos.shape[-1]}/{qvel.shape[-1]}, "
                              f"Gymnasium nq/nv={u.model.nq}/{u.model.nv}"}
        n = max(1, min(n_states, length, obs.shape[0]))
        idx = np.unique(np.linspace(0, max(0, min(length, obs.shape[0]) - 1), n).astype(int))
        probe = np.asarray(u._get_obs())
        if probe.shape[-1] != obs.shape[-1]:
            return {**out, "ok": False,
                    "reason": f"observation size mismatch: policy saw {obs.shape[-1]} dims on MJX, "
                              f"{gym_env_id} produces {probe.shape[-1]}"}
        worst = worst_x = 0.0
        for t in idx:
            u.set_state(qpos[t, 0].astype(np.float64) + qoff, qvel[t, 0].astype(np.float64))
            diff = float(np.max(np.abs(np.asarray(u._get_obs()) - oshift - obs[t, 0])))
            worst = max(worst, diff)
            if "xpos1" in tr.files:
                worst_x = max(worst_x, float(np.max(np.abs(u.data.xpos[1] - tr["xpos1"][t, 0]))))
        ok = worst <= tol and worst_x <= tol
        why = None
        if worst > tol:
            why = f"observation mismatch: max |gym - mjx| = {worst:.4g} > {tol}"
        elif worst_x > tol:
            why = f"torso position mismatch for the same qpos: max |gym - mjx| = {worst_x:.4g} > {tol}"
        return {**out, "ok": ok, "max_abs_diff": worst, "max_abs_torso_xpos_diff": worst_x,
                "states_checked": int(len(idx)), "qpos_offset": TWIN_QPOS_OFFSET.get(gym_env_id, {}),
                "obs_shift": TWIN_OBS_SHIFT.get(gym_env_id, {}), "reason": why}
    finally:
        env.close()
