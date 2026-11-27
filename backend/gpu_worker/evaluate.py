"""Deterministic evaluation on the GPU env: fixed seeds, fixed horizon, per-step qpos/qvel recording."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .reward import flat_policy_obs, get_data


def run_eval(env, make_policy, params, seeds: List[int], horizon: int, policy_obs_key: Optional[str],
             reward_terms: Optional[List[str]] = None, batched_env: bool = False) -> Dict[str, Any]:
    """Roll the deterministic policy for ``horizon`` steps in one env per seed (no auto-reset).

    Per-seed return = sum of rewards up to and including the terminating step. ``native`` is the env's own
    reward (``original_reward`` metric when a reward injector is active), ``shaped`` the reward trained on.
    Arrays are numpy; ``qpos``/``qvel`` have ``horizon + 1`` rows (row 0 = reset state); rows after a seed's
    ``length`` are post-termination and must be ignored (use ``length``).
    ``batched_env=True`` means ``env`` already maps over a batch (e.g. Playground's domain-randomisation wrapper,
    one randomised model per seed) instead of being a single env that gets ``jax.vmap``-ed here.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    reward_terms = reward_terms or []
    infer = make_policy(params, deterministic=True)
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds])
    k = len(seeds)
    state0 = jax.jit(env.reset if batched_env else jax.vmap(env.reset))(keys)
    vstep = env.step if batched_env else jax.vmap(env.step)

    def body(carry, key):
        state, alive, length, r_native, r_total, tsums = carry
        action, _ = infer(state.obs, key)
        obs_flat = jax.vmap(lambda o: flat_policy_obs(o, policy_obs_key))(state.obs)
        nstate = vstep(state, action)
        native = nstate.metrics.get("original_reward", nstate.reward)
        a = alive.astype(jnp.float32)
        r_native = r_native + a * native
        r_total = r_total + a * nstate.reward
        tsums = {n: tsums[n] + a * nstate.metrics[f"term/{n}"] for n in tsums}
        length = length + alive.astype(jnp.int32)
        done = nstate.done > 0
        data = get_data(nstate)
        out = {"qpos": data.qpos, "qvel": data.qvel, "xpos1": data.xpos[:, 1], "obs": obs_flat, "action": action,
               "reward": nstate.reward, "native": native, "alive": alive, "done": done}
        return (nstate, alive & ~done, length, r_native, r_total, tsums), out

    zero = jnp.zeros((k,), jnp.float32)
    carry0 = (state0, jnp.ones((k,), bool), jnp.zeros((k,), jnp.int32), zero, zero,
              {n: zero for n in reward_terms})
    step_keys = jax.random.split(jax.random.PRNGKey(0), horizon)
    final, traj = jax.jit(lambda c, ks: jax.lax.scan(body, c, ks))(carry0, step_keys)
    final = jax.device_get(final)
    traj = jax.device_get(traj)
    d0 = get_data(state0)
    _, alive_end, length, r_native, r_total, tsums = final
    qpos = np.concatenate([np.asarray(d0.qpos)[None], np.asarray(traj["qpos"])], axis=0)
    qvel = np.concatenate([np.asarray(d0.qvel)[None], np.asarray(traj["qvel"])], axis=0)
    xpos1 = np.concatenate([np.asarray(d0.xpos)[None, :, 1], np.asarray(traj["xpos1"])], axis=0)  # torso (body 1)
    return {
        "seeds": [int(s) for s in seeds], "horizon": int(horizon), "length": np.asarray(length),
        "terminated": ~np.asarray(alive_end), "return_native": np.asarray(r_native),
        "return_shaped": np.asarray(r_total), "term_sums": {n: np.asarray(v) for n, v in tsums.items()},
        "qpos": qpos.astype(np.float32), "qvel": qvel.astype(np.float32), "xpos1": xpos1.astype(np.float32),
        "obs": np.asarray(traj["obs"], np.float32), "action": np.asarray(traj["action"], np.float32),
        "reward": np.asarray(traj["reward"], np.float32), "native": np.asarray(traj["native"], np.float32),
    }


def summarize_eval(ev: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    eps = []
    for i, seed in enumerate(ev["seeds"]):
        eps.append({"seed": seed, "return_native": round(float(ev["return_native"][i]), 4),
                    "return_shaped": round(float(ev["return_shaped"][i]), 4), "length": int(ev["length"][i]),
                    "terminated": bool(ev["terminated"][i]),
                    "term_sums": {n: round(float(v[i]), 4) for n, v in ev["term_sums"].items()}})
    return {"horizon": ev["horizon"], "seeds": ev["seeds"], "episodes": eps,
            "mean_return_native": round(float(np.mean(ev["return_native"])), 4),
            "mean_return_shaped": round(float(np.mean(ev["return_shaped"])), 4),
            "std_return_native": round(float(np.std(ev["return_native"])), 4),
            "mean_length": round(float(np.mean(ev["length"])), 2),
            "termination_rate": round(float(np.mean(ev["terminated"])), 4)}
