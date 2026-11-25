"""CPU dry run of candidate reward terms on a GPU-catalog env (forge validation without touching the GPU).

Usage (inside backend/venv-jax, JAX_PLATFORMS=cpu):  python -m gpu_worker.dryrun <spec.json>
Spec: {"env_id", "reward": {"mode", "terms": [...]}, "episodes": 2, "steps": 60, "seed": 100}
Prints one ``RLS_EVENT {"type": "dryrun", ...}`` line: per-term errors/warnings, random-policy native return.
Random actions are uniform in [-1, 1] (the action range of every Brax/Playground env in the catalog).
"""
from __future__ import annotations

import json
import os
import sys
import traceback

from .common import emit, install_brax_jax_shims


def run(spec):
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import numpy as np
    install_brax_jax_shims()
    from . import envs as E
    from .reward import make_reward_injector
    env_id = spec["env_id"]
    cfg = E.default_ppo(env_id)
    obs_key = (cfg.get("network_kwargs") or {}).get("policy_obs_key")
    env, mj_model, dt, _, _ = E.load_base_env(env_id)
    reward = spec.get("reward")
    names = []
    if reward and reward.get("terms"):
        env = make_reward_injector(env, env_id=env_id, mj_model=mj_model, dt=dt, reward_spec=reward,
                                   policy_obs_key=obs_key)
        names = list(env.reward_terms)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    n_act = env.action_size
    eps, steps = int(spec.get("episodes", 2)), int(spec.get("steps", 60))
    errors, warnings = [], []
    term_vals = {n: [] for n in names}
    native_returns, lengths = [], []
    nonfinite = {n: 0 for n in names}
    total = 0
    for ep in range(eps):
        key = jax.random.PRNGKey(int(spec.get("seed", 100)) + ep)
        state = reset(key)
        ret, n = 0.0, 0
        for _ in range(steps):
            key, sub = jax.random.split(key)
            action = jax.random.uniform(sub, (n_act,), minval=-1.0, maxval=1.0)
            state = step(state, action)
            total += 1
            n += 1
            ret += float(state.metrics.get("original_reward", state.reward))
            for nm in names:
                v = float(state.metrics[f"term/{nm}"])
                if np.isfinite(v):
                    term_vals[nm].append(v)
                else:
                    nonfinite[nm] += 1
            if float(state.done) > 0:
                break
        native_returns.append(ret)
        lengths.append(n)
    for nm in names:
        vals = term_vals[nm]
        if total and nonfinite[nm] / total > 0.01:
            errors.append(f"Term '{nm}' was non-finite on {nonfinite[nm]}/{total} steps (>1% error rate)")
        if vals and max(abs(v) for v in vals) > 1e4:
            errors.append(f"Scale explosion: term '{nm}' reached |{max(abs(v) for v in vals):.1f}| > 10,000 per step")
        if vals and all(v == 0.0 for v in vals):
            warnings.append(f"Term '{nm}' was 0.0 on every random-action dry-run step: fine for a guard or "
                            "penalty that fires on rare states, otherwise it may be a dead term")
    emit("dryrun", errors=errors, warnings=warnings, random_native_return=float(np.mean(native_returns)),
         lengths=lengths, steps=total, term_names=names)


def main(argv):
    spec = json.load(open(argv[0]))
    try:
        run(spec)
        return 0
    except BaseException as e:  # noqa: BLE001
        sys.stderr.write(traceback.format_exc())
        emit("dryrun", errors=[f"{type(e).__name__}: {str(e)[:500]}"], warnings=[], random_native_return=None,
             lengths=[], steps=0, term_names=[])
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
