"""Deterministic evaluation on the GPU env: fixed seeds, fixed horizon, per-step qpos/qvel recording."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .funnel import exploit_stats, funnel_stats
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


def aggregate_fitness(values, aggregate: str) -> float:
    """Aggregate one episode's per-step fitness values; mirrors ``forge.fitness.compute_fitness``."""
    import numpy as np
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return 0.0
    if aggregate == "sum":
        return float(v.sum())
    if aggregate == "max":
        return float(v.max())
    if aggregate == "min":
        return float(v.min())
    if aggregate == "final":
        return float(v[-1])
    return float(v.mean())


def termination_fill_value(observed, fit_spec: Dict[str, Any]) -> float:
    """Per-step fitness assigned to every step after the episode terminated: the spec's optional
    ``termination_value``, else ``min(min observed per-step value in this episode, 0.0)`` so dying never pays."""
    import numpy as np
    tv = fit_spec.get("termination_value")
    if tv is not None:
        return float(tv)
    v = np.asarray(observed, np.float64)
    return float(min(float(v.min()) if v.size else 0.0, 0.0))


def aggregate_fitness_full_horizon(observed, horizon: int, terminated: bool, aggregate: str,
                                   fit_spec: Optional[Dict[str, Any]] = None) -> float:
    """Aggregate one episode over the FULL ``horizon``. ``observed`` = per-step values up to and including the
    terminating step; the remaining ``horizon - len(observed)`` steps take the termination fill value, so an early
    fall can no longer score like a survivor.

    mean / sum : over the padded horizon-length series.
    final      : the fill value if the episode terminated, else the last observed value.
    max / min  : over the OBSERVED steps only (padding with a value <= 0 would not change ``max`` of a series that is
                 positive, and would arbitrarily dominate ``min``); falling is therefore not penalised by these two,
                 prefer mean / sum / final for goals where survival matters.
    """
    import numpy as np
    v = np.asarray(observed, np.float64)
    fit_spec = fit_spec or {}
    if v.size == 0:
        return 0.0
    fill = termination_fill_value(v, fit_spec)
    n_pad = max(0, int(horizon) - int(v.size)) if terminated else 0
    if aggregate == "sum":
        return float(v.sum() + n_pad * fill)
    if aggregate == "max":
        return float(v.max())
    if aggregate == "min":
        return float(v.min())
    if aggregate == "final":
        return float(fill if terminated else v[-1])
    return float((v.sum() + n_pad * fill) / (v.size + n_pad))


# The graded progress rides along in the fitness rollout as a second term, too small to change the fitness value.
PROGRESS_WEIGHT = 1e-9


def run_fitness_eval(fitness_env, make_policy, params, seeds: List[int], horizon: int, policy_obs_key: Optional[str],
                     fit_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Contract fitness on the GPU env. ``fitness_env`` is the env with a reward injector in ``replace`` mode whose
    single term is the fitness expression, so ``reward`` is the per-step fitness value. Same seeds / horizon /
    deterministic policy as ``run_eval``. The fitness is evaluated over the FULL horizon: steps after termination
    take the termination fill value (see ``aggregate_fitness_full_horizon``), so ``mean`` / ``sum`` / ``final`` no
    longer reward falling early."""
    import numpy as np
    names = list(getattr(fitness_env, "reward_terms", ["fitness"]))
    ev = run_eval(fitness_env, make_policy, params, seeds, horizon, policy_obs_key, names)
    agg = fit_spec.get("aggregate", "mean")
    per_seed = []
    for i, seed in enumerate(seeds):
        n = max(1, int(ev["length"][i]))
        obs_vals = ev["reward"][:n, i]
        term = bool(ev["terminated"][i])
        per_seed.append({"seed": int(seed),
                         "fitness": round(aggregate_fitness_full_horizon(obs_vals, horizon, term, agg, fit_spec), 4),
                         "fitness_observed_only": round(aggregate_fitness(obs_vals, agg), 4),
                         "termination_fill": round(termination_fill_value(obs_vals, fit_spec), 4) if term else None,
                         "length": int(ev["length"][i]), "terminated": term})
    vals = [e["fitness"] for e in per_seed]
    progress = None
    if "progress" in names:    # mean over the full horizon, 0 after a fall; weight undone here
        progress = round(float(np.mean(ev["term_sums"]["progress"])) / PROGRESS_WEIGHT / horizon, 4)
    extra: Dict[str, Any] = {}
    n_ep = len(seeds)
    if any(n.startswith("ms_") for n in names):
        extra.update(funnel_stats(ev["term_sums"], fit_spec.get("milestones") or [], horizon, n_ep))
    if any(n.startswith("xc_") for n in names):
        extra["exploit_checks"] = exploit_stats(ev["term_sums"], fit_spec.get("exploit_checks") or [], n_ep)
    return {**extra, "progress_mean": progress, "per_step_expression": fit_spec["per_step_expression"], "aggregate": agg, "horizon": int(horizon),
            "protocol": "full_horizon_with_termination_fill", "episodes": per_seed,
            "mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
