"""Domain randomisation for Playground locomotion envs + the robustness evaluation (JAX worker side).

Training: ``make_randomizer`` returns a function with the signature Brax PPO / Playground's
``wrap_for_brax_training`` expect (``fn(mjx_model, rng) -> (batched_model, in_axes)``). It follows the exact
pattern of Playground's own ``locomotion/*/randomize.py`` but randomises ONLY the fields the contract asks for,
with the contract's ranges (Playground's hard-coded ranges are not applied):

* ``friction``    floor sliding friction ~ U(lo, hi) per env (G1: contact-pair friction, the others: floor geom 0),
* ``mass_scale``  every link's mass * U(lo, hi) per env,
* ``push``        not a model field: applied through the env's ``push_config`` (see ``push_overrides``).

Robustness evaluation: the trained policy is rolled deterministically on the same fixed seeds / horizon as the
main evaluation under a fixed list of scenarios (the extremes of the trained ranges, a strong push, and their
combination), and the result is returned with the exact parameters, clearly labelled.
"""
from __future__ import annotations

import functools
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

PAIR_FRICTION = ("G1JoystickFlatTerrain", "G1JoystickRoughTerrain")
ROBUSTNESS_LABEL = ("Robustness evaluation: the deterministic final policy re-evaluated on the same fixed seeds and "
                    "horizon under fixed perturbations at the extremes of the trained randomisation ranges "
                    "(not a held-out distribution; nominal = the env's default dynamics)")


def check_supported(env_id: str, dr: Optional[Dict[str, Any]]) -> None:
    """Raise ValueError with a clear message when ``dr`` asks for something ``env_id`` cannot do."""
    from forge.domain_randomization import validate_domain_randomization
    errs = validate_domain_randomization(dr or {}, env_id)
    if errs:
        raise ValueError("; ".join(errs))


def push_overrides(dr: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """``config_overrides`` fragment for the contract's push perturbation ({} when none)."""
    push = (dr or {}).get("push")
    if not push:
        return {}
    return {"push_config": {"enable": True, "magnitude_range": [float(x) for x in push["magnitude_range"]],
                            "interval_range": [float(x) for x in push.get("interval_range_s") or [5.0, 10.0]]}}


def merge_overrides(base: Optional[Dict[str, Any]], extra: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    out = {**(base or {})}
    for k, v in extra.items():
        out[k] = {**(out.get(k) or {}), **v} if isinstance(v, dict) else v
    return out or None


def make_randomizer(env_name: str, friction: Optional[List[float]] = None,
                    mass_scale: Optional[List[float]] = None) -> Optional[Callable]:
    """Parametric version of Playground's ``domain_randomize``; None when neither field is requested."""
    if friction is None and mass_scale is None:
        return None
    import jax

    def randomize(model, rng):
        @jax.vmap
        def sample(rng):
            out = {}
            if friction is not None:
                rng, key = jax.random.split(rng)
                f = jax.random.uniform(key, minval=friction[0], maxval=friction[1])
                if env_name in PAIR_FRICTION:
                    out["pair_friction"] = model.pair_friction.at[0:2, 0:2].set(f)
                else:
                    out["geom_friction"] = model.geom_friction.at[0, 0].set(f)
            if mass_scale is not None:
                rng, key = jax.random.split(rng)
                scale = jax.random.uniform(key, shape=(model.nbody,), minval=mass_scale[0], maxval=mass_scale[1])
                out["body_mass"] = model.body_mass * scale
            return out

        fields = sample(rng)
        in_axes = jax.tree_util.tree_map(lambda x: None, model)
        in_axes = in_axes.tree_replace({k: 0 for k in fields})
        return model.tree_replace(fields), in_axes

    return randomize


def training_randomizer(env_name: str, dr: Optional[Dict[str, Any]]) -> Optional[Callable]:
    return make_randomizer(env_name, (dr or {}).get("friction"), (dr or {}).get("mass_scale"))


def scenarios(dr: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fixed perturbation scenarios derived from the contract's ranges (extremes of what was trained on)."""
    out: List[Dict[str, Any]] = []
    fr, ms, push = dr.get("friction"), dr.get("mass_scale"), dr.get("push")
    strong_push = None
    if push:
        strong_push = {"magnitude": float(push["magnitude_range"][1]),
                       "interval_s": float((push.get("interval_range_s") or [5.0, 10.0])[0])}
    if fr:
        out += [{"name": "friction_low", "params": {"friction": float(fr[0])}},
                {"name": "friction_high", "params": {"friction": float(fr[1])}}]
    if ms:
        out += [{"name": "mass_low", "params": {"mass_scale": float(ms[0])}},
                {"name": "mass_high", "params": {"mass_scale": float(ms[1])}}]
    if strong_push:
        out.append({"name": "push_strong", "params": {"push": strong_push}})
    kinds = sum(x is not None and x != {} for x in (fr, ms, push))
    if kinds >= 2:
        p: Dict[str, Any] = {}
        if fr:
            p["friction"] = float(fr[0])
        if ms:
            p["mass_scale"] = float(ms[1])
        if strong_push:
            p["push"] = strong_push
        out.append({"name": "combined_worst", "params": p})
    return out


def _scenario_env(build_env: Callable, params: Dict[str, Any], env_name: str, n_envs: int):
    """Env (batched; reset/step take a batch) realising one scenario with fixed parameters."""
    import jax
    push = params.get("push")
    extra = {"push_config": {"enable": True, "magnitude_range": [push["magnitude"], push["magnitude"]],
                             "interval_range": [push["interval_s"], push["interval_s"]]}} if push else {}
    env, mj_model, dt = build_env(extra)
    fr, ms = params.get("friction"), params.get("mass_scale")
    rand = make_randomizer(env_name, [fr, fr] if fr is not None else None, [ms, ms] if ms is not None else None)
    if rand is None:
        return env, True, mj_model, dt
    from mujoco_playground._src.wrapper import BraxDomainRandomizationVmapWrapper
    rng = jax.random.split(jax.random.PRNGKey(0), n_envs)
    return BraxDomainRandomizationVmapWrapper(env, functools.partial(rand, rng=rng)), False, mj_model, dt


def run_robustness(*, env_id: str, dr: Dict[str, Any], build_env: Callable, make_policy, params, seeds: List[int],
                   horizon: int, policy_obs_key: Optional[str], reward_terms: List[str],
                   nominal_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate ``params`` under every scenario. ``build_env(extra_config_overrides)`` -> (env, mj_model, dt) must
    return a fresh unbatched env (with the reward injector, if any). ``nominal_summary`` is the main evaluation's
    ``summarize_eval`` result (same seeds/horizon), reused as the reference."""
    from .evaluate import run_eval, summarize_eval
    from .envs import parse_env_id
    env_name = parse_env_id(env_id)[1]
    t0 = time.time()
    rows: List[Dict[str, Any]] = [{
        "name": "nominal", "params": {}, "mean_return_native": nominal_summary["mean_return_native"],
        "std_return_native": nominal_summary["std_return_native"], "mean_length": nominal_summary["mean_length"],
        "termination_rate": nominal_summary["termination_rate"], "delta_vs_nominal": 0.0}]
    for sc in scenarios(dr):
        env, per_env_vmap, _, _ = _scenario_env(build_env, sc["params"], env_name, len(seeds))
        ev = run_eval(env, make_policy, params, seeds, horizon, policy_obs_key, reward_terms, batched_env=not per_env_vmap)
        s = summarize_eval(ev)
        rows.append({"name": sc["name"], "params": sc["params"], "mean_return_native": s["mean_return_native"],
                     "std_return_native": s["std_return_native"], "mean_length": s["mean_length"],
                     "termination_rate": s["termination_rate"],
                     "delta_vs_nominal": round(s["mean_return_native"] - nominal_summary["mean_return_native"], 4)})
    perturbed = [r for r in rows if r["name"] != "nominal"]
    worst = min(perturbed, key=lambda r: r["mean_return_native"]) if perturbed else None
    nominal = nominal_summary["mean_return_native"]
    return {"label": ROBUSTNESS_LABEL, "dr_config": dr,
            "protocol": {"seeds": list(seeds), "horizon": int(horizon), "deterministic": True},
            "scenarios": rows,
            "worst_case": worst["name"] if worst else None,
            "worst_case_return": worst["mean_return_native"] if worst else None,
            "nominal_return": nominal,
            "retained_fraction": round(worst["mean_return_native"] / nominal, 4) if worst and nominal > 0 else None,
            "wall_clock_s": round(time.time() - t0, 2)}
