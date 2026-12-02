"""Reward injection for Brax/Playground envs.

``RewardInjector`` wraps an UNBATCHED env (it is applied before the training wrappers, which vmap it)
and replaces / augments the reward with compiled reward-expression terms, mirroring
``rewards.env_wrapper.CustomRewardWrapper`` semantics exactly:

    contribution_i = weight_i * term_i(obs, prev_obs, action, t, original_reward, state, info)
    custom         = sum_i contribution_i            (a term that errors / is non-finite contributes 0.0)
    custom        *= scale_factor                    (reward_spec["scale"], see below; applied before combining)
    reward         = custom                          if base_reward_mode == "replace"
                   = original_reward + custom        if base_reward_mode == "add"

Reward scale (``reward_spec["scale"]``): Playground locomotion/manipulation envs return
``clip(sum(weighted native terms) * ctrl_dt, 0, 1e4)`` (Go1 joystick: ctrl_dt = 0.02), i.e. per-second rates times
dt, and their PPO hyper-parameters are tuned for that magnitude. Brax envs (Hopper etc.) do NOT multiply by dt
(``forward_reward_weight * x_velocity + healthy_reward - ctrl_cost``). A raw LLM weighted sum is 20-50x larger than the
Playground native reward. ``scale``:
    "dt"   : custom *= env ctrl dt (both add and replace mode)
    "none" : custom unchanged (legacy behaviour)
    "auto" : "dt" on Playground envs, "none" on Brax envs (default when the key is absent)
``term/<name>`` metrics and ``custom_reward`` report the SCALED contributions (what the optimiser sees);
``scale_factor`` is recorded in the injector (``.scale_factor``). The Playground clip to >= 0 is NOT applied.

Expression context (same names as the interpreter):
    obs / prev_obs : flat policy observation (dict observations use ``policy_obs_key``)
    action         : action vector
    t              : 1-based step index within the episode (matches ``CustomRewardWrapper.step_count``)
    original_reward: the env's own reward for this step
    state          : named variables from the ``mjx`` schema extractor
    info           : the env's step metrics (e.g. Brax ``x_velocity``)

Per-term contributions and the env's own reward are exposed as step metrics
(``term/<name>``, ``custom_reward``, ``original_reward``); Brax's EpisodeWrapper sums them per episode.
Precision: terms are compiled and evaluated in float32 (JAX default) for training speed; the
canonical fitness evaluation stays on the reference (float64 interpreter) path. compile_jax agrees with
the interpreter to ~1e-4 in float32.

When no terms are given the env is NOT wrapped: the baseline arm trains on the env's default reward.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_") or "term"


def get_data(state):
    """MJX ``Data`` of an env state: Brax uses ``pipeline_state``, Playground uses ``data``."""
    return state.pipeline_state if hasattr(state, "pipeline_state") else state.data


def flat_policy_obs(obs, policy_obs_key: Optional[str]):
    import jax.numpy as jnp
    if isinstance(obs, dict):
        obs = obs[policy_obs_key or "state"]
    return jnp.asarray(obs, dtype=jnp.float32).reshape(-1)


def make_reward_injector(env, *, env_id: str, mj_model, dt: float, reward_spec: Dict[str, Any],
                         policy_obs_key: Optional[str] = None):
    """Wrap ``env`` with the reward in ``reward_spec`` = {mode, terms:[{name, expression, weight}]}."""
    import jax.numpy as jnp
    from brax.envs.base import Wrapper
    from rewards.compile_jax import compile_jax
    from rewards.state_schema import get_schema
    from rewards.state_schema_mjx import build_extractor

    schema = get_schema(env_id, "mjx")
    if schema is None:
        raise ValueError(f"{env_id} has no mjx state schema; reward expressions can only use obs[i]/action[i]/t/"
                         "original_reward there. Register one in rewards/state_schema_mjx.py.")
    scale = reward_spec.get("scale", "auto")
    if scale not in ("dt", "none", "auto"):
        raise ValueError(f"reward.scale must be 'dt', 'none' or 'auto', got {scale!r}")
    if scale == "auto":
        from .envs import parse_env_id
        scale = "dt" if parse_env_id(env_id)[0] == "playground" else "none"
    scale_factor = float(dt) if scale == "dt" else 1.0
    mode = reward_spec.get("mode", "add")
    if mode not in ("add", "replace"):
        raise ValueError(f"reward.mode must be 'add' or 'replace', got {mode!r}")
    terms: List[Dict[str, Any]] = []
    seen = set()
    for i, t in enumerate(reward_spec.get("terms", [])):
        name = _sanitize(t.get("name") or f"term{i}")
        while name in seen:
            name += "_"
        seen.add(name)
        terms.append({"name": name, "weight": float(t.get("weight", 1.0)), "expression": t["expression"],
                      "fn": compile_jax(t["expression"], schema=schema, dtype=jnp.float32)})
    if not terms:
        raise ValueError("reward spec has no terms")
    extractor = build_extractor(env_id, mj_model)
    zeros = {"custom_reward": 0.0, "original_reward": 0.0, **{f"term/{t['name']}": 0.0 for t in terms}}

    class RewardInjector(Wrapper):
        reward_terms = [t["name"] for t in terms]
        reward_scale = scale

        def reset(self, rng):
            state = self.env.reset(rng)
            obs = flat_policy_obs(state.obs, policy_obs_key)
            info = dict(state.info)
            info["_rs_prev_obs"] = obs
            info["_rs_t"] = jnp.zeros((), jnp.float32)
            metrics = dict(state.metrics)
            metrics.update({k: jnp.zeros((), jnp.float32) for k in zeros})
            return state.replace(info=info, metrics=metrics)

        def step(self, state, action):
            prev_data = get_data(state)
            prev_obs_stored = state.info["_rs_prev_obs"]
            if "steps" in state.info:           # the Episode/AutoReset wrappers keep the true step count
                t_prev = jnp.asarray(state.info["steps"], jnp.float32)
            else:
                t_prev = jnp.where(jnp.asarray(state.done) > 0, 0.0, state.info["_rs_t"])
            cur_obs = flat_policy_obs(state.obs, policy_obs_key)
            prev_obs = jnp.where(t_prev == 0, cur_obs, prev_obs_stored)
            nstate = self.env.step(state, action)
            data = get_data(nstate)
            obs = flat_policy_obs(nstate.obs, policy_obs_key)
            t = t_prev + 1.0
            original = jnp.asarray(nstate.reward, jnp.float32)
            ctx = {"obs": obs, "prev_obs": prev_obs, "action": jnp.asarray(action, jnp.float32).reshape(-1),
                   "t": t, "original_reward": original,
                   "info": {k: jnp.asarray(v, jnp.float32) for k, v in nstate.metrics.items()
                            if jnp.ndim(v) == 0},
                   "state": extractor(data, prev_data, nstate.info, dt)}
            custom = jnp.zeros((), jnp.float32)
            metrics = dict(nstate.metrics)
            for term in terms:
                c = term["weight"] * term["fn"](ctx)
                c = jnp.where(jnp.isfinite(c), c, 0.0) * scale_factor
                custom = custom + c
                metrics[f"term/{term['name']}"] = c
            total = custom if mode == "replace" else original + custom
            metrics["custom_reward"] = custom
            metrics["original_reward"] = original
            info = dict(nstate.info)
            info["_rs_prev_obs"] = obs
            info["_rs_t"] = t
            return nstate.replace(reward=total, metrics=metrics, info=info)

    inj = RewardInjector(env)
    inj.scale_factor = scale_factor
    return inj
