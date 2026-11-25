"""Env factory + default PPO hyperparameters for the JAX worker.

* Brax Tier A envs (``Brax-Hopper`` ...): ``brax.envs.get_environment(name, backend="mjx")``.
* Any MuJoCo Playground 0.2.0 registry env (``Playground-<Name>``): ``mujoco_playground.registry``.

PPO defaults:
* Playground envs use Playground's own tuned ``brax_ppo_config`` (locomotion / dm_control_suite /
  manipulation) as published in ``mujoco_playground.config``.
* Brax Tier A envs use the values from the Brax training tutorial colab, reproduced from memory
  (they have NOT been re-verified against the colab); treat them as reasonable defaults, not tuned results.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any, Dict, Optional, Tuple

BRAX_NAMES = {"Brax-Hopper": "hopper", "Brax-HalfCheetah": "halfcheetah", "Brax-Walker2d": "walker2d",
              "Brax-Ant": "ant", "Brax-Humanoid": "humanoid", "Brax-HumanoidStandup": "humanoidstandup"}

# Brax tutorial PPO params (from memory; see module docstring).
BRAX_PPO = {
    "hopper": dict(num_timesteps=6_553_600, reward_scaling=30, unroll_length=5, num_minibatches=32,
                   num_updates_per_batch=4, discounting=0.997, learning_rate=3e-4, entropy_cost=1e-3,
                   num_envs=4096, batch_size=2048),
    "halfcheetah": dict(num_timesteps=50_000_000, reward_scaling=1, unroll_length=20, num_minibatches=32,
                        num_updates_per_batch=8, discounting=0.95, learning_rate=3e-4, entropy_cost=1e-3,
                        num_envs=2048, batch_size=512),
    "walker2d": dict(num_timesteps=50_000_000, reward_scaling=5, unroll_length=30, num_minibatches=32,
                     num_updates_per_batch=16, discounting=0.997, learning_rate=6e-4, entropy_cost=1e-3,
                     num_envs=2048, batch_size=1024),
    "ant": dict(num_timesteps=50_000_000, reward_scaling=10, unroll_length=5, num_minibatches=32,
                num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-2,
                num_envs=4096, batch_size=2048),
    "humanoid": dict(num_timesteps=50_000_000, reward_scaling=0.1, unroll_length=10, num_minibatches=32,
                     num_updates_per_batch=8, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-3,
                     num_envs=2048, batch_size=1024),
    "humanoidstandup": dict(num_timesteps=100_000_000, reward_scaling=0.1, unroll_length=15, num_minibatches=32,
                            num_updates_per_batch=8, discounting=0.97, learning_rate=6e-4, entropy_cost=1e-2,
                            num_envs=2048, batch_size=1024),
}
BRAX_COMMON = dict(num_evals=10, episode_length=1000, normalize_observations=True, action_repeat=1)


def parse_env_id(env_id: str) -> Tuple[str, str]:
    """``Brax-Hopper`` -> (``brax``, ``hopper``); ``Playground-CheetahRun`` -> (``playground``, ``CheetahRun``)."""
    if env_id in BRAX_NAMES:
        return "brax", BRAX_NAMES[env_id]
    if env_id.startswith("Playground-"):
        return "playground", env_id[len("Playground-"):]
    raise ValueError(f"{env_id!r} is not a GPU catalog env id (expected Brax-<Name> or Playground-<Name>)")


def playground_group(name: str) -> str:
    from mujoco_playground import registry
    for group in ("locomotion", "manipulation", "dm_control_suite"):
        if name in getattr(registry, group).ALL_ENVS:
            return group
    raise KeyError(f"{name!r} is not a MuJoCo Playground 0.2.0 registry env")


def load_base_env(env_id: str):
    """Return (env, mj_model, dt, suite, name). ``env`` is the unwrapped (unbatched) simulator env."""
    suite, name = parse_env_id(env_id)
    if suite == "brax":
        from brax import envs
        env = envs.get_environment(name, backend="mjx")
        return env, env.sys.mj_model, float(env.dt), suite, name
    from mujoco_playground import registry
    playground_group(name)  # raises a clear KeyError for unknown names
    env = registry.load(name)
    return env, env.mj_model, float(env.dt), suite, name


def default_ppo(env_id: str) -> Dict[str, Any]:
    """Default Brax PPO kwargs for ``env_id`` (plain dict, ``network_kwargs`` kept separate)."""
    suite, name = parse_env_id(env_id)
    if suite == "brax":
        cfg = {**BRAX_COMMON, **BRAX_PPO[name]}
        cfg["network_kwargs"] = {}
        cfg["source"] = "brax-tutorial-defaults(from memory)"
        return cfg
    from mujoco_playground import registry
    from mujoco_playground.config import dm_control_suite_params, locomotion_params, manipulation_params
    group = playground_group(name)
    mod = {"locomotion": locomotion_params, "dm_control_suite": dm_control_suite_params,
           "manipulation": manipulation_params}[group]
    raw = mod.brax_ppo_config(name).to_dict()
    nf = dict(raw.pop("network_factory", {}) or {})
    raw["network_kwargs"] = nf
    raw["source"] = f"mujoco_playground.config.{mod.__name__.rsplit('.', 1)[-1]}.brax_ppo_config"
    if "episode_length" not in raw:
        raw["episode_length"] = int(registry.get_default_config(name).episode_length)
    return raw


def fix_batching(num_envs: int, batch_size: int, num_minibatches: int) -> int:
    """Brax PPO asserts ``batch_size * num_minibatches % num_envs == 0``; return an adjusted batch_size."""
    import math
    if (batch_size * num_minibatches) % num_envs == 0:
        return batch_size
    unit = num_envs // math.gcd(num_envs, num_minibatches)
    return max(unit, int(round(batch_size / unit)) * unit)


def ppo_train_kwargs(cfg: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None,
                     num_timesteps: Optional[int] = None, num_envs: Optional[int] = None,
                     seed: int = 0) -> Dict[str, Any]:
    """Merge defaults < overrides < explicit budget into kwargs accepted by ``brax ppo.train``.

    Returns kwargs WITHOUT environment/wrappers/progress (the caller adds those) and a ``_meta`` entry
    describing what was applied (goes into provenance).
    """
    from brax.training.agents.ppo import networks as ppo_networks, train as ppo
    merged = dict(cfg)
    merged.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if num_timesteps:
        merged["num_timesteps"] = int(num_timesteps)
    if num_envs:
        merged["num_envs"] = int(num_envs)
    merged["batch_size"] = fix_batching(int(merged["num_envs"]), int(merged["batch_size"]),
                                        int(merged["num_minibatches"]))
    nk = dict(merged.pop("network_kwargs", {}) or {})
    source = merged.pop("source", "")
    for key in ("policy_hidden_layer_sizes", "value_hidden_layer_sizes"):
        if key in merged:
            nk[key] = tuple(merged.pop(key))
        elif key in nk:
            nk[key] = tuple(nk[key])
    valid = set(inspect.signature(ppo.train).parameters)
    drop = {k for k in merged if k not in valid}
    kwargs = {k: v for k, v in merged.items() if k in valid}
    kwargs["network_factory"] = functools.partial(ppo_networks.make_ppo_networks, **nk)
    kwargs["seed"] = int(seed)
    kwargs["_meta"] = {"params_source": source, "network_kwargs": {k: list(v) if isinstance(v, tuple) else v
                                                                   for k, v in nk.items()},
                       "ignored_keys": sorted(drop)}
    return kwargs
