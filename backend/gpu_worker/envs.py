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
              "Brax-Ant": "ant", "Brax-Humanoid": "humanoid", "Brax-HumanoidStandup": "humanoidstandup",
              "Brax-InvertedPendulum": "inverted_pendulum", "Brax-InvertedDoublePendulum": "inverted_double_pendulum",
              "Brax-Pusher": "pusher", "Brax-Reacher": "reacher"}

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
# Added later for the four other MJX-capable Brax 0.14.2 tasks; also from memory of the Brax README params.
BRAX_PPO.update({
    "inverted_pendulum": dict(num_timesteps=2_000_000, reward_scaling=10, unroll_length=5, num_minibatches=32,
                              num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-2,
                              num_envs=2048, batch_size=1024),
    "inverted_double_pendulum": dict(num_timesteps=20_000_000, reward_scaling=10, unroll_length=5, num_minibatches=32,
                                     num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-2,
                                     num_envs=2048, batch_size=1024),
    "reacher": dict(num_timesteps=100_000_000, reward_scaling=5, unroll_length=50, num_minibatches=32,
                    num_updates_per_batch=8, discounting=0.95, learning_rate=3e-4, entropy_cost=1e-3,
                    num_envs=2048, batch_size=256),
    "pusher": dict(num_timesteps=50_000_000, reward_scaling=5, unroll_length=30, num_minibatches=16,
                   num_updates_per_batch=8, discounting=0.95, learning_rate=3e-4, entropy_cost=1e-2,
                   num_envs=2048, batch_size=512),
})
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
    from .custom_envs import ensure_registered
    ensure_registered()
    for group in ("locomotion", "manipulation", "dm_control_suite"):
        if name in getattr(registry, group).ALL_ENVS:
            return group
    raise KeyError(f"{name!r} is not a MuJoCo Playground 0.2.0 registry env")


def silence_warp_overflow(env) -> bool:
    """Turn off MuJoCo Warp's per-world ``wp.printf`` overflow warnings (``opt._impl.warn_overflow = 0``).

    Playground's locomotion XMLs run with ``iterations=1`` on purpose, so the "solver iterations limit reached"
    warning fires for most worlds on every step: gigabytes of log and a large slowdown from the GPU-side printf.
    ``warn_overflow`` is a static field of the Warp option struct, so it must be changed on the model before the
    first jit (``Model.tree_replace``). Overflow is still recorded in ``data.overflow``. Returns True if applied;
    no-op for non-Warp (pure JAX) models.
    """
    m = getattr(env, "_mjx_model", None)
    try:
        if m is None or getattr(m.opt, "_impl", None) is None or not hasattr(m.opt._impl, "warn_overflow"):
            return False
        env._mjx_model = m.tree_replace({"opt._impl.warn_overflow": 0})
        return True
    except Exception:  # never fail a run because of a log-noise tweak
        return False


def contact_capacity_overrides(name: str, num_envs: Optional[int]) -> Dict[str, int]:
    """Playground Warp envs size their global contact buffer (``naconmax``) for the config's own PPO ``num_envs``
    (e.g. 30 contacts/env * 8192 for Go1Getup). Running fewer envs would keep that big buffer (and the EPA/CCD
    temporaries Warp derives from it), so scale it down to the same contacts-per-env density. Never scales up."""
    if not num_envs:
        return {}
    from mujoco_playground import registry
    cfg = registry.get_default_config(name)
    base = int(cfg.get("naconmax") or 0)
    ref = int(default_ppo(f"Playground-{name}")["num_envs"])
    if base <= 0 or int(num_envs) >= ref:
        return {}
    out = {"naconmax": max(1024, base * int(num_envs) // ref)}
    # Warp requires naccdmax <= naconmax: envs that set both (e.g. PandaPickCubeOrientation) must shrink both.
    accd = int(cfg.get("naccdmax") or 0)
    if accd > 0:
        out["naccdmax"] = min(out["naconmax"], max(1024, accd * int(num_envs) // ref))
    return out


def load_base_env(env_id: str, num_envs: Optional[int] = None, config_overrides: Optional[Dict[str, Any]] = None):
    """Return (env, mj_model, dt, suite, name). ``env`` is the unwrapped (unbatched) simulator env.

    ``num_envs`` (Playground only) right-sizes the Warp contact buffer, see ``contact_capacity_overrides``;
    explicit ``config_overrides`` win over it."""
    suite, name = parse_env_id(env_id)
    if suite == "brax":
        from brax import envs
        env = envs.get_environment(name, backend="mjx")
        return env, env.sys.mj_model, float(env.dt), suite, name
    from mujoco_playground import registry
    playground_group(name)  # raises a clear KeyError for unknown names
    overrides = {**contact_capacity_overrides(name, num_envs), **(config_overrides or {})}
    env = registry.load(name, config_overrides=overrides or None)
    silence_warp_overflow(env)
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
    from .custom_envs import PPO as CUSTOM_PPO
    if name in CUSTOM_PPO:  # our own envs: a stock env's tuned config + overrides, our episode length
        custom = dict(CUSTOM_PPO[name])
        raw = mod.brax_ppo_config(custom.pop("base")).to_dict()
        raw.update({k: (dict(v) if isinstance(v, dict) else v) for k, v in custom.items()})
        raw["episode_length"] = int(registry.get_default_config(name).episode_length)
    else:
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


STEP_OVERSHOOT_TOL = 0.25   # trained steps may exceed the request by at most this fraction when we can avoid it


def trained_steps(num_timesteps: int, batch_size: int, unroll_length: int, num_minibatches: int, num_evals: int,
                  num_resets_per_eval: int, action_repeat: int = 1) -> int:
    """Env steps Brax PPO really runs for a request. Brax trains in whole epochs::

        step_unit = batch_size * unroll_length * num_minibatches * action_repeat      (one training step)
        total     = ceil(T / (max(num_evals-1,1) * step_unit * max(num_resets_per_eval,1))) * that denominator

    so with Playground's defaults (e.g. 256*20*32 = 164k per step, 7 eval intervals, 10 resets) a 2M request
    silently becomes 11.5M, and 1024*30*32 with 10 resets becomes 68.8M.
    """
    step_unit = batch_size * unroll_length * num_minibatches * max(action_repeat, 1)
    unit = max(num_evals - 1, 1) * step_unit * max(num_resets_per_eval or 0, 1)
    return -(-int(num_timesteps) // unit) * unit


def fit_step_budget(merged: Dict[str, Any], tol: float = STEP_OVERSHOOT_TOL) -> Dict[str, Any]:
    """Adjust the *bookkeeping* knobs of ``merged`` (in place) so the trained step count honours
    ``merged['num_timesteps']`` within ``tol`` overshoot (Brax never undershoots). Playground's tuned
    learning hyperparameters (learning rate, discounting, unroll, minibatches, updates per batch, network) are
    never touched. Order of concessions, stopping at the first that fits:

      1. fewer ``num_resets_per_eval`` (periodic env resets; 10 -> 1),
      2. fewer eval points (``num_evals`` -> 2 at minimum),
      3. smaller ``batch_size`` (halved, kept consistent with ``num_envs``) -- only for tiny budgets.

    Returns a record for provenance: requested / planned steps and every change applied.
    """
    T = int(merged["num_timesteps"])
    uroll, nmb = int(merged["unroll_length"]), int(merged["num_minibatches"])
    ar = int(merged.get("action_repeat", 1) or 1)
    num_envs = int(merged["num_envs"])
    bs = int(merged["batch_size"])
    evals = int(merged.get("num_evals", 10))
    resets = int(merged.get("num_resets_per_eval") or 0)
    orig = {"batch_size": bs, "num_evals": evals}
    if resets:
        orig["num_resets_per_eval"] = resets

    def total(b, e, r):
        return trained_steps(T, b, uroll, nmb, e, r, ar)

    def ok(t):
        return t <= T * (1.0 + tol)

    best = None
    sizes = [bs]
    b = bs
    while b > 1:
        b = fix_batching(num_envs, max(1, b // 2), nmb)
        if b >= sizes[-1]:
            break
        sizes.append(b)
    for b in sizes:                                   # batch_size changes only if nothing else fits
        for e in range(evals, 1, -1):                 # keep as many eval points as possible
            for r in range(max(resets, 1), 0, -1):    # keep as many resets as possible
                if ok(total(b, e, r)):
                    best = (b, e, r)
                    break
            if best:
                break
        if best:
            break
    if best is None:                                  # nothing within tol: take the smallest total we can reach
        b = sizes[-1]
        best = (b, 2 if evals > 1 else evals, 1 if resets else 0)
    b, e, r = best
    merged["batch_size"], merged["num_evals"] = b, e
    if resets:
        merged["num_resets_per_eval"] = r
    planned = total(b, e, r if resets else 0)
    changes = {k: {"from": orig[k], "to": merged.get(k)} for k in orig if merged.get(k) != orig[k]}
    return {"requested": T, "planned": planned, "overshoot_pct": round(100.0 * (planned - T) / T, 1) if T else 0.0,
            "tolerance_pct": round(100 * tol, 1), "changes": changes,
            "rounding": "Brax PPO trains whole epochs of (num_evals-1)*batch_size*unroll_length*num_minibatches*"
                        "max(num_resets_per_eval,1) env steps and rounds the request up to that unit"}


def ppo_train_kwargs(cfg: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None,
                     num_timesteps: Optional[int] = None, num_envs: Optional[int] = None,
                     seed: int = 0, num_evals: Optional[int] = None) -> Dict[str, Any]:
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
    if num_evals is not None:
        merged["num_evals"] = int(num_evals)
    if num_timesteps:
        budget = fit_step_budget(merged)
    else:      # no explicit budget: keep the env's tuned defaults untouched, just report what they will run
        T = int(merged["num_timesteps"])
        budget = {"requested": T, "planned": trained_steps(
            T, int(merged["batch_size"]), int(merged["unroll_length"]), int(merged["num_minibatches"]),
            int(merged.get("num_evals", 10)), int(merged.get("num_resets_per_eval") or 0),
            int(merged.get("action_repeat", 1) or 1)), "changes": {}}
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
    kwargs["_meta"] = {"params_source": source, "step_budget": budget, "network_kwargs": {k: list(v) if isinstance(v, tuple) else v
                                                                   for k, v in nk.items()},
                       "ignored_keys": sorted(drop)}
    return kwargs
