"""Fixed joystick command for Playground joystick envs (spec key ``command_override: [vx, vy, wz]``).

Playground's joystick envs draw a random command at reset (``info["command"]``, part of the policy observation and
of the native tracking rewards) and re-sample it at random intervals via ``sample_command``. For a goal such as
"trot backwards" the command is a nuisance variable; fixing it makes the observation distribution and the native
tracking reward identical across experiment arms.

``apply_command_override`` patches the (unbatched, unwrapped) env INSTANCE in place so that

* ``reset`` returns ``info["command"] == override`` and recomputes the observation with that command,
* ``sample_command`` always returns the override, so resampling during an episode never changes it.

It must be applied before any wrapper is stacked on the env (the wrappers call ``env.reset`` / ``env.step`` and so
see the patched methods).
"""
from __future__ import annotations

from typing import Any, Optional, Sequence


def parse_command_override(value: Any) -> Optional[list]:
    if value is None:
        return None
    try:
        cmd = [float(x) for x in value]
    except (TypeError, ValueError):
        raise ValueError(f"command_override must be a list of 3 numbers [vx, vy, wz], got {value!r}")
    if len(cmd) != 3:
        raise ValueError(f"command_override must have 3 entries [vx, vy, wz], got {len(cmd)}")
    return cmd


def apply_command_override(env, command: Sequence[float], env_id: str = ""):
    import jax.numpy as jnp
    cmd = parse_command_override(command)
    if cmd is None:
        return env
    if not (hasattr(env, "sample_command") and hasattr(env, "_get_obs")):
        raise ValueError(f"command_override is only supported for Playground joystick envs (with sample_command / "
                         f"info['command']); {env_id or type(env).__name__} does not support it")
    fixed = jnp.asarray(cmd, jnp.float32)
    orig_reset = env.reset

    def reset(rng):
        state = orig_reset(rng)
        if "command" not in state.info or state.info["command"].shape != fixed.shape:
            raise ValueError(f"command_override needs a 3-vector info['command']; {env_id or type(env).__name__} "
                             "has none")
        info = dict(state.info)
        info["command"] = fixed
        obs = env._get_obs(state.data, info)
        return state.replace(obs=obs, info=info)

    env.reset = reset
    env.sample_command = lambda rng, x_k: fixed
    env.command_override = cmd
    return env
