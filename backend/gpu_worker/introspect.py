"""Snapshot the GPU env catalog facts (obs/action sizes, dt, default PPO budget) into configs/gpu/gpu_env_catalog.json.

Run in venv-jax (CPU is fine): ``JAX_PLATFORMS=cpu venv-jax/bin/python -m gpu_worker.introspect``.
The main venv has no JAX, so scripts/build_gpu_configs.py reads this snapshot to generate the env configs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
OUT = Path(__file__).resolve().parents[1] / "configs" / "gpu" / "gpu_env_catalog.json"


def _shape_tree(obs):
    if isinstance(obs, dict):
        return {k: list(v.shape) for k, v in obs.items()}
    return list(obs.shape)


def main() -> int:
    import jax
    from . import envs as E
    from .common import versions
    from mujoco_playground import registry
    rows = []
    names = [(k, k) for k in E.BRAX_NAMES] + [(f"Playground-{n}", n) for n in registry.ALL_ENVS]
    for env_id, _ in names:
        t0 = time.time()
        row = {"env_id": env_id}
        try:
            env, m, dt, suite, name = E.load_base_env(env_id)
            st = env.reset(jax.random.PRNGKey(0))
            cfg = E.default_ppo(env_id)
            row.update(suite=suite, name=name, dt=dt, nq=int(m.nq), nv=int(m.nv), nu=int(m.nu),
                       obs_shape=_shape_tree(st.obs), action_size=int(env.action_size),
                       group=E.playground_group(name) if suite == "playground" else "brax",
                       episode_length=int(cfg.get("episode_length", 1000)),
                       default_num_envs=int(cfg.get("num_envs", 0)), default_num_timesteps=int(cfg["num_timesteps"]),
                       policy_obs_key=(cfg.get("network_kwargs") or {}).get("policy_obs_key"),
                       load_s=round(time.time() - t0, 1))
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(row, flush=True)
        rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"versions": versions(), "envs": rows}, indent=1, default=str))
    print("wrote", OUT, sum('error' not in r for r in rows), "ok /", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
