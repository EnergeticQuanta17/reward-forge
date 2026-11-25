#!/usr/bin/env python
"""GPU simulation benchmark (JAX + MJX + Brax + MuJoCo Playground). Run inside backend/venv-jax.

  venv-jax/bin/python scripts/bench_gpu_sim.py --list            # save Playground env names
  venv-jax/bin/python scripts/bench_gpu_sim.py                   # full benchmark (submit via gflow!)
  venv-jax/bin/python scripts/bench_gpu_sim.py --envs brax:hopper --num-envs 512 2048 --no-ppo

Each (env) is benchmarked in its own subprocess so peak VRAM (device peak_bytes_in_use, monotonic per
process, num_envs ascending) is attributable to that env. Results: backend/logs/gpu-bench/*.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")

OUT_DIR = Path(__file__).resolve().parents[1] / "logs" / "gpu-bench"
DEFAULT_ENVS = [
    "brax:hopper", "brax:humanoid",
    "playground:Go1JoystickFlatTerrain", "playground:G1JoystickFlatTerrain",
    "playground:CheetahRun", "playground:WalkerWalk",
]
DEFAULT_NUM_ENVS = [512, 2048, 4096, 8192]


def list_playground() -> dict:
    from mujoco_playground import registry
    groups = {
        "locomotion": list(registry.locomotion.ALL_ENVS),
        "manipulation": list(registry.manipulation.ALL_ENVS),
        "dm_control_suite": list(registry.dm_control_suite.ALL_ENVS),
    }
    groups["all"] = list(registry.ALL_ENVS)
    return groups


def mem_peak_mb() -> float | None:
    import jax
    try:
        s = jax.devices()[0].memory_stats() or {}
        return round(s.get("peak_bytes_in_use", 0) / 2**20, 1)
    except Exception:
        return None


def make_env(spec: str, episode_length: int = 1000):
    kind, name = spec.split(":", 1)
    if kind == "brax":
        from brax import envs
        env = envs.get_environment(name, backend="mjx")
        from brax.envs.wrappers import training
        return training.AutoResetWrapper(training.VmapWrapper(training.EpisodeWrapper(env, episode_length, 1))), env
    from mujoco_playground import registry, wrapper
    env = registry.load(name)
    return wrapper.wrap_for_brax_training(env, episode_length=episode_length), env


def worker_throughput(spec: str, num_envs_list: list[int], unroll: int, iters: int) -> list[dict]:
    import jax
    import jax.numpy as jnp
    rows = []
    wenv, raw = make_env(spec)
    act_size = raw.action_size
    for n in num_envs_list:
        row = {"env": spec, "num_envs": n}
        try:
            keys = jax.random.split(jax.random.PRNGKey(0), n)
            t0 = time.time()
            reset = jax.jit(wenv.reset)
            state = reset(keys)
            jax.block_until_ready(state.obs)
            row["reset_compile_s"] = round(time.time() - t0, 2)

            def many(state, key):
                def body(c, k):
                    s = c
                    a = jax.random.uniform(k, (n, act_size), minval=-1.0, maxval=1.0)
                    return wenv.step(s, a), None
                s, _ = jax.lax.scan(body, state, jax.random.split(key, unroll))
                return s
            many_j = jax.jit(many)
            t0 = time.time()
            state = many_j(state, jax.random.PRNGKey(1))
            jax.block_until_ready(state.obs)
            row["step_compile_s"] = round(time.time() - t0, 2)
            t0 = time.time()
            for i in range(iters):
                state = many_j(state, jax.random.PRNGKey(2 + i))
            jax.block_until_ready(state.obs)
            dt = time.time() - t0
            row["steps_per_s"] = round(n * unroll * iters / dt)
            row["peak_vram_mb"] = mem_peak_mb()
            row["obs_finite"] = bool(jnp.all(jnp.isfinite(jax.tree_util.tree_leaves(state.obs)[0])))
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            row["peak_vram_mb"] = mem_peak_mb()
            print(traceback.format_exc(), file=sys.stderr)
            rows.append(row)
            print("ROW", json.dumps(row), flush=True)
            if "RESOURCE_EXHAUSTED" in row["error"] or "out of memory" in row["error"].lower():
                break
            continue
        rows.append(row)
        print("ROW", json.dumps(row), flush=True)
    return rows


def run_ppo(env_name: str, timesteps: int, num_envs: int) -> dict:
    import functools
    import jax
    from brax.training.agents.ppo import train as ppo, networks as ppo_networks
    from mujoco_playground import registry, wrapper
    # brax 0.14.2 calls jax.device_put_replicated, removed in jax 0.12: shim (single-device stack).
    if not hasattr(jax, "device_put_replicated") or True:
        import jax.numpy as jnp

        def _dpr(tree, devices):
            return jax.tree_util.tree_map(
                lambda v: jax.device_put(jnp.stack([jnp.asarray(v)] * len(devices)), devices[0]
                                         if len(devices) == 1 else None), tree)
        try:
            jax.device_put_replicated = _dpr
        except Exception:
            pass
    res = {"env": f"playground:{env_name}", "timesteps": timesteps, "num_envs": num_envs}
    try:
        env = registry.load(env_name)
        cfg = registry.get_default_config(env_name)
        pp = dict(cfg.get("rl_config", {}) or {}) if hasattr(cfg, "get") else {}
        curve = []
        t0 = time.time()

        def progress(step, metrics):
            r = float(metrics.get("eval/episode_reward", float("nan")))
            curve.append({"step": int(step), "eval_reward": r, "t": round(time.time() - t0, 1)})
            print("PPO", curve[-1], flush=True)

        episode_length = int(cfg.episode_length) if "episode_length" in cfg else 1000
        make_inf, params, metrics = ppo.train(
            environment=env, eval_env=registry.load(env_name),
            wrap_env_fn=wrapper.wrap_for_brax_training,
            num_timesteps=timesteps, num_evals=5, episode_length=episode_length,
            num_envs=num_envs, batch_size=max(256, num_envs // 8), num_minibatches=8, unroll_length=20,
            num_updates_per_batch=4, learning_rate=3e-4, entropy_cost=1e-2, discounting=0.97,
            normalize_observations=True, reward_scaling=1.0, num_eval_envs=128,
            network_factory=functools.partial(ppo_networks.make_ppo_networks,
                                              policy_hidden_layer_sizes=(128,) * 3,
                                              value_hidden_layer_sizes=(128,) * 3),
            seed=0, progress_fn=progress)
        res.update(wall_clock_s=round(time.time() - t0, 1), curve=curve,
                   final_eval_reward=curve[-1]["eval_reward"] if curve else None,
                   peak_vram_mb=mem_peak_mb(), episode_length=episode_length)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        print(traceback.format_exc(), file=sys.stderr)
    return res


def env_info() -> dict:
    import importlib.metadata as md
    import jax
    import numpy as np
    info = {"jax_devices": [str(d) for d in jax.devices()],
            "device_kind": getattr(jax.devices()[0], "device_kind", None),
            "versions": {p: md.version(p) for p in
                         ["jax", "jaxlib", "jax-cuda13-plugin", "mujoco", "mujoco-mjx", "brax", "playground",
                          "orbax-checkpoint", "numpy"] if _has(p)},
            "xla_env": {k: v for k, v in os.environ.items() if k.startswith(("XLA", "JAX"))}}
    t0 = time.time()
    x = jax.random.normal(jax.random.PRNGKey(0), (4096, 4096))
    y = (x @ x).block_until_ready()
    info["matmul_4096_ok"] = bool(np.isfinite(np.asarray(y[0, 0])))
    info["matmul_s_incl_compile"] = round(time.time() - t0, 2)
    return info


def _has(p):
    import importlib.metadata as md
    try:
        md.version(p)
        return True
    except md.PackageNotFoundError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--envs", nargs="*", default=DEFAULT_ENVS)
    ap.add_argument("--num-envs", nargs="*", type=int, default=DEFAULT_NUM_ENVS)
    ap.add_argument("--unroll", type=int, default=10, help="env steps per jitted call")
    ap.add_argument("--iters", type=int, default=20, help="timed calls")
    ap.add_argument("--no-ppo", action="store_true")
    ap.add_argument("--ppo-env", default="CartpoleBalance")
    ap.add_argument("--ppo-steps", type=int, default=5_000_000)
    ap.add_argument("--ppo-num-envs", type=int, default=2048)
    ap.add_argument("--worker", help="internal: run throughput for one env spec in this process")
    ap.add_argument("--ppo-only", action="store_true", help="internal: PPO in this process")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if a.list:
        groups = list_playground()
        (OUT_DIR / "playground_envs.json").write_text(json.dumps(groups, indent=2))
        for k, v in groups.items():
            if k != "all":
                print(f"{k} ({len(v)}): {', '.join(v)}")
        return
    if a.worker:
        run_rows = worker_throughput(a.worker, a.num_envs, a.unroll, a.iters)
        return
    if a.ppo_only:
        res = run_ppo(a.ppo_env, a.ppo_steps, a.ppo_num_envs)
        print("PPORESULT", json.dumps(res), flush=True)
        return

    info = env_info()
    print(json.dumps(info, indent=2), flush=True)
    if not any("cuda" in d.lower() or "gpu" in d.lower() for d in info["jax_devices"]):
        print("WARNING: no CUDA device visible to JAX", file=sys.stderr)
    results = {"info": info, "throughput": [], "ppo": None, "args": vars(a)}
    me = [sys.executable, os.path.abspath(__file__)]
    for spec in a.envs:
        print(f"=== {spec}", flush=True)
        proc = subprocess.run(me + ["--worker", spec, "--num-envs", *map(str, a.num_envs),
                                    "--unroll", str(a.unroll), "--iters", str(a.iters)],
                              capture_output=True, text=True)
        rows = [json.loads(l[4:]) for l in proc.stdout.splitlines() if l.startswith("ROW ")]
        if not rows:
            rows = [{"env": spec, "error": f"worker exit {proc.returncode}: {proc.stderr[-600:]}"}]
        for r in rows:
            print(r, flush=True)
        results["throughput"] += rows
        (OUT_DIR / f"bench_{a.tag}.json").write_text(json.dumps(results, indent=2))
    if not a.no_ppo:
        print(f"=== PPO {a.ppo_env}", flush=True)
        proc = subprocess.run(me + ["--ppo-only", "--ppo-env", a.ppo_env, "--ppo-steps", str(a.ppo_steps),
                                    "--ppo-num-envs", str(a.ppo_num_envs)], capture_output=True, text=True)
        line = [l for l in proc.stdout.splitlines() if l.startswith("PPORESULT ")]
        results["ppo"] = json.loads(line[-1][10:]) if line else {"error": proc.stderr[-800:]}
        print(results["ppo"], flush=True)
    (OUT_DIR / f"bench_{a.tag}.json").write_text(json.dumps(results, indent=2))
    print("wrote", OUT_DIR / f"bench_{a.tag}.json")


if __name__ == "__main__":
    main()
