"""Generate configs/environments/*.json for the GPU (mjx) env catalog: Brax Tier A + every MuJoCo Playground 0.2.0 env.

Inputs (both tracked):
  configs/gpu/gpu_env_catalog.json      obs/action sizes, dt, default PPO budget (made by `python -m gpu_worker.introspect`
                                        in venv-jax; the main venv has no JAX)
  configs/gpu/bench_phase0_summary.json measured throughput / VRAM (Phase 0 benchmark, gflow jobs 78-81)

Only configs whose id starts with ``Brax-``/``Playground-`` are (re)written; existing Gymnasium configs are never touched.
Called by scripts/build_configs.py; also runnable alone:  python scripts/build_gpu_configs.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

CATALOG = BACKEND / "configs" / "gpu" / "gpu_env_catalog.json"
BENCH = BACKEND / "configs" / "gpu" / "bench_phase0_summary.json"
OUT = BACKEND / "configs" / "environments"
MAX_VRAM_BENCH_MB = 2500  # >= max measured peak (G1 @ 8192 envs: 2212 MB)

DIFFICULTY = {"brax": "Hard", "locomotion": "Hard", "manipulation": "Hard", "dm_control_suite": "Medium"}
BENCH_KEY = {"Brax-Hopper": "brax:hopper", "Brax-Humanoid": "brax:humanoid",
             "Playground-Go1JoystickFlatTerrain": "playground:Go1JoystickFlatTerrain",
             "Playground-G1JoystickFlatTerrain": "playground:G1JoystickFlatTerrain",
             "Playground-CheetahRun": "playground:CheetahRun", "Playground-WalkerWalk": "playground:WalkerWalk"}


def _pretty(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)


def _obs_dim(obs_shape, policy_key):
    if isinstance(obs_shape, dict):
        return obs_shape.get(policy_key or "state", next(iter(obs_shape.values())))[0]
    return obs_shape[0]


def build_one(row: dict, bench: dict) -> dict:
    from rewards.state_schema import get_schema
    env_id, suite, group = row["env_id"], row["suite"], row["group"]
    pretty = _pretty(row["name"]).title() if suite == "brax" else _pretty(row["name"])
    obs_n = _obs_dim(row["obs_shape"], row.get("policy_obs_key"))
    schema = get_schema(env_id, "mjx")
    if suite == "brax":
        title = f"Brax {pretty}"
        desc = (f"GPU-native MJX version of the MuJoCo {pretty} task (Brax, backend='mjx'), trained with Brax PPO on "
                "thousands of parallel environments. Has a Gymnasium v5 twin for dual evaluation.")
        source = {"package": "brax", "entryPoint": f"brax.envs.get_environment('{row['name']}', backend='mjx')"}
    else:
        title = f"Playground {pretty}"
        desc = (f"MuJoCo Playground {group.replace('_', ' ')} task '{row['name']}' (MJX), trained with Brax PPO on the GPU "
                "using Playground's tuned PPO config by default.")
        source = {"package": "playground", "entryPoint": f"mujoco_playground.registry.load('{row['name']}')"}
    source["version"] = (bench or {}).get("versions", {}).get("brax" if suite == "brax" else "playground")
    b = (bench or {}).get("throughput", {}).get(BENCH_KEY.get(env_id, ""), [])
    top = max(b, key=lambda r: r["num_envs"]) if b else None
    gpu = {
        "suite": suite, "name": row["name"], "group": group, "default_num_envs": row.get("default_num_envs"),
        "default_num_timesteps": row.get("default_num_timesteps"), "policy_obs_key": row.get("policy_obs_key"),
        "control_dt": row.get("dt"), "benchmarked": bool(top),
    }
    if top:
        gpu["benchmark"] = {"num_envs": top["num_envs"], "env_steps_per_s": top["steps_per_s"],
                            "peak_vram_mb": top["peak_vram_mb"], "source": "Phase 0 benchmark (random actions)",
                            "min_wall_clock_s_per_10M_steps": round(1e7 / top["steps_per_s"])}
        gpu["vram_estimate_mb"] = top["peak_vram_mb"]
        gpu["vram_basis"] = f"measured peak at {top['num_envs']} envs (random-action stepping)"
        gpu["expected_wall_clock"] = (f">= {round(1e7 / top['steps_per_s'])} s per 10M env steps "
                                      f"(measured {top['steps_per_s']:,} steps/s, random actions; PPO updates add overhead)")
    else:
        gpu["vram_estimate_mb"] = MAX_VRAM_BENCH_MB
        gpu["vram_basis"] = "upper bound: largest peak measured across the benchmarked envs (not measured for this env)"
        gpu["expected_wall_clock"] = "not benchmarked for this env"
    cfg = {
        "id": env_id, "name": title, "category": "mujoco_gpu", "description": desc,
        "difficulty": DIFFICULTY.get(group, "Hard"),
        "tags": sorted({"mujoco_gpu", "gpu", "mjx", suite, group, "ppo"}),
        "max_episode_steps": row.get("episode_length") or 1000, "reward_threshold": None,
        "backend": "mjx", "gpu": True, "gpu_backend": gpu,
        "observation_space": {"type": "Box", "shape": [obs_n], "dtype": "float32", "observations": []},
        "action_space": {"type": "Box", "shape": [row["action_size"]], "dtype": "float32",
                         "low": [-1.0] * row["action_size"], "high": [1.0] * row["action_size"], "actions": []},
        "compatible_algorithms": {"PPO": {"compatible": True, "recommended": True,
                                          "reason": "Brax PPO on the GPU; the only algorithm of the mjx backend"}},
        "source": source,
    }
    if isinstance(row["obs_shape"], dict):
        cfg["observation_space"]["dict_shapes"] = row["obs_shape"]
    if suite == "brax":
        from rewards.state_schema_mjx import GYM_TWINS
        cfg["gpu_backend"]["gymnasium_twin"] = GYM_TWINS.get(env_id)
    if schema is not None:
        cfg["forge"] = {"supported": True, "stateSchema": "mjx", "stateVariables": [v.to_dict() for v in schema.variables.values()],
                        "defaultFitnessHint": "fitness on the evaluator of record (Gymnasium twin when verified, else the MJX env)"}
    else:
        cfg["forge"] = {"supported": False, "reason": "no mjx state schema registered yet (rewards/state_schema_mjx.py)"}
    return cfg


def build_gpu_environments() -> dict:
    if not CATALOG.is_file():
        print(f"skip GPU configs: {CATALOG} missing (run `JAX_PLATFORMS=cpu venv-jax/bin/python -m gpu_worker.introspect`)")
        return {}
    cat = json.loads(CATALOG.read_text())
    bench = json.loads(BENCH.read_text()) if BENCH.is_file() else {}
    out = {}
    for row in cat["envs"]:
        if "error" in row:
            print(f"skip {row['env_id']}: {row['error']}")
            continue
        out[row["env_id"]] = build_one(row, bench)
    return out


def write(envs: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for env_id, cfg in envs.items():
        (OUT / f"{env_id}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    # category config
    cdir = BACKEND / "configs" / "categories"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "mujoco_gpu.json").write_text(json.dumps({
        "id": "mujoco_gpu", "name": "MuJoCo GPU (MJX)",
        "description": "GPU-native MuJoCo environments (Brax/MJX and MuJoCo Playground) trained with Brax PPO in a "
                       "separate JAX process on the local GPU."}, indent=2) + "\n")


def main() -> None:
    envs = build_gpu_environments()
    write(envs)
    by = {}
    for c in envs.values():
        key = c["gpu_backend"]["group"]
        by[key] = by.get(key, 0) + 1
    print(f"gpu environments: {len(envs)} {by}; forge-supported: {sum(c['forge']['supported'] for c in envs.values())}")


if __name__ == "__main__":
    main()
