"""Regenerate backend/configs/{environments,algorithms,categories}/*.json.

The ConfigManager (training/config_loader.py) reads these files to decide which environments and
algorithms exist. They were previously untracked (swallowed by the ``*.json`` rule in
backend/.gitignore), so a fresh clone had no environments at all. This script rebuilds them from
tracked sources:

- environments: frontend/src/config/environment-reference.json (observation/action spaces, info
  keys, episode limits) + training/algorithm_configs.ENVIRONMENT_CATEGORIES (difficulty)
- algorithms:   training/algorithm_configs.ALGORITHM_CONFIGS
- categories:   training/algorithm_configs.ENVIRONMENT_CATEGORIES

Usage (from backend/):  python scripts/build_configs.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from training.algorithm_configs import ALGORITHM_CONFIGS, ENVIRONMENT_CATEGORIES  # noqa: E402

REF_PATH = BACKEND.parent / "frontend" / "src" / "config" / "environment-reference.json"
OUT = BACKEND / "configs"

CATEGORY_IDS = {
    "Classic Control": "classic_control",
    "Box2D": "box2d",
    "Box2D Physics": "box2d",
    "Toy Text": "toy_text",
    "MuJoCo": "mujoco",
    "Multi-Agent": "multi_agent",
}

ALGO_CATEGORY = {"DQN": "value_based", "PPO": "policy_gradient", "A2C": "policy_gradient",
                 "SAC": "actor_critic", "TD3": "actor_critic", "DDPG": "actor_critic"}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _space(block: dict, variables: list) -> dict:
    space = dict(block.get("space", block))
    out = {"type": space.get("type", "Box")}
    for key in ("shape", "n", "dtype", "low", "high", "start"):
        if key in space:
            out[key] = space[key]
    out["observations"] = [
        {"index": v.get("index", i), "name": v.get("name", f"obs_{i}"),
         "description": v.get("description", ""), "unit": v.get("unit", ""), "range": v.get("range", "")}
        for i, v in enumerate(variables)
    ]
    return out


def build_environments(ref: dict) -> dict:
    difficulty = {e["id"]: e.get("difficulty") for c in ENVIRONMENT_CATEGORIES.values() for e in c["environments"]}
    out = {}
    for env_id, env in ref["environments"].items():
        cat_name = env.get("category", "Other")
        obs_block = env.get("observation", {})
        act_block = env.get("action", {})
        cfg = {
            "id": env_id,
            "name": env.get("name", env_id),
            "category": CATEGORY_IDS.get(cat_name, _slug(cat_name)),
            "description": env.get("summary", ""),
            "difficulty": difficulty.get(env_id) or ("Hard" if cat_name == "MuJoCo" else "Medium"),
            "tags": sorted({_slug(cat_name), *(a.lower() for a in env.get("compatibleAlgorithms", []))}),
            "max_episode_steps": (env.get("episode") or {}).get("maxSteps") or 1000,
            "reward_threshold": (env.get("episode") or {}).get("rewardThreshold"),
            "observation_space": _space(obs_block, obs_block.get("variables", [])),
            "action_space": {k: v for k, v in _space(act_block, act_block.get("variables", [])).items()
                             if k != "observations"} | {"actions": act_block.get("variables", [])},
            "compatible_algorithms": env.get("compatibleAlgorithms", []),
            "source": env.get("source", {}),
        }
        if "forge" in env:
            cfg["forge"] = env["forge"]
        if cat_name == "Multi-Agent":
            cfg["multi_agent"] = {"framework": "pettingzoo"}
        out[env_id] = cfg
    return out


def _ptype(value) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return "str"


def build_algorithms() -> dict:
    out = {}
    for name, cfg in ALGORITHM_CONFIGS.items():
        params = {k: v for k, v in cfg.items() if k not in ("description", "action_space_type")}
        out[name] = {
            "id": name,
            "name": name,
            "category": ALGO_CATEGORY.get(name, "other"),
            "description": cfg["description"],
            "action_space_type": cfg["action_space_type"],
            "tags": [ALGO_CATEGORY.get(name, "other"), cfg["action_space_type"], "stable-baselines3"],
            "hyperparameters": {
                k: {"default": v, "type": _ptype(v), "description": k.replace("_", " ")} for k, v in params.items()
            },
        }
    return out


def build_categories(envs: dict) -> dict:
    out = {}
    for cid, cat in ENVIRONMENT_CATEGORIES.items():
        out[cid] = {"id": cid, "name": cat["name"], "description": cat["description"]}
    for env in envs.values():
        cid = env["category"]
        if cid not in out:
            out[cid] = {"id": cid, "name": cid.replace("_", " ").title(), "description": f"{cid} environments"}
    return out


def main() -> None:
    ref = json.loads(REF_PATH.read_text())
    envs = build_environments(ref)
    groups = {"environments": envs, "algorithms": build_algorithms(), "categories": build_categories(envs)}
    for kind, items in groups.items():
        d = OUT / kind
        d.mkdir(parents=True, exist_ok=True)
        for item_id, cfg in items.items():
            (d / f"{item_id}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"{kind}: {len(items)}")
    # GPU (mjx) catalog: Brax Tier A + MuJoCo Playground envs (additive; never touches the Gymnasium configs above)
    from scripts.build_gpu_configs import main as build_gpu
    build_gpu()


if __name__ == "__main__":
    main()
