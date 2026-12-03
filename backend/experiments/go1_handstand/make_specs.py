"""Write one gpu_worker spec per arm x training seed for the Go1 handstand study.

    venv-jax/bin/python experiments/go1_handstand/make_specs.py [--out runs/fair/go1_handstand] [--timesteps 100000000]
        [--arms expert_default,fitness_direct,forge_v4_scaled] [--winner path/to/winner.json --winner-arm forge_eureka]

Layout: <out>/<arm>/s<seed>/spec.json (gpu_worker output_dir = the same folder; result.json lands next to it).

Design:
* Env Playground-Go1Handstand (front-leg handstand; episode 500 control steps = 10 s; the episode terminates when a
  front thigh / calf / hip touches the floor or the trunk flips past up_z < -0.25).
* Budget: 100M env steps = Playground's own tuned budget for this task (the Nov 30 forge used 30M, a third of it,
  and even the expert reward only reached fitness 0.19 there).
* Arms (only the reward differs; same PPO config, seeds, eval protocol):
    expert_default   Playground's hand-tuned handstand reward (the yardstick a blog reader cares about)
    fitness_direct   train directly on the contract fitness (nose-down orientation), dt-scaled
    forge_v4_scaled  the Nov 30 quick-preset forge winner (forge_876c5fdc142f_c_g0_0), now dt-scaled
    <winner-arm>     any later forge winner passed with --winner (dt-scaled)
* Contract fitness = scripts/forge_goals/go1-handstand.fitness.json, full horizon with termination fill.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
# GO1_TASK=footstand reuses this study for Playground-Go1Footstand (stand on the hind legs, nose up); outputs then go
# to runs/fair/go1_footstand and fitness_direct trains on the forge's 'hold' fitness.
TASK = os.getenv("GO1_TASK", "handstand")
ENV_ID = {"handstand": "Playground-Go1Handstand", "footstand": "Playground-Go1Footstand"}[TASK]
TRAIN_SEEDS = [11, 23, 37, 53, 71]
EVAL_SEEDS = [11, 23, 37, 41, 59]
HORIZON = 500
NUM_ENVS = 8192   # Playground's tuned brax_ppo_config value for Go1Handstand
FITNESS_FILE = BACKEND / "scripts" / "forge_goals" / (
    "go1-handstand.fitness.json" if TASK == "handstand" else "go1-footstand-hold.fitness.json")
DEFAULT_ARMS = ["expert_default", "fitness_direct"] + (["forge_v4_scaled"] if TASK == "handstand" else [])


def load_fitness() -> dict:
    return json.loads(FITNESS_FILE.read_text())


def winner_reward(path: Path) -> dict:
    w = json.loads(Path(path).read_text())
    return {"mode": w["base_reward_mode"], "scale": "dt", "terms": w["terms"]}


def arms(extra: dict | None = None) -> dict:
    fit = load_fitness()
    out = {
        "expert_default": None,
        "fitness_direct": {"mode": "replace", "scale": "dt",
                           "terms": [{"name": "fitness", "expression": fit["per_step_expression"], "weight": 1.0}]},
    }
    if TASK == "handstand":
        out["forge_v4_scaled"] = winner_reward(HERE / "forge_v4_winner.json")
    out.update(extra or {})
    return out


def build_spec(arm: str, reward, seed: int, out_root: Path, timesteps: int, video: bool) -> dict:
    fit = load_fitness()
    return {"env_id": ENV_ID, "output_dir": str(out_root / arm / f"s{seed}"), "seed": seed,
            "total_timesteps": timesteps, "num_envs": NUM_ENVS, "reward": reward,
            "fitness": {"per_step_expression": fit["per_step_expression"], "aggregate": fit["aggregate"]},
            "eval": {"seeds": EVAL_SEEDS, "horizon": HORIZON, "video": video},
            "require_gpu": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BACKEND / "runs" / "fair" / f"go1_{TASK}"))
    ap.add_argument("--timesteps", type=int, default=100_000_000)
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--winner", default="", help="winner json (base_reward_mode + terms) for an extra arm")
    ap.add_argument("--winner-arm", default="forge_eureka")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    extra = {args.winner_arm: winner_reward(Path(args.winner))} if args.winner else {}
    table = arms(extra)
    wanted = [a for a in args.arms.split(",") if a] + (list(extra) if extra else [])
    out_root = Path(args.out).resolve()
    n = 0
    for arm in dict.fromkeys(wanted):
        if arm not in table:
            raise SystemExit(f"unknown arm {arm!r}; known: {sorted(table)}")
        for seed in TRAIN_SEEDS:
            spec = build_spec(arm, table[arm], seed, out_root, args.timesteps, video=not args.no_video)
            d = Path(spec["output_dir"])
            d.mkdir(parents=True, exist_ok=True)
            (d / "spec.json").write_text(json.dumps(spec, indent=2))
            n += 1
    print(f"wrote {n} specs under {out_root}")


if __name__ == "__main__":
    main()
