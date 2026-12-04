"""Write one gpu_worker spec per arm x training seed for the G1 one-leg study (humanoid stepping stone).

    venv-jax/bin/python experiments/g1_one_leg/make_specs.py [--out runs/fair/g1_one_leg] [--timesteps 100000000]
        [--arms default_targeted,fitness_direct] [--seeds 11] [--winner path/to/winner.json --winner-arm forge]

Layout: <out>/<arm>/s<seed>/spec.json (gpu_worker output_dir = the same folder; result.json lands next to it).

Design:
* Env Playground-G1JoystickFlatTerrain (Unitree G1, 29 joints, 20 ms control, episode 1000 steps = 20 s; terminates
  when the torso tips past horizontal or a non-foot body hits the floor). command_override [0, 0, 0] in every arm,
  so the joystick command never asks it to walk.
* No hand-tuned expert reward exists for standing on one leg. Arms (only the reward differs):
    default_targeted  Playground's G1 joystick reward with a zero command (= its expert "stand still" reward)
    fitness_direct    train directly on the scoring rule below (sparse: 1 only while balanced on one leg), dt-scaled
    <winner-arm>      a forge winner passed with --winner (dt-scaled)
* Scoring rule = scripts/forge_goals/g1-one-leg.fitness.json, full 20 s horizon with termination fill.
* Budget 100M (half of Playground's 200M G1 joystick budget); ~15 min per run on this GPU (job 238: ~111k sps wall).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
ENV_ID = "Playground-G1JoystickFlatTerrain"
TRAIN_SEEDS = [11, 23, 37, 53, 71]
EVAL_SEEDS = [11, 23, 37, 41, 59]
HORIZON = 1000
NUM_ENVS = 8192   # Playground's G1 joystick brax_ppo_config value
COMMAND = [0.0, 0.0, 0.0]
FITNESS_FILE = BACKEND / "scripts" / "forge_goals" / "g1-one-leg.fitness.json"


def load_fitness() -> dict:
    return json.loads(FITNESS_FILE.read_text())


def winner_reward(path: Path) -> dict:
    w = json.loads(Path(path).read_text())
    return {"mode": w["base_reward_mode"], "scale": "dt", "terms": w["terms"]}


def arms(extra: dict | None = None) -> dict:
    fit = load_fitness()
    out = {
        "default_targeted": None,
        "fitness_direct": {"mode": "replace", "scale": "dt",
                           "terms": [{"name": "fitness", "expression": fit["per_step_expression"], "weight": 1.0}]},
    }
    out.update(extra or {})
    return out


def build_spec(arm: str, reward, seed: int, out_root: Path, timesteps: int, video: bool) -> dict:
    fit = load_fitness()
    return {"env_id": ENV_ID, "output_dir": str(out_root / arm / f"s{seed}"), "seed": seed,
            "total_timesteps": timesteps, "num_envs": NUM_ENVS, "reward": reward, "command_override": COMMAND,
            "fitness": {"per_step_expression": fit["per_step_expression"], "aggregate": fit["aggregate"]},
            "eval": {"seeds": EVAL_SEEDS, "horizon": HORIZON, "video": video},
            "require_gpu": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BACKEND / "runs" / "fair" / "g1_one_leg"))
    ap.add_argument("--timesteps", type=int, default=100_000_000)
    ap.add_argument("--arms", default="default_targeted,fitness_direct")
    ap.add_argument("--seeds", default=",".join(map(str, TRAIN_SEEDS)))
    ap.add_argument("--winner", default="")
    ap.add_argument("--winner-arm", default="forge")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    extra = {args.winner_arm: winner_reward(Path(args.winner))} if args.winner else {}
    table = arms(extra)
    wanted = [a for a in args.arms.split(",") if a] + list(extra)
    out_root = Path(args.out).resolve()
    n = 0
    for arm in dict.fromkeys(wanted):
        if arm not in table:
            raise SystemExit(f"unknown arm {arm!r}; known: {sorted(table)}")
        for seed in [int(s) for s in args.seeds.split(",") if s]:
            spec = build_spec(arm, table[arm], seed, out_root, args.timesteps, video=not args.no_video)
            d = Path(spec["output_dir"])
            d.mkdir(parents=True, exist_ok=True)
            (d / "spec.json").write_text(json.dumps(spec, indent=2))
            n += 1
    print(f"wrote {n} specs under {out_root}")


if __name__ == "__main__":
    main()
