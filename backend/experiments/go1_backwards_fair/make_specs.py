"""Write one gpu_worker spec per arm x training seed for the Go1 "trot backwards" fair test.

    python experiments/go1_backwards_fair/make_specs.py [--out runs/fair/go1_backwards] [--timesteps 60000000]

Layout: <out>/<arm>/s<seed>/spec.json   (gpu_worker output_dir = the same folder, so result.json lands next to it).

Design decisions (documented in the results as well):
* Every arm is trained AND evaluated with the same fixed joystick command [-1.0, 0, 0] (policies observe the
  command), so the observation distribution is identical and the only difference between arms is the reward.
  The one deliberate exception is ``default_cmd1.5`` (a stronger command for the env's native tracking reward).
* All arms carry the SAME contract fitness spec, evaluated on the full 1000-step horizon with termination fill.
* Eval seeds = the forge validation seeds [11, 23, 37, 41, 59]; horizon 1000; deterministic policy.
* PPO: Playground's tuned Go1 config, num_envs 2048 (as in the forge runs), 60M timesteps (requested; Brax rounds up
  to whole epochs, recorded in result.json training.step_budget).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
ENV_ID = "Playground-Go1JoystickFlatTerrain"
TRAIN_SEEDS = [11, 23, 37, 53, 71]
EVAL_SEEDS = [11, 23, 37, 41, 59]
HORIZON = 1000
NUM_ENVS = 2048
FITNESS_FILE = BACKEND / "scripts" / "forge_goals" / "go1-trot-backwards.fitness.json"
WINNER_FILE = HERE / "forge_winner.json"      # forge_e1bd5590bbd5_c_g1_1 terms + base_reward_mode (from forge.db)


def load_fitness() -> dict:
    return json.loads(FITNESS_FILE.read_text())


def arms() -> dict:
    fit = load_fitness()
    winner = json.loads(WINNER_FILE.read_text())
    mode = winner["base_reward_mode"]
    return {
        "default_cmd1.0": {"reward": None, "command_override": [-1.0, 0.0, 0.0]},
        "default_cmd1.5": {"reward": None, "command_override": [-1.5, 0.0, 0.0]},
        "fitness_direct": {"reward": {"mode": "replace", "scale": "dt",
                                      "terms": [{"name": "fitness", "expression": fit["per_step_expression"],
                                                 "weight": 1.0}]},
                           "command_override": [-1.0, 0.0, 0.0]},
        "forge_unscaled": {"reward": {"mode": mode, "scale": "none", "terms": winner["terms"]},
                           "command_override": [-1.0, 0.0, 0.0]},
        "forge_scaled": {"reward": {"mode": mode, "scale": "dt", "terms": winner["terms"]},
                         "command_override": [-1.0, 0.0, 0.0]},
    }


def build_spec(arm: str, seed: int, out_root: Path, timesteps: int, video: bool = False) -> dict:
    a = arms()[arm]
    fit = load_fitness()
    out_dir = out_root / arm / f"s{seed}"
    return {"env_id": ENV_ID, "output_dir": str(out_dir), "seed": seed, "total_timesteps": timesteps,
            "num_envs": NUM_ENVS, "reward": a["reward"], "command_override": a["command_override"],
            "fitness": {"per_step_expression": fit["per_step_expression"], "aggregate": fit["aggregate"]},
            "eval": {"seeds": EVAL_SEEDS, "horizon": HORIZON, "video": video},
            "require_gpu": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BACKEND / "runs" / "fair" / "go1_backwards"))
    ap.add_argument("--timesteps", type=int, default=60_000_000)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    out_root = Path(args.out).resolve()
    n = 0
    for arm in arms():
        for seed in TRAIN_SEEDS:
            spec = build_spec(arm, seed, out_root, args.timesteps, args.video)
            d = Path(spec["output_dir"])
            d.mkdir(parents=True, exist_ok=True)
            (d / "spec.json").write_text(json.dumps(spec, indent=2))
            n += 1
    print(f"wrote {n} specs under {out_root}")


if __name__ == "__main__":
    main()
