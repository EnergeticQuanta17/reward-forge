"""Train, evaluate, record and register local humanoid research checkpoints.

Run from backend: venv/bin/python -m scripts.train_humanoid_policies
No cloud compute, pretrained weights, or simulated demonstration animations.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import mujoco
import stable_baselines3 as sb3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from core.config import MODEL_SAVE_PATH, VIDEO_SAVE_PATH
from database.policy_store import PolicyStore
from policy_loop.evaluator import evaluate_checkpoint

SKILLS = {
    "stand": {"name": "Finding balance", "summary": "Learn to stay upright with 17 actuated humanoid joints.",
              "environment": "Humanoid-v5", "kwargs": {"forward_reward_weight": 0.0}, "threshold": 1000},
    "walk": {"name": "First strides", "summary": "Learn forward motion while keeping a humanoid upright.",
             "environment": "Humanoid-v5", "kwargs": {}, "threshold": 1250},
    "standup": {"name": "Getting back up", "summary": "Explore rising from the floor using whole-body humanoid control.",
                "environment": "HumanoidStandup-v5", "kwargs": {}, "threshold": 50000},
}
SEEDS = [11, 23, 37, 41, 59]


class Progress(BaseCallback):
    def __init__(self):
        super().__init__()
        self.last = 0
        self.started = time.monotonic()

    def _on_step(self):
        if self.num_timesteps - self.last >= 32768:
            self.last = self.num_timesteps
            print(f"Training: {self.num_timesteps:,} steps in {time.monotonic() - self.started:.1f}s", flush=True)
        return True


def train_skill(skill: str, steps: int, store: PolicyStore, output: Path, normalize: bool = False):
    spec = SKILLS[skill]
    now = datetime.now(timezone.utc).isoformat()
    run_id = f"humanoid-{skill}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    settings = dict(spec["kwargs"])
    if spec["environment"] == "Humanoid-v5":
        settings.update(include_cinert_in_observation=False, include_cvel_in_observation=False,
                        include_qfrc_actuator_in_observation=False, include_cfrc_ext_in_observation=False)
    plan = {
        "schema": "rl-studio-run-plan/v1", "description": spec["summary"],
        "environment": {"id": spec["environment"], "revision": gym.__version__},
        "algorithm": {"id": "PPO", "revision": sb3.__version__},
        "environment_kwargs": settings,
        "training": {"total_timesteps": steps, "seed": 7, "n_envs": 4,
                     "normalize_observations": normalize, "normalize_training_rewards": normalize,
                     "hyperparameters": {"n_steps": 1024, "batch_size": 256, "n_epochs": 5,
                                         "learning_rate": 0.0003, "gamma": 0.99, "net_arch": [64, 64]}},
        "evaluation": {"protocol_revision": "humanoid-deterministic-v1", "seeds": SEEDS,
                       "threshold": spec["threshold"], "max_steps": 500, "deterministic": True,
                       "environment_kwargs": settings},
        "compiler_notices": ["Explicit local training configuration; not compiled from natural language."],
    }
    plan["config_hash"] = "cfg_" + hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]
    checkpoint = Path(MODEL_SAVE_PATH).resolve() / f"{run_id}.zip"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(spec["environment"], n_envs=4, seed=7, env_kwargs=settings)
    if normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    def save_checkpoint(model):
        if not normalize:
            model.save(checkpoint)
            return
        with tempfile.TemporaryDirectory(prefix="humanoid-weights-") as directory:
            weights = Path(directory) / "weights.zip"
            model.save(weights)
            with zipfile.ZipFile(checkpoint, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.write(weights, "model_weights.zip")
                bundle.writestr("observation-normalization.json", json.dumps({
                    "mean": env.obs_rms.mean.tolist(), "var": env.obs_rms.var.tolist(),
                    "epsilon": env.epsilon, "clip_obs": env.clip_obs,
                }))
    try:
        observation_space, action_space = str(env.observation_space), str(env.action_space)
        model = PPO("MlpPolicy", env, seed=7, device="cpu", n_steps=1024, batch_size=256,
                    n_epochs=5, policy_kwargs={"net_arch": [64, 64]}, verbose=0)
        # Evaluate the initialized policy on the same held-out seeds before training.
        save_checkpoint(model)
        before = evaluate_checkpoint(checkpoint, spec["environment"], "PPO", SEEDS,
                                     spec["threshold"], 500, environment_kwargs=settings)
        print(f"{skill}: initialized mean return {before['mean_return']}", flush=True)
        model.learn(total_timesteps=steps, callback=Progress())
        save_checkpoint(model)
        plan["training"]["actual_timesteps"] = model.num_timesteps
    finally:
        env.close()
    result = evaluate_checkpoint(checkpoint, spec["environment"], "PPO", SEEDS, spec["threshold"], 500,
                                 video_dir=Path(VIDEO_SAVE_PATH), video_stem=run_id, environment_kwargs=settings)
    passed = result["mean_return"] >= spec["threshold"]
    margin = 2.776 * statistics.stdev(item["return"] for item in result["episodes"]) / len(SEEDS) ** 0.5
    evaluation = {
        **result, "gate_decision": "passed" if passed else "failed", "primary_metric": "mean_episode_return",
        "estimate": result["mean_return"], "confidence_interval": {
            "lower": result["mean_return"] - margin, "upper": result["mean_return"] + margin, "level": 0.95},
        "planned_seeds": len(SEEDS), "completed_seeds": len(SEEDS),
    }
    slug = run_id.lower()
    identifier = "pol_" + hashlib.sha256(slug.encode()).hexdigest()[:12]
    git_revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    artifact = {
        "id": identifier, "slug": slug, "name": spec["name"], "task_summary": spec["summary"],
        "skill_id": f"humanoid-{skill}",
        "environment": plan["environment"], "algorithm": plan["algorithm"], "visibility": "private",
        "verification_status": "reference", "created_at": now, "updated_at": result["evaluated_at"],
        "latest_revision": {
            "id": "rev_" + identifier[4:], "version": 1, "promoted_at": result["evaluated_at"],
            "evidence_provenance": "local_training_evaluation", "run_plan": plan,
            "source": {"experiment_id": run_id, "run_id": run_id, "checkpoint_path": checkpoint.name,
                       "checkpoint_digest": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                       "config_hash": plan["config_hash"], "git_revision": git_revision,
                       "reward_revision": f"gymnasium-{gym.__version__}-{skill}-v1"},
            "model": {"format": "rl-studio-sb3-package" if normalize else "stable-baselines3-zip", "framework": "Stable-Baselines3", "framework_version": sb3.__version__},
            "spaces": {"observation": observation_space, "action": action_space, "action_meanings": ["17 joint torque commands"]},
            "normalization": {"observations": "frozen VecNormalize statistics packaged with checkpoint" if normalize else "none",
                              "rewards": "normalized during training; native rewards during evaluation" if normalize else "none", "actions": "SB3 clipping to native action bounds"},
            "seed_set": SEEDS, "evaluation": evaluation,
            "compatibility": {"runtimes": [f"Gymnasium {gym.__version__}", f"MuJoCo {mujoco.__version__}", f"Stable-Baselines3 {sb3.__version__}"], "onnx_status": "not_exported"},
            "known_limitations": ["Early CPU-trained research checkpoint; not a deployment-ready robot controller.",
                                  "Only evaluated in the declared MuJoCo simulation, not on physical hardware.",
                                  "Reward gate does not certify gait quality or completion of a real-world skill.",
                                  "Preview is the first declared seed, not a selected best episode."],
            "bundle": {"format": "rl-studio-reproducibility-zip-v1", "contents": ["manifest.json", "run-plan.json", "evaluation-suite.json", "evaluation.json", "model checkpoint", "README.md"]},
        },
    }
    store.create(artifact)
    store.create_evaluation({"id": f"eval_{identifier[4:]}", "artifact_id": identifier,
                             "revision_id": artifact["latest_revision"]["id"], **result})
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{run_id}.json").write_text(json.dumps({"artifact": artifact, "before_training": before}, indent=2) + "\n")
    print(f"Registered {spec['name']}: {result['mean_return']} return, gate {'passed' if passed else 'failed'}, /policies/{identifier}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", nargs="+", choices=list(SKILLS), default=["stand", "walk", "standup"])
    parser.add_argument("--steps", type=int, default=262144)
    parser.add_argument("--normalize", action="store_true", help="Train with VecNormalize and package frozen observation statistics.")
    parser.add_argument("--output", type=Path, default=Path("../output/humanoid-training"))
    args = parser.parse_args()
    if args.steps < 4096 or args.steps > 2_000_000:
        parser.error("Use a bounded local training budget between 4,096 and 2,000,000 steps.")
    torch.set_num_threads(1)
    for skill in args.skills:
        train_skill(skill, args.steps, PolicyStore(), args.output, args.normalize)


if __name__ == "__main__":
    main()
