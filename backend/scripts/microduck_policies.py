"""Import, rehearse, record and locally adapt pinned Microduck policies.

Use the isolated Python documented in docs/microduck-policies.md. No Hub uploads.
The official CPU rehearsal supplies observations, policy switching and BAM physics.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output/microduck"
SEEDS = [11, 23, 37, 41, 59]
SKILLS = {
    "walk": ("Little waddle", "alpha_walking.onnx", "scene.xml", "Follow a gentle forward walking command."),
    "skate": ("Roller skating", "roller.onnx", "scene_rollers.xml", "Glide forward on passive roller wheels."),
    "sit": ("Sit and stand", "alpha_sitstand.onnx", "scene.xml", "Sit down, hold the pose, and stand back up."),
    "pick": ("Ground peck", "alpha_ground_pick.onnx", "scene.xml", "Lower the mouth toward the floor and return upright."),
    "kick": ("Kick a ball", "ball_kick_left.onnx", "scene_ball.xml", "Kick a simulated ball with the left foot."),
    "roll": ("Forward roll", "roulade.onnx", "scene.xml", "Roll over the head and recover onto the feet."),
    "adapt": ("Steady stance · local remix", "velstand.onnx", "scene.xml", "A CPU-trained residual controller on the official standing-capable gait at a low-speed command."),
}


def upstream_module():
    path = DATA / "upstream/scripts/infer_policy.py"
    spec = importlib.util.spec_from_file_location("microduck_rehearsal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Rehearsal:
    def __init__(self, skill, seed, assets=DATA):
        self.skill = skill
        self.upstream = upstream_module()
        self.rng = np.random.default_rng(seed)
        scene = DATA / "upstream/src/mjlab_microduck/robot/microduck" / SKILLS[skill][2]
        actuator = self.upstream.load_bam_model(200.0, 7.4, None)
        self.model, self.data, self.bam, _ = self.upstream.load_mujoco_with_bam(str(scene), actuator, .005, None, 6.0)
        kwargs = dict(walking_onnx_path=str(assets / (SKILLS[skill][1] if skill in {"walk", "skate"} else "velstand.onnx")),
                      action_scale=.8 if skill == "skate" else 1.0,
                      bam_ctrl=self.bam, use_projected_gravity=True, new_cmd_obs=True)
        extra = {"sit": "sitstand_onnx_path", "pick": "ground_pick_onnx_path", "kick": "kick_left_onnx_path", "roll": "roulade_onnx_path"}
        if skill in extra:
            kwargs[extra[skill]] = str(assets / SKILLS[skill][1])
        kwargs.update(kick_duration=.5, roulade_duration=1.0)
        self.policy = self.upstream.PolicyInference(self.model, self.data, **kwargs)
        if skill == "skate":
            for index in range(self.model.njnt):
                if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, index) or "").startswith("passive_"):
                    self.model.dof_frictionloss[self.model.jnt_dofadr[index]] = .001
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        p = self.policy
        adr = p._trunk_qpos_adr
        self.data.qpos[adr:adr + 3] = [0, 0, .1385 if self.skill == "skate" else .125]
        self.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        self.data.qpos[p.joint_qpos_indices] = p.default_pose + self.rng.normal(0, .001, 14)
        self.bam.reset(self.data.qpos)
        p.last_action[:] = 0
        p.ground_pick_mode = False
        p.behavior_mode = None
        p.sit_mode = False
        p.ort_session = p.walking_session
        p.current_policy = "walking"
        p.set_vel_cmd(.25 if self.skill == "walk" else .12 if self.skill == "adapt" else .18 if self.skill == "skate" else 0, 0, 0)
        p.set_position_targets(p.default_pose)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.upright = 0
        self.start_x = float(self.data.qpos[adr])
        return p.get_observations()

    def step(self, residual=None):
        p = self.policy
        if self.steps == 50:
            if self.skill == "pick": p.trigger_ground_pick()
            if self.skill == "kick": p.trigger_behavior("kick_left")
            if self.skill == "roll": p.trigger_behavior("roulade")
            if self.skill == "sit": p.toggle_sit()
        if self.skill == "sit" and self.steps == 200: p.toggle_sit()
        p.update_ground_pick_phase(.02)
        p.update_behavior(.02)
        action = p.infer()
        if residual is not None:
            action = action + .025 * np.clip(residual, -1, 1)
            p.last_action = action.copy()
        p.apply_action(action)
        for _ in range(4):
            self.bam.update()
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        gravity = p.get_projected_gravity()
        standing = bool(gravity[2] < -.65 and self.data.xpos[p.trunk_base_id, 2] > .075)
        self.upright += standing
        velocity = float(self.data.qvel[0])
        reward = float(standing) + math.exp(-((velocity - .12) / .15) ** 2) - .02 * float(np.square(residual).sum() if residual is not None else 0)
        return p.get_observations(), reward, standing


def evaluate(skill, seeds, video_stem, checkpoint=None, seconds=8, assets=DATA, record=True, video_root=None):
    residual = None
    if skill == "adapt":
        from stable_baselines3 import PPO
        residual = PPO.load(checkpoint or ROOT / "backend/models/microduck-steady-waddle-residual.zip", device="cpu")
    episodes = []
    video_root = video_root or ROOT / "backend/videos"
    video_root.mkdir(parents=True, exist_ok=True)
    for seed_index, seed in enumerate(seeds):
        sim = Rehearsal(skill, seed, assets)
        writer = renderer = None
        replay = thumbnail = None
        if seed_index == 0 and record:
            replay, thumbnail = f"{video_stem}.mp4", f"{video_stem}.jpg"
            renderer = mujoco.Renderer(sim.model, height=480, width=640)
            writer = imageio.get_writer(video_root / replay, fps=25, codec="libx264", macro_block_size=1)
        try:
            for step in range(int(seconds * 50)):
                delta = residual.predict(sim.policy.get_observations(), deterministic=True)[0] if residual else None
                sim.step(delta)
                if not np.isfinite(sim.data.qpos).all(): raise ValueError("Non-finite simulator state")
                if renderer and step % 2 == 0:
                    camera = mujoco.MjvCamera()
                    camera.lookat[:] = sim.data.xpos[sim.policy.trunk_base_id]
                    camera.lookat[2] = .13
                    camera.distance, camera.azimuth, camera.elevation = .70, 135, -17
                    renderer.update_scene(sim.data, camera=camera)
                    frame = renderer.render()
                    writer.append_data(frame)
                    if step == 0: Image.fromarray(frame).save(video_root / thumbnail)
        finally:
            if writer: writer.close()
            if renderer: renderer.close()
        fraction = sim.upright / sim.steps
        # This is a diagnostic stability score, not a skill-success certification.
        episodes.append({"seed": seed, "return": fraction, "length": sim.steps,
                         "success": fraction >= .9, "termination": "time_limit", "failure_label": None if fraction >= .9 else "posture_loss",
                         "distance_m": float(sim.data.qpos[sim.policy._trunk_qpos_adr]) - sim.start_x,
                         "simulated_seconds": seconds, "replay_url": f"/videos/{replay}" if replay else None,
                         "thumbnail_url": f"/videos/{thumbnail}" if thumbnail else None})
    values = [e["return"] for e in episodes]
    return {"evaluated_at": datetime.now(timezone.utc).isoformat(), "environment_id": f"Microduck-{skill}",
            "algorithm_id": "PPO", "protocol_revision": "microduck-bam-rehearsal-v1", "seeds": seeds,
            "mean_return": statistics.mean(values), "threshold": .9, "gate_decision": "inconclusive",
            "completed_seeds": len(seeds), "planned_seeds": len(seeds), "episodes": episodes,
            "success_rate": statistics.mean(e["success"] for e in episodes),
            "failure_histogram": dict(Counter(e["failure_label"] for e in episodes if e["failure_label"])),
            "max_steps": int(seconds * 50),
            "replay_url": episodes[0]["replay_url"], "thumbnail_url": episodes[0]["thumbnail_url"]}


def train(steps):
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    class ResidualEnv(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (61,), np.float32)
        action_space = gym.spaces.Box(-1., 1., (14,), np.float32)
        def __init__(self): self.sim = Rehearsal("adapt", 7)
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None: self.sim.rng = np.random.default_rng(seed)
            return self.sim.reset(), {}
        def step(self, action):
            obs, reward, standing = self.sim.step(action)
            return obs, reward, not standing, self.sim.steps >= 400, {}
    env = ResidualEnv()
    model = PPO("MlpPolicy", env, seed=7, device="cpu", n_steps=512, batch_size=64, n_epochs=5,
                learning_rate=1e-4, policy_kwargs={"net_arch": [64, 64]}, verbose=1)
    # Start with zero residual: retain the reference gait before optimization.
    torch.nn.init.zeros_(model.policy.action_net.weight)
    torch.nn.init.zeros_(model.policy.action_net.bias)
    model.learn(total_timesteps=steps)
    path = ROOT / "backend/models/microduck-steady-waddle-residual.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path


def register(results, training_steps):
    sys.path.insert(0, str(ROOT / "backend"))
    from database.policy_store import PolicyStore
    store = PolicyStore()
    metadata = json.loads((DATA / "hub-metadata.json").read_text())
    import subprocess
    source_commit = subprocess.check_output(["git", "-C", str(DATA / "upstream"), "rev-parse", "HEAD"], text=True).strip()
    for skill, result in results.items():
        name, filename, scene, summary = SKILLS[skill]
        now = result["evaluated_at"]
        digest = hashlib.sha256((DATA / filename).read_bytes()).hexdigest()
        identity = hashlib.sha256(f"{skill}:{digest}:{now}".encode()).hexdigest()[:12]
        identifier = f"pol_{identity}"
        checkpoint = ROOT / f"backend/models/microduck-{skill}-{identity}.zip"
        with zipfile.ZipFile(checkpoint, "w", zipfile.ZIP_DEFLATED) as package:
            for policy_file in DATA.glob("*.onnx"): package.write(policy_file, policy_file.name)
            package.write(DATA / "manifest.json", "upstream-manifest.json")
            package.write(DATA / "upstream/LICENSE", "LICENSE")
            if skill == "adapt": package.write(ROOT / "backend/models/microduck-steady-waddle-residual.zip", "model_weights.zip")
        evaluation = {"primary_metric": "upright_fraction", "estimate": result["mean_return"],
                      "confidence_interval": {"lower": min(e["return"] for e in result["episodes"]), "upper": max(e["return"] for e in result["episodes"]), "level": 0},
                      **{key: result[key] for key in ["threshold", "gate_decision", "completed_seeds", "planned_seeds", "protocol_revision", "evaluated_at"]}}
        plan = {"schema": "rl-studio-run-plan/v1", "description": summary,
                "environment": {"id": f"Microduck-{skill}", "revision": source_commit}, "algorithm": {"id": "PPO", "revision": "upstream"},
                "training": {"total_timesteps": training_steps if skill == "adapt" else 0, "seed": 7,
                             "hyperparameters": {"n_steps": 512, "batch_size": 64, "n_epochs": 5, "learning_rate": .0001, "residual_scale": .025} if skill == "adapt" else {},
                             "method": "residual PPO, scale 0.025 on frozen reference" if skill == "adapt" else "imported pretrained ONNX; not retrained locally"},
                "evaluation": {"seeds": SEEDS, "threshold": .9, "max_steps": 400, "protocol_revision": "microduck-bam-rehearsal-v1"},
                "environment_kwargs": {}, "config_hash": f"cfg_{identity}"}
        artifact = {"id": identifier, "slug": f"microduck-{skill}-{identity}", "name": name, "task_summary": summary,
                    "skill_id": f"microduck-{skill}", "environment": plan["environment"], "algorithm": plan["algorithm"],
                    "visibility": "private", "verification_status": "reference", "created_at": now, "updated_at": now,
                    "latest_revision": {"id": f"rev_{identity}", "version": 1, "promoted_at": now,
                        "evidence_provenance": "microduck_local_rehearsal", "run_plan": plan,
                        "upstream": {"repo": "pollen-robotics/microduck-policies", "revision": metadata["sha"], "file": filename,
                                     "url": "https://huggingface.co/pollen-robotics/microduck-policies", "license": "Apache-2.0"},
                        "source": {"experiment_id": f"microduck-{skill}", "run_id": f"microduck-{identity}", "checkpoint_path": checkpoint.name,
                                   "checkpoint_digest": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "config_hash": plan["config_hash"],
                                   "git_revision": source_commit, "reward_revision": "posture-diagnostic-v1"},
                        "model": {"format": "microduck-residual-package" if skill == "adapt" else "microduck-onnx-package", "framework": "SB3 residual + ONNX Runtime" if skill == "adapt" else "ONNX Runtime", "framework_version": "1.30.0"},
                        "spaces": {"observation": "Box(61,) · unified Microduck proprioception and commands", "action": "Box(14,) · joint position offsets", "action_meanings": ["14 XL330 servo targets"]},
                        "normalization": {"observations": "upstream normalizer baked into ONNX", "rewards": "none", "actions": ".8 scale on rollers; 1.0 otherwise; local residual scale .025"},
                        "seed_set": SEEDS, "evaluation": evaluation,
                        "compatibility": {"runtimes": ["MuJoCo 3.10.0", "BAM M6 XL330 @ 62bd8ce", "ONNX Runtime 1.30.0", "50 Hz controller"], "onnx_status": "exported"},
                        "known_limitations": ["Simulation rehearsal only; not evaluated on physical hardware.",
                            "Upright fraction is a posture diagnostic, not a success gate for kicks, rolls, or ground picks.",
                            "Local remix trains only small residual corrections; it is not a retrained official policy. No improvement over the frozen base is demonstrated; a paired baseline evaluation is required." if skill == "adapt" else "Weights are imported from Pollen Robotics, not trained by RL Studio.",
                            "Robot mesh assets require the upstream CC BY-SA-NC license; policy files are Apache-2.0."],
                        "bundle": {"format": "rl-studio-reproducibility-zip-v1", "contents": ["pinned upstream policies", "upstream manifest", "LICENSE", "training and rehearsal configuration", "five-seed diagnostics"]}}}
        store.create(artifact)
        store.create_evaluation({"id": f"eval_{identity}", "artifact_id": identifier, "revision_id": f"rev_{identity}", **result})
        print(f"Registered {name}: /policies/{identifier}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", nargs="+", choices=list(SKILLS), default=list(SKILLS)[:-1])
    parser.add_argument("--train-steps", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DATA / "results.json")
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--video-stem", default=None)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args()
    if args.train_steps and not 512 <= args.train_steps <= 65536: parser.error("Training budget must be 512..65536 steps")
    checkpoint = train(args.train_steps) if args.train_steps else None
    skills = args.skills + (["adapt"] if checkpoint and "adapt" not in args.skills else [])
    with tempfile.TemporaryDirectory(prefix="microduck-checkpoint-") as temporary:
        assets = DATA
        if args.checkpoint:
            assets = Path(temporary)
            with zipfile.ZipFile(args.checkpoint) as package:
                for member in package.namelist():
                    if Path(member).name != member: raise ValueError("Unsafe Microduck checkpoint member")
                package.extractall(assets)
            checkpoint = assets / "model_weights.zip"
        results = {skill: evaluate(skill, args.seeds, args.video_stem or f"microduck-{skill}-preview", checkpoint, args.seconds,
                                   assets, not args.no_record, args.video_dir) for skill in skills}
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    if args.register: register(results, args.train_steps)


if __name__ == "__main__": main()
