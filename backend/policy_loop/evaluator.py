"""Deterministic episode evaluator shared by the API and reproduction CLI."""

import hashlib
import io
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List


def _recording_fps(frame_count: int) -> int:
    """Slow brief recordings to about 2.5 seconds; cap long ones at 30 fps."""
    return min(30, max(1, round(frame_count / 2.5)))


def _failure_label(observation: Any, truncated: bool) -> str:
    if truncated:
        return "step_limit"
    try:
        if abs(float(observation[2])) >= 0.2:
            return "pole_angle_limit"
        if abs(float(observation[0])) >= 2.4:
            return "cart_position_limit"
    except (IndexError, TypeError, ValueError):
        pass
    return "early_termination"


def evaluate_checkpoint(
    checkpoint_path: Path,
    environment_id: str,
    algorithm_id: str,
    seeds: List[int],
    threshold: float,
    max_steps: int,
    video_dir: Path | None = None,
    video_stem: str = "policy-evaluation",
    environment_kwargs: Dict[str, Any] | None = None,
    trajectory_dir: Path | None = None,
) -> Dict[str, Any]:
    if environment_id.startswith("Microduck-"):
        if algorithm_id != "PPO":
            raise ValueError("Microduck policies use PPO.")
        from policy_loop.microduck import evaluate_microduck
        return evaluate_microduck(checkpoint_path, environment_id, seeds, max_steps, video_dir, video_stem)
    humanoid = environment_id in {"Humanoid-v5", "HumanoidStandup-v5"}
    if environment_id != "CartPole-v1" and not humanoid:
        raise ValueError("The local evaluator supports CartPole-v1, Humanoid-v5 and HumanoidStandup-v5 only.")
    if algorithm_id != ("PPO" if humanoid else "DQN"):
        raise ValueError("Use PPO for humanoid checkpoints and DQN for CartPole checkpoints.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path.name}")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import gymnasium as gym
    import imageio.v2 as imageio
    from stable_baselines3 import DQN, PPO
    import numpy as np
    algorithm = PPO if humanoid else DQN
    normalization = None

    try:
        with zipfile.ZipFile(checkpoint_path) as archive:
            names = set(archive.namelist())
            if "observation-normalization.json" in names:
                normalization = json.loads(archive.read("observation-normalization.json"))
            if "model_weights.zip" in names and "data" not in names:
                model = algorithm.load(io.BytesIO(archive.read("model_weights.zip")), device="cpu")
            else:
                model = algorithm.load(str(checkpoint_path), device="cpu")
    except (AssertionError, KeyError, zipfile.BadZipFile) as error:
        raise ValueError(f"Checkpoint {checkpoint_path.name} is not a readable {algorithm_id} model package.") from error
    from training.provenance import canonical_hash
    checkpoint_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    protocol = {'environment_id': environment_id, 'algorithm_id': algorithm_id, 'seeds': seeds,
                'threshold': threshold, 'max_steps': max_steps, 'environment_kwargs': environment_kwargs or {},
                'deterministic': True, 'reward': 'native_environment_reward'}
    protocol_hash = canonical_hash(protocol)
    episodes: List[Dict[str, Any]] = []
    replay_url = None

    for index, seed in enumerate(seeds):
        record = index == 0 and video_dir is not None
        settings = dict(environment_kwargs or {})
        if humanoid and record:
            settings.update(width=640, height=480)
            settings["default_camera_config"] = {"trackbodyid": 1, "distance": 3.2,
                                                 "lookat": np.array([0.0, 0.0, 1.0]), "elevation": -12.0, "azimuth": 135.0}
        env = gym.make(environment_id, render_mode="rgb_array" if record else None, **settings)
        frames = []
        samples = []
        try:
            observation, _ = env.reset(seed=seed)
            start_x = float(env.unwrapped.data.qpos[0]) if humanoid else 0.0
            total_return = 0.0
            terminated = False
            truncated = False
            length = 0
            if record:
                frames.append(env.render())
            for step in range(max_steps):
                policy_observation = observation
                if normalization:
                    policy_observation = np.clip(
                        (observation - np.asarray(normalization["mean"])) /
                        np.sqrt(np.asarray(normalization["var"]) + normalization["epsilon"]),
                        -normalization["clip_obs"], normalization["clip_obs"],
                    ).astype(np.float32)
                action, _ = model.predict(policy_observation, deterministic=True)
                previous_observation = observation
                observation, reward, terminated, truncated, _ = env.step(action)
                if trajectory_dir is not None:
                    samples.append({'step': step, 'observation': previous_observation.tolist(),
                                    'policy_observation': policy_observation.tolist(),
                                    'action': np.asarray(action).tolist(), 'reward': float(reward),
                                    'next_observation': observation.tolist(),
                                    'terminated': bool(terminated), 'truncated': bool(truncated)})
                total_return += float(reward)
                length = step + 1
                if record:
                    frames.append(env.render())
                if terminated or truncated:
                    break
            distance = float(env.unwrapped.data.qpos[0]) - start_x if humanoid else None
            fps = env.metadata.get("render_fps", 30)
        finally:
            env.close()

        success = total_return >= threshold
        episode = {
            "seed": seed,
            "return": round(total_return, 4),
            "length": length,
            "success": success,
            "termination": "truncated" if truncated else "terminated" if terminated else "step_limit",
            "failure_label": None if success else ("fell_below_healthy_height" if terminated else "target_missed") if humanoid else _failure_label(observation, truncated or not terminated),
        }
        if trajectory_dir is not None:
            trajectory_dir.mkdir(parents=True, exist_ok=True)
            trace_name = f'{video_stem}-seed-{seed}.json'
            if Path(trace_name).name != trace_name:
                raise ValueError('Unsafe evaluation artifact name')
            encoded = json.dumps({'checkpoint_sha256': checkpoint_digest, 'protocol_hash': protocol_hash,
                                  'protocol': protocol, 'normalization': normalization, 'seed': seed,
                                  'samples': samples}, allow_nan=False).encode()
            (trajectory_dir / trace_name).write_bytes(encoded)
            episode.update(trajectory_file=trace_name, trajectory_sha256=hashlib.sha256(encoded).hexdigest(),
                           trajectory_url=f'/evaluations/{trace_name}')
        if humanoid:
            episode["distance_m"] = round(distance, 4)
            episode["simulated_seconds"] = round(length / fps, 3)
        if record and frames:
            video_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{video_stem}-seed-{seed}.mp4"
            imageio.mimsave(video_dir / filename, frames, fps=fps if humanoid else _recording_fps(len(frames)))
            replay_url = f"/videos/{filename}"
            episode["replay_url"] = replay_url
            thumbnail_filename = f"{video_stem}-seed-{seed}.jpg"
            imageio.imwrite(video_dir / thumbnail_filename, frames[0])
            episode["thumbnail_url"] = f"/videos/{thumbnail_filename}"
        episodes.append(episode)

    failures: Dict[str, int] = {}
    for episode in episodes:
        label = episode["failure_label"]
        if label:
            failures[label] = failures.get(label, 0) + 1

    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != checkpoint_digest:
        raise ValueError('Checkpoint changed during evaluation')
    return {
        "checkpoint_sha256": checkpoint_digest,
        "protocol_hash": protocol_hash,
        "execution_mode": "checkpoint_re_evaluation",
        "protocol_revision": "humanoid-deterministic-v1" if humanoid else "cartpole-deterministic-v1",
        "environment_kwargs": environment_kwargs or {},
        "environment_id": environment_id,
        "algorithm_id": algorithm_id,
        "threshold": threshold,
        "max_steps": max_steps,
        "seeds": seeds,
        "episodes": episodes,
        "mean_return": round(mean(episode["return"] for episode in episodes), 4),
        "success_rate": round(sum(episode["success"] for episode in episodes) / len(episodes), 4),
        "failure_histogram": failures,
        "replay_url": replay_url,
        "evaluated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
