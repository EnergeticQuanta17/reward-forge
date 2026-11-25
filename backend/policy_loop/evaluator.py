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


def _capture_telemetry(environment_id, base_env, obs, info, reward, t, terminated, rows, qpos_hist, qvel_hist):
    """Append one telemetry row (and MuJoCo state) for the recorded episode; best effort."""
    try:
        from forge.judge_frames import telemetry_row, is_mujoco
        rows.append(telemetry_row(environment_id, base_env, obs, info, reward, t, terminated))
        if is_mujoco(base_env):
            d = base_env.unwrapped.data
            qpos_hist.append(d.qpos.copy())
            qvel_hist.append(d.qvel.copy())
    except Exception:
        pass


def evaluate_generic(
    checkpoint_path: Path,
    environment_id: str,
    algorithm_id: str,
    seeds: List[int],
    max_steps: int,
    fitness_spec: Any,
    reward_policy: Any = None,
    video_dir: Path | None = None,
    video_stem: str = "forge-eval",
    keyframes: int = 6,
    environment_kwargs: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Generic evaluator for Forge candidates and baselines across Gymnasium environments.

    ``checkpoint_path`` is an SB3 zip, or a ``policy_numpy.npz`` exported by the GPU (mjx) backend
    (numpy MLP policy; see training/backends/numpy_policy.py).
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import gymnasium as gym
    import imageio.v2 as imageio
    import numpy as np
    from stable_baselines3 import PPO, DQN, A2C, SAC, TD3
    from forge.fitness import compute_fitness
    from rewards.derived_info import add_derived_info
    from rewards.env_wrapper import CustomRewardWrapper
    from rewards.state_schema import get_schema
    from training.config_loader import get_config_manager

    algo_map = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
        "SAC": SAC,
        "TD3": TD3,
    }
    algo_class = algo_map.get(algorithm_id.upper())
    if algo_class is None:
        raise ValueError(f"Unsupported algorithm for generic evaluation: {algorithm_id}")

    if checkpoint_path.suffix == ".npz":
        from training.backends.numpy_policy import NumpyMLPPolicy
        model = NumpyMLPPolicy.load(checkpoint_path)
    else:
        try:
            with zipfile.ZipFile(checkpoint_path) as archive:
                names = set(archive.namelist())
                if "model_weights.zip" in names and "data" not in names:
                    model = algo_class.load(io.BytesIO(archive.read("model_weights.zip")), device="cpu")
                else:
                    model = algo_class.load(str(checkpoint_path), device="cpu")
        except Exception:
            model = algo_class.load(str(checkpoint_path), device="cpu")

    checkpoint_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    # Get observation names for reward wrapper
    obs_names = []
    try:
        cfg = get_config_manager().get_environment(environment_id) or {}
        obs_list = cfg.get("observation_space", {}).get("observations", [])
        obs_names = [o.get("name", f"obs_{i}") for i, o in enumerate(obs_list)]
    except Exception:
        pass

    # Named state (state["torso_z"] ...) for fitness expressions, resolved exactly like the reward wrapper does
    state_schema = get_schema(environment_id)

    episodes: List[Dict[str, Any]] = []
    video_url = None
    keyframe_urls: List[str] = []
    keyframe_paths: List[str] = []
    judge_packet: Dict[str, Any] | None = None
    judge_packet_error: str | None = None

    for index, seed in enumerate(seeds):
        record = (index == 0 and video_dir is not None)
        base_env = gym.make(environment_id, render_mode="rgb_array" if record else None,
                            **(environment_kwargs or {}))
        if reward_policy:
            env = CustomRewardWrapper(base_env, reward_policy, obs_names)
        else:
            env = base_env

        frames = []
        # Recorded episode only: world-frame telemetry per frame (+ MuJoCo states for fixed-camera
        # replay) feeding the judge packet (forge/judge_frames.py). Row i matches frame i.
        tel_rows: List[Dict[str, Any]] = []
        qpos_hist: List[Any] = []
        qvel_hist: List[Any] = []
        episode_trace = []
        term_sums_accum: Dict[str, float] = {}
        total_env_return = 0.0
        total_shaped_return = 0.0
        action_magnitudes = []
        sign_flips = 0
        total_action_transitions = 0
        prev_action_arr = None

        try:
            obs, info = env.reset(seed=seed)
            if record:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
                    _capture_telemetry(environment_id, base_env, obs, info, 0.0, 0, False, tel_rows, qpos_hist, qvel_hist)

            length = 0
            terminated = False
            truncated = False

            for step in range(max_steps):
                action, _ = model.predict(obs, deterministic=True)
                prev_obs = obs
                obs, reward, terminated, truncated, step_info = env.step(action)

                if not isinstance(step_info, dict):
                    step_info = {}
                add_derived_info(base_env, step_info)

                breakdown = step_info.get("reward_breakdown", {})
                orig_r = float(breakdown.get("original_reward", reward))
                shaped_r = float(breakdown.get("total_reward", reward))
                total_env_return += orig_r
                total_shaped_return += shaped_r
                length = step + 1

                # Track action stats
                act_arr = np.asarray(action, dtype=float).reshape(-1)
                action_magnitudes.append(float(np.mean(np.abs(act_arr))))
                if prev_action_arr is not None and act_arr.size > 0 and not isinstance(env.action_space, gym.spaces.Discrete):
                    flips = np.sum((act_arr * prev_action_arr < 0))
                    sign_flips += int(flips)
                    total_action_transitions += act_arr.size
                prev_action_arr = act_arr

                episode_trace.append({
                    "obs": np.asarray(obs).reshape(-1),
                    "prev_obs": np.asarray(prev_obs).reshape(-1),
                    "action": act_arr,
                    "original_reward": orig_r,
                    "info": step_info,
                    "t": float(length),
                    "state": (state_schema.extract(obs, step_info) if state_schema is not None else {}),
                })

                if record:
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                        _capture_telemetry(environment_id, base_env, obs, step_info, orig_r, length,
                                           bool(terminated), tel_rows, qpos_hist, qvel_hist)

                if terminated or truncated:
                    if "episode_reward_terms" in step_info:
                        term_sums_accum = dict(step_info["episode_reward_terms"])
                    break

            fps = base_env.metadata.get("render_fps", 30)
        finally:
            env.close()

        # If term_sums not collected at termination, try wrapper term totals
        if not term_sums_accum and isinstance(env, CustomRewardWrapper):
            term_sums_accum = {
                (r.name or r.id): float(env.term_totals.get(r.id, 0.0))
                for r in reward_policy.rules
            }

        # Compute fitness for this episode
        ep_fitness = compute_fitness(fitness_spec, episode_trace) if fitness_spec else total_env_return

        sign_flip_rate = float(sign_flips / max(1, total_action_transitions)) if total_action_transitions > 0 else 0.0
        mean_abs_action = float(np.mean(action_magnitudes)) if action_magnitudes else 0.0

        episodes.append({
            "seed": seed,
            "return_env": round(total_env_return, 4),
            "return_shaped": round(total_shaped_return, 4),
            "fitness": round(ep_fitness, 4),
            "length": length,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "action_stats": {
                "mean_abs_action": round(mean_abs_action, 4),
                "sign_flip_rate": round(sign_flip_rate, 4),
            },
            "term_sums": term_sums_accum,
        })

        if record and frames and video_dir is not None:
            video_dir.mkdir(parents=True, exist_ok=True)
            video_filename = f"{video_stem}.mp4"
            video_path = video_dir / video_filename
            try:
                imageio.mimsave(video_path, frames, fps=fps)
                video_url = f"/videos/{video_filename}"
            except Exception as e:
                pass

            # Extract keyframes
            n_frames = len(frames)
            k_count = min(keyframes, n_frames)
            if k_count > 0:
                indices = np.linspace(0, n_frames - 1, k_count, dtype=int)
                for ki, idx in enumerate(indices):
                    k_filename = f"{video_stem}-frame-{ki}.jpg"
                    k_path = video_dir / k_filename
                    try:
                        imageio.imwrite(k_path, frames[idx])
                        keyframe_urls.append(f"/videos/{k_filename}")
                        keyframe_paths.append(str(k_path))
                    except Exception:
                        pass

            # Judge packet (telemetry-overlaid composites). Never fails the evaluation.
            try:
                from forge.judge_frames import build_judge_packet
                states = None
                if qpos_hist and len(qpos_hist) == len(frames):
                    states = {"qpos": np.asarray(qpos_hist), "qvel": np.asarray(qvel_hist)}
                judge_packet = build_judge_packet(environment_id, frames, tel_rows, video_dir, video_stem,
                                                  states=states)
                judge_packet["video_path"] = str(video_dir / f"{video_stem}.mp4") if video_url else None
                Path(judge_packet["packet_path"]).write_text(json.dumps(judge_packet, indent=1, default=float))
            except Exception as e:
                judge_packet_error = str(e)[:300]

    # Aggregate statistics
    fitness_vals = [ep["fitness"] for ep in episodes]
    env_returns = [ep["return_env"] for ep in episodes]
    shaped_returns = [ep["return_shaped"] for ep in episodes]
    lengths = [ep["length"] for ep in episodes]
    term_count = sum(1 for ep in episodes if ep["terminated"])

    return {
        "checkpoint_sha256": checkpoint_digest,
        "environment_id": environment_id,
        "algorithm_id": algorithm_id,
        "seeds": seeds,
        "episodes": episodes,
        "fitness_mean": round(float(np.mean(fitness_vals)), 4),
        "fitness_std": round(float(np.std(fitness_vals)), 4),
        "env_return_mean": round(float(np.mean(env_returns)), 4),
        "shaped_return_mean": round(float(np.mean(shaped_returns)), 4),
        "mean_return": round(float(np.mean(env_returns)), 4),
        "mean_fitness": round(float(np.mean(fitness_vals)), 4),
        "mean_shaped_return": round(float(np.mean(shaped_returns)), 4),
        "episode_length_mean": round(float(np.mean(lengths)), 4),
        "termination_rate": round(float(term_count / len(episodes)), 4),
        "video_url": video_url,
        "replay_url": video_url,
        "keyframe_urls": keyframe_urls,
        "keyframe_paths": keyframe_paths,
        "judge_packet_path": judge_packet.get("packet_path") if judge_packet else None,
        "judge_packet_images": [i["path"] for i in judge_packet["images"]] if judge_packet else [],
        "judge_packet_error": judge_packet_error,
        "evaluated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

