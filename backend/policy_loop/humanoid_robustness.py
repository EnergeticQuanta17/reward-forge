"""Controlled simulation perturbations and trajectory-backed standing metrics."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from training.provenance import canonical_hash


class ControlledHumanoid(gym.Wrapper):
    def __init__(self, env, scenario=None, randomize=False):
        super().__init__(env)
        self.scenario = dict(scenario or {})
        self.randomize = randomize
        self.mass = self.unwrapped.model.body_mass.copy()
        self.inertia = self.unwrapped.model.body_inertia.copy()
        self.friction = self.unwrapped.model.geom_friction.copy()
        self.step_index = 0

    def reset(self, *, seed=None, options=None):
        self.unwrapped.model.body_mass[:] = self.mass
        self.unwrapped.model.body_inertia[:] = self.inertia
        self.unwrapped.model.geom_friction[:] = self.friction
        mujoco.mj_setConst(self.unwrapped.model, self.unwrapped.data)
        observation, info = self.env.reset(seed=seed, options=options)
        qpos, qvel = self.unwrapped.data.qpos.copy(), self.unwrapped.data.qvel.copy()
        rng = self.unwrapped.np_random
        scenario = dict(self.scenario)
        if self.randomize:
            scenario.update(mass_scale=float(rng.uniform(.9, 1.1)),
                            friction_scale=float(rng.uniform(.8, 1.2)),
                            observation_noise_std=float(rng.uniform(0, .01)),
                            force_newtons=float(rng.uniform(-20, 20)), force_step=100, force_duration_steps=10)
        self.active_scenario = scenario
        mass_scale = float(scenario.get('mass_scale', 1))
        self.unwrapped.model.body_mass[:] = self.mass * mass_scale
        self.unwrapped.model.body_inertia[:] = self.inertia * mass_scale
        self.unwrapped.model.geom_friction[:] = self.friction
        # Vary sliding friction only; torsional/rolling coefficients stay fixed.
        self.unwrapped.model.geom_friction[:, 0] *= float(scenario.get('friction_scale', 1))
        mujoco.mj_setConst(self.unwrapped.model, self.unwrapped.data)
        self.unwrapped.set_state(qpos, qvel)
        observation = self.unwrapped._get_obs()
        self.unwrapped.data.xfrc_applied[:] = 0
        self.step_index = 0
        return self._noise(observation), info

    def _noise(self, observation):
        std = float(self.active_scenario.get('observation_noise_std', 0))
        return (observation + self.unwrapped.np_random.normal(0, std, observation.shape)).astype(observation.dtype) if std else observation

    def step(self, action):
        scenario = self.active_scenario
        start = int(scenario.get('force_step', 100))
        duration = int(scenario.get('force_duration_steps', 10))
        self.unwrapped.data.xfrc_applied[:] = 0
        if start <= self.step_index < start + duration:
            # World-frame lateral force on torso; N, held for declared control steps.
            torso = mujoco.mj_name2id(self.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
            self.unwrapped.data.xfrc_applied[torso, 1] = float(scenario.get('force_newtons', 0))
        result = self.env.step(action)
        self.step_index += 1
        return self._noise(result[0]), *result[1:]


def recovery_time(healthy, force_step, force_duration, dt, stable_steps=20):
    end = force_step + force_duration
    if len(healthy) < end + stable_steps:
        return None
    for start in range(end, len(healthy) - stable_steps + 1):
        if all(healthy[start:start + stable_steps]):
            return (start - end) * dt
    return None


def load_policy(checkpoint):
    from stable_baselines3 import PPO
    with zipfile.ZipFile(checkpoint) as archive:
        normalization = json.loads(archive.read('observation-normalization.json')) if 'observation-normalization.json' in archive.namelist() else None
        model = PPO.load(io.BytesIO(archive.read('model_weights.zip')), device='cpu') if 'model_weights.zip' in archive.namelist() else PPO.load(str(checkpoint), device='cpu')
    return model, normalization


def policy_input(observation, normalization):
    if not normalization:
        return observation
    return np.clip((observation - np.asarray(normalization['mean'])) /
                   np.sqrt(np.asarray(normalization['var']) + normalization['epsilon']),
                   -normalization['clip_obs'], normalization['clip_obs']).astype(np.float32)


def evaluate_robustness(checkpoint, protocol, trajectory_dir):
    checkpoint, trajectory_dir = Path(checkpoint), Path(trajectory_dir)
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    model, normalization = load_policy(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    episodes = []
    for scenario_index, scenario in enumerate(protocol['scenarios']):
        for seed in protocol['seeds']:
            env = ControlledHumanoid(gym.make('Humanoid-v5', **protocol['environment_kwargs']), scenario)
            samples, health, stability = [], [], []
            lateral_before_push = []
            effort, total_return = 0., 0.
            terminated = truncated = False
            try:
                observation, _ = env.reset(seed=seed)
                dt = float(env.unwrapped.dt)
                for step in range(protocol['max_steps']):
                    observed = policy_input(observation, normalization)
                    action, _ = model.predict(observed, deterministic=True)
                    next_observation, reward, terminated, truncated, _ = env.step(action)
                    data = env.unwrapped.data
                    z = float(data.qpos[2])
                    # Standing criterion matches Humanoid-v5 healthy-height interval.
                    healthy = bool(env.unwrapped.is_healthy)
                    health.append(healthy)
                    torso = mujoco.mj_name2id(env.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
                    tilt = float(np.arccos(np.clip(data.xmat[torso, 8], -1, 1)))
                    lateral_speed = float(data.qvel[1])
                    if step < int(scenario.get('force_step', 100)):
                        lateral_before_push.append(lateral_speed)
                    reference_speed = float(np.mean(lateral_before_push[-20:])) if lateral_before_push else 0.
                    stable = healthy and tilt <= .3 and abs(lateral_speed - reference_speed) <= .25
                    stability.append(bool(stable))
                    effort += float(np.square(data.ctrl).sum()) * dt
                    total_return += float(reward)
                    samples.append({'step': step, 'observation': observation.tolist(),
                                    'policy_observation': observed.tolist(), 'action': action.tolist(),
                                    'applied_control': data.ctrl.tolist(), 'reward': float(reward),
                                    'next_observation': next_observation.tolist(), 'height_m': z,
                                    'qpos': data.qpos.tolist(), 'qvel': data.qvel.tolist(),
                                    'healthy': healthy, 'torso_tilt_radians': tilt, 'lateral_velocity_m_per_second': lateral_speed,
                                    'recovery_reference_lateral_velocity': reference_speed, 'recovery_stable': bool(stable), 'terminated': bool(terminated), 'truncated': bool(truncated),
                                    'applied_force_newtons': data.xfrc_applied.tolist()})
                    observation = next_observation
                    if terminated or truncated:
                        break
                push = bool(scenario.get('force_newtons', 0))
                recover = recovery_time(stability, int(scenario.get('force_step', 100)), int(scenario.get('force_duration_steps', 10)), dt) if push else None
                filename = f'scenario-{scenario_index}-seed-{seed}.json'
                trajectory = {'checkpoint_sha256': digest, 'protocol_hash': canonical_hash(protocol),
                              'scenario': scenario, 'evaluation_seed': seed, 'normalization': normalization, 'samples': samples}
                encoded = json.dumps(trajectory, allow_nan=False).encode()
                (trajectory_dir / filename).write_bytes(encoded)
                episodes.append({'scenario_id': scenario['id'], 'seed': seed, 'return': total_return,
                                 'length': len(samples), 'standing_duration_seconds': sum(health) * dt,
                                 'fell': bool(terminated and not health[-1]),
                                 'task_completed': len(samples) == protocol['max_steps'] and all(health),
                                 'recovery_time_seconds': recover, 'recovered': recover is not None if push else None,
                                 'disturbance_reached': len(samples) > int(scenario.get('force_step', 100)) if push else None,
                                 'control_effort_integral': effort,
                                 'termination': 'terminated' if terminated else 'truncated' if truncated else 'protocol_horizon',
                                 'trajectory_file': filename, 'trajectory_sha256': hashlib.sha256(encoded).hexdigest()})
            finally:
                env.close()
    return {'schema': 'rl-studio-humanoid-robustness/v1', 'checkpoint_sha256': digest,
            'protocol': protocol, 'protocol_hash': canonical_hash(protocol), 'episodes': episodes,
            'metric_definitions': {'standing_duration_seconds': 'sum of healthy control steps times env.dt; healthy-height criterion',
                                   'task_completed': 'healthy for every step through the declared horizon; standing survival only',
                                   'recovery_time_seconds': 'delay after force ends until 20 consecutive healthy steps with torso tilt <= 0.3 radians and lateral velocity within 0.25 m/s of pre-push 20-step mean; null means unrecovered or not applicable',
                                   'control_effort_integral': 'integral sum(ctrl squared) dt; actuator-command squared seconds, not energy'},
            'limitations': ['MuJoCo simulation only; no physical robot validation.',
                            'Healthy height does not certify a stable gait or zero drift.',
                            'Recovery is upright posture and bounded lateral velocity, not return to original position.']}
