"""Measure isolated CPU reproduction, reload, exit status and monitoring overhead."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def worker(root, steps, seed, telemetry=False, reload=False):
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from training.provenance import learner_identity, runtime_identity, canonical_hash
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root.mkdir(parents=True, exist_ok=True)
    env = gym.make('CartPole-v1')
    callback = None
    messages = []
    try:
        if reload:
            model = PPO.load(str(root / 'checkpoint.zip'), device='cpu')
            elapsed = 0.
        else:
            model = PPO('MlpPolicy', env, seed=seed, device='cpu', n_steps=64, batch_size=64, n_epochs=2)
            if telemetry:
                from training.algorithm_manager import WebSocketCallback
                callback = WebSocketCallback(lambda message: messages.append(len(message)), 'benchmark',
                                             total_timesteps=steps, update_frequency=100,
                                             algorithm_name='PPO', environment_id='CartPole-v1', run_id='benchmark')
            began = time.perf_counter()
            model.learn(steps, callback=callback)
            elapsed = time.perf_counter() - began
            model.save(root / 'checkpoint.zip')
        state_hash = hashlib.sha256()
        for name, tensor in sorted(model.policy.state_dict().items()):
            state_hash.update(name.encode())
            state_hash.update(tensor.detach().cpu().numpy().tobytes())
        observation, _ = env.reset(seed=211)
        trajectory = []
        for step in range(200):
            action, _ = model.predict(observation, deterministic=True)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            trajectory.append({'observation': observation.tolist(), 'action': int(action), 'reward': reward,
                               'next_observation': next_observation.tolist(), 'terminated': terminated, 'truncated': truncated})
            observation = next_observation
            if terminated or truncated:
                break
        result = {'seed': seed, 'requested_steps': steps, 'actual_steps': model.num_timesteps,
                  'policy_parameters_sha256': state_hash.hexdigest(), 'trajectory_sha256': canonical_hash(trajectory),
                  'elapsed_seconds': elapsed, 'steps_per_second': model.num_timesteps / elapsed if elapsed else None,
                  'telemetry_enabled': telemetry, 'telemetry_messages': len(messages),
                  'effective_parameters': learner_identity(model), 'runtime': runtime_identity(),
                  'trajectory': trajectory}
        (root / ('reload.json' if reload else 'result.json')).write_text(json.dumps(result, indent=2))
    finally:
        env.close()


def run_checks(root, steps=8192, repetitions=3):
    root.mkdir(parents=True, exist_ok=True)
    exits = []
    def execute(directory, seed=17, telemetry=False, reload=False):
        directory.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, '-m', 'scripts.verify_operations', 'worker', '--root', str(directory), '--steps', str(steps), '--seed', str(seed)]
        if telemetry:
            args.append('--telemetry')
        if reload:
            args.append('--reload')
        process = subprocess.run(args, capture_output=True, text=True, timeout=120,
                                 cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, MPLCONFIGDIR=str(root / 'matplotlib')))
        exits.append(process.returncode)
        (directory / ('reload-process.log' if reload else 'process.log')).write_text(process.stdout + process.stderr)
        if process.returncode != 0:
            raise RuntimeError(f'Operational check process exited {process.returncode}; inspect {directory}')
        result = json.loads((directory / ('reload.json' if reload else 'result.json')).read_text())
        result.pop('trajectory')
        return result
    first = execute(root / 'first')
    second = execute(root / 'retrained')
    loaded = execute(root / 'first', reload=True)
    measurements = []
    for index in range(repetitions):
        pair = {}
        # Alternate ordering to reduce systematic warmup/thermal bias.
        for enabled in ([False, True] if index % 2 == 0 else [True, False]):
            pair['enabled' if enabled else 'disabled'] = execute(root / f'pair-{index}-{int(enabled)}', seed=31+index, telemetry=enabled)
        pair['overhead_fraction'] = pair['enabled']['elapsed_seconds'] / pair['disabled']['elapsed_seconds'] - 1
        pair['matched_policy_parameters'] = pair['enabled']['policy_parameters_sha256'] == pair['disabled']['policy_parameters_sha256']
        measurements.append(pair)
    report = {'schema': 'rl-studio-operational-evidence/v1', 'runtime': first['runtime'],
              'fresh_training_reproduction': {'scope': 'CartPole-v1 PPO CPU on this runtime only',
                'matched_policy_parameters': first['policy_parameters_sha256'] == second['policy_parameters_sha256'],
                'matched_evaluation_trajectory': first['trajectory_sha256'] == second['trajectory_sha256'],
                'actual_steps': first['actual_steps'], 'effective_parameters': first['effective_parameters']},
              'restart_recovery': {'matched_trajectory': first['trajectory_sha256'] == loaded['trajectory_sha256'],
                                   'matched_policy_parameters': first['policy_parameters_sha256'] == loaded['policy_parameters_sha256']},
              'clean_shutdown': {'all_processes_exited_zero': all(code == 0 for code in exits), 'process_exit_codes': exits},
              'monitoring': {'paired_measurements': measurements,
                             'median_overhead_fraction': statistics.median(pair['overhead_fraction'] for pair in measurements),
                             'callback': 'Production WebSocketCallback with in-process message sink and loop trace; update_frequency=100'},
              'limits': ['CPU single-process measurements on this machine only.',
                         'No network transport, GPU scaling or concurrent-worker scalability claim.',
                         'CartPole training reproduction does not verify humanoid training reproduction.']}
    (root / 'report.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['worker', 'check'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--telemetry', action='store_true')
    parser.add_argument('--reload', action='store_true')
    args = parser.parse_args()
    if args.command == 'worker':
        worker(args.root, args.steps, args.seed, args.telemetry, args.reload)
    else:
        run_checks(args.root, args.steps, args.repetitions)


if __name__ == '__main__':
    main()
