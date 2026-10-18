"""Real, durable humanoid standing study. Run from backend with -m scripts.humanoid_study."""
import argparse
import hashlib
import json
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from training.provenance import canonical_hash, execution_start, learner_identity
from training.run_artifacts import RunArtifacts
from policy_loop.study_statistics import summarize_condition, compare_conditions

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'output' / 'humanoid-standing'
CONDITIONS = {
    'baseline': {'norm_obs': False, 'norm_reward': False, 'randomize': False},
    'observation_normalization': {'norm_obs': True, 'norm_reward': False, 'randomize': False},
    'observation_reward_normalization': {'norm_obs': True, 'norm_reward': True, 'randomize': False},
    'domain_randomization': {'norm_obs': True, 'norm_reward': True, 'randomize': True},
}


def create_plan(steps=1048576, smoke=False):
    if steps < 4096 or steps % 4096:
        raise ValueError('Budget must be at least 4096 and aligned to n_envs * n_steps = 4096')
    settings = {'forward_reward_weight': 0., 'include_cinert_in_observation': False,
                'include_cvel_in_observation': False, 'include_qfrc_actuator_in_observation': False,
                'include_cfrc_ext_in_observation': False}
    def protocol(split, seeds, scales, force, noise):
        return {'revision': 'humanoid-standing-robustness-v1', 'split': split, 'seeds': seeds,
                'max_steps': 160 if smoke else 500, 'environment_kwargs': settings,
                'recovery_criterion': {'stable_steps': 20, 'max_torso_tilt_radians': .3, 'lateral_velocity_tolerance_m_per_second': .25, 'reference_window_steps': 20},
                'scenarios': [{'id': 'nominal'}, {'id': 'friction', 'friction_scale': scales[0]},
                              {'id': 'mass', 'mass_scale': scales[1]},
                              {'id': 'push', 'force_newtons': force, 'force_step': 100, 'force_duration_steps': 10},
                              {'id': 'noise', 'observation_noise_std': noise}]}
    return {'schema': 'rl-studio-standing-study/v1', 'purpose': 'smoke' if smoke else 'research',
            'steps': steps, 'training_seeds': [7, 17] if smoke else [7, 17, 29, 43, 61],
            'conditions': CONDITIONS, 'n_envs': 4,
            'ppo': {'n_steps': 1024, 'batch_size': 256, 'n_epochs': 5, 'learning_rate': .0003,
                    'gamma': .99, 'policy_kwargs': {'net_arch': [64, 64]}},
            'environment_kwargs': settings,
            'validation': protocol('validation', [101, 103] if smoke else [101, 103, 107, 109, 113], [.8, 1.1], 20, .01),
            'test': protocol('test', [211, 223] if smoke else [211, 223, 227, 229, 233], [.6, 1.2], 40, .02),
            'selection_rule': 'Highest validation mean native return among complete conditions; no test access before freeze.',
            'domain_randomization': {'mass_scale': [.9, 1.1], 'friction_scale': [.8, 1.2],
                                     'observation_noise_std': [0, .01], 'lateral_force_newtons': [-20, 20],
                                     'force_step': 100, 'force_duration_steps': 10},
            'limits': ['MuJoCo-only standing survival; no physical hardware validation.',
                       'Five training seeds is an initial allocation; large uncertainty requires a separately preregistered extension.']}


def verify_completed_run(directory, result, plan):
    if result.get('status') != 'completed':
        return False
    checkpoint = Path(directory) / 'checkpoint.zip'
    if result.get('plan_hash') != canonical_hash(plan) or not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != result.get('checkpoint_sha256'):
        raise ValueError('Completed run identity changed; refusing to reuse evidence')
    for episode in result.get('episodes', []):
        path = Path(directory) / 'validation-trajectories' / episode['trajectory_file']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != episode['trajectory_sha256']:
            raise ValueError('Recorded validation trajectory changed')
    return True


def _write(path, value):
    RunArtifacts._json(Path(path), value)


def _read_runs(root):
    return [json.loads(path.read_text()) for path in sorted(Path(root).glob('*/seed-*/result.json'))]


def write_report(root, plan):
    root = Path(root)
    runs = _read_runs(root)
    conditions = {}
    for condition in plan['conditions']:
        selected = [run for run in runs if run['condition'] == condition]
        conditions[condition] = summarize_condition(selected, plan['training_seeds'])
        conditions[condition]['robustness'] = {
            metric: summarize_condition(selected, plan['training_seeds'], metric)
            for metric in ('standing_duration_seconds', 'fell', 'task_completed', 'control_effort_integral')}
        conditions[condition]['scenarios'] = {}
        for scenario in plan['validation']['scenarios']:
            filtered = [{**run, 'episodes': [episode for episode in run.get('episodes', []) if episode['scenario_id'] == scenario['id']]} for run in selected]
            summary = summarize_condition(filtered, plan['training_seeds'])
            summary['robustness'] = {metric: summarize_condition(filtered, plan['training_seeds'], metric)
                                      for metric in ('standing_duration_seconds', 'fell', 'task_completed', 'control_effort_integral')}
            summary['recovery'] = [{'training_seed': run['training_seed'], 'evaluation_seed': episode['seed'],
                                    'recovered': episode.get('recovered'), 'disturbance_reached': episode.get('disturbance_reached'),
                                    'recovery_time_seconds': episode.get('recovery_time_seconds')}
                                   for run in filtered for episode in run.get('episodes', []) if scenario['id'] == 'push']
            conditions[condition]['scenarios'][scenario['id']] = summary
    cross_issues = []
    for key in ('contract_hash', 'plan_hash', 'actual_timesteps', 'evaluation_protocol_hash'):
        values = {run.get(key) for run in runs if run.get('status') == 'completed'}
        if None in values or len(values) > 1:
            cross_issues.append(f'Mismatched study-wide {key}')
    for summary in conditions.values():
        if cross_issues:
            summary['issues'].extend(cross_issues)
            summary['comparable'] = summary['claim_ready'] = False
    for name, summary in conditions.items():
        if name != 'baseline':
            summary['difference_from_baseline'] = compare_conditions(conditions['baseline'], summary)
    finished = len(runs) == len(plan['conditions']) * len(plan['training_seeds']) and all(run['status'] in {'completed', 'failed'} for run in runs)
    test_path = root / 'test-report.json'
    report = {'schema': 'rl-studio-standing-report/v1', 'study_id': root.name, 'plan_hash': canonical_hash(plan),
              'purpose': plan['purpose'], 'status': 'completed_with_failures' if finished and any(r['status'] == 'failed' for r in runs) else 'training_completed' if finished else 'incomplete',
              'updated_at': datetime.now(timezone.utc).isoformat(), 'plan': plan, 'runs': runs, 'conditions': conditions,
              'claim_ready': plan['purpose'] == 'research' and all(c['claim_ready'] for c in conditions.values()) and test_path.is_file(),
              'test_report': json.loads(test_path.read_text()) if test_path.is_file() else None,
              'historical_observation': {'baseline_return': 369.6, 'normalized_return': 1572.5,
                                         'training_seeds_per_condition': 1, 'evaluation_seeds': 5,
                                         'interpretation': 'Hypothesis-generating saved observations; not a controlled multi-seed result.'}}
    _write(root / 'report.json', report)
    return report


def train_run(root, plan, condition, seed, start):
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize
    from stable_baselines3.common.callbacks import BaseCallback
    from policy_loop.humanoid_robustness import ControlledHumanoid, evaluate_robustness
    torch.set_num_threads(1)
    directory = Path(root) / condition / f'seed-{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'result.json'
    if path.is_file():
        previous = json.loads(path.read_text())
        if verify_completed_run(directory, previous, plan):
            print(f'Reuse verified {condition} seed {seed}', flush=True)
            return
        # Retain incident evidence before restarting the entire seed; no hidden partial resume.
        attempts = directory / 'attempts'
        attempts.mkdir(exist_ok=True)
        shutil.copyfile(path, attempts / f'{time.time_ns()}.json')
    run = {'condition': condition, 'training_seed': seed, 'status': 'training', 'plan_hash': canonical_hash(plan),
           'contract_hash': canonical_hash({'ppo': plan['ppo'], 'steps': plan['steps'], 'n_envs': plan['n_envs'],
                                            'environment_kwargs': plan['environment_kwargs'], 'runtime': start['runtime'],
                                            'source_identity': start['source']['identity_sha256']}),
           'evaluation_protocol_hash': canonical_hash(plan['validation']), 'execution_start': start,
           'run_key': f'{condition}/seed-{seed}'}
    _write(path, run)
    mode = plan['conditions'][condition]
    def environment():
        return ControlledHumanoid(gym.make('Humanoid-v5', **plan['environment_kwargs']), randomize=mode['randomize'])
    env = make_vec_env(environment, n_envs=plan['n_envs'], seed=seed)
    if mode['norm_obs']:
        env = VecNormalize(env, norm_obs=True, norm_reward=mode['norm_reward'], clip_obs=10.)
    began = time.monotonic()
    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last = 0
        def _on_step(self):
            if self.num_timesteps - self.last >= 65536:
                self.last = self.num_timesteps
                print(f'{condition} seed={seed} steps={self.num_timesteps} elapsed={time.monotonic()-began:.1f}s', flush=True)
                run['actual_timesteps'] = self.num_timesteps
                run['elapsed_training_seconds'] = time.monotonic() - began
                _write(path, run)
            return True
    model = None
    try:
        model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0, **plan['ppo'])
        model.learn(total_timesteps=plan['steps'], callback=Progress())
        elapsed = time.monotonic() - began
        model.save(directory / 'weights.zip')
        identity = learner_identity(model)
        checkpoint = directory / 'checkpoint.zip'
        if mode['norm_obs']:
            env.save(str(directory / 'vecnormalize.pkl'))
            with zipfile.ZipFile(checkpoint, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.write(directory / 'weights.zip', 'model_weights.zip')
                bundle.writestr('observation-normalization.json', json.dumps({
                    **identity['normalization']['obs_rms'], 'epsilon': env.epsilon, 'clip_obs': env.clip_obs}))
                bundle.write(directory / 'vecnormalize.pkl', 'vecnormalize.pkl')
                bundle.writestr('normalization.json', json.dumps(identity['normalization']))
        else:
            shutil.copyfile(directory / 'weights.zip', checkpoint)
        run.update(status='evaluating', actual_timesteps=model.num_timesteps, execution_identity=identity,
                   elapsed_training_seconds=elapsed, training_steps_per_second=model.num_timesteps / elapsed,
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        _write(path, run)
        env.close()
        evaluation = evaluate_robustness(checkpoint, plan['validation'], directory / 'validation-trajectories')
        run.update(status='completed', episodes=evaluation['episodes'], robustness=evaluation)
        _write(path, run)
        with zipfile.ZipFile(directory / 'evidence.zip', 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr('plan.json', json.dumps(plan, indent=2))
            bundle.write(path, 'result.json')
            bundle.write(checkpoint, 'checkpoint.zip')
            for trajectory in (directory / 'validation-trajectories').glob('*.json'):
                bundle.write(trajectory, 'validation-trajectories/' + trajectory.name)
            bundle.writestr('README.md', 'Checkpoint re-evaluation is replay. Training reproduction is unverified. Source identity, patch, untracked source, runtime and effective parameters are in result.json.\n')
        register_policy(root, plan, run, directory)
        print(f'Completed {condition} seed {seed}: native validation return {sum(e["return"] for e in run["episodes"])/len(run["episodes"]):.2f}; {run["training_steps_per_second"]:.0f} steps/s', flush=True)
    except BaseException as error:
        run.update(status='failed', error=f'{type(error).__name__}: {error}',
                   execution_identity=learner_identity(model), elapsed_training_seconds=time.monotonic() - began)
        _write(path, run)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        print(run['error'], flush=True)
    finally:
        env.close()
        write_report(root, plan)


def register_policy(root, plan, run, directory):
    from core.config import MODEL_SAVE_PATH
    from database.policy_store import PolicyStore
    import statistics
    key = f'{Path(root).name}-{run["condition"]}-{run["training_seed"]}'
    identifier = 'pol_' + hashlib.sha256(key.encode()).hexdigest()[:12]
    store = PolicyStore()
    if store.get(identifier):
        return
    checkpoint = Path(MODEL_SAVE_PATH).resolve() / (key + '.zip')
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(directory / 'checkpoint.zip', checkpoint)
    nominal = [ep for ep in run['episodes'] if ep['scenario_id'] == 'nominal']
    estimate = statistics.mean(ep['return'] for ep in nominal)
    # This interval is evaluation-only; the UI labels it explicitly.
    count = len(nominal)
    critical = 12.706 if count == 2 else 2.776 if count == 5 else 1.96
    margin = critical * statistics.stdev(ep['return'] for ep in nominal) / count ** .5
    now = datetime.now(timezone.utc).isoformat()
    run_plan = {'environment_kwargs': plan['environment_kwargs'], 'training': {
        'seed': run['training_seed'], 'actual_timesteps': run['actual_timesteps'],
        'hyperparameters': run['execution_identity']['effective_parameters']},
        'evaluation': {'protocol_revision': 'humanoid-deterministic-v1', 'seeds': plan['validation']['seeds'],
                       'threshold': 1000, 'max_steps': plan['validation']['max_steps']}}
    evaluation = {'gate_decision': 'passed' if estimate >= 1000 else 'failed', 'primary_metric': 'mean_episode_return',
                  'estimate': estimate, 'confidence_interval': {'lower': estimate-margin, 'upper': estimate+margin, 'level': .95},
                  'threshold': 1000, 'planned_seeds': count, 'completed_seeds': count,
                  'protocol_revision': 'humanoid-deterministic-v1', 'evaluated_at': now}
    source = {'experiment_id': key, 'run_id': key, 'checkpoint_path': checkpoint.name,
              'checkpoint_digest': run['checkpoint_sha256'], 'config_hash': run['plan_hash'],
              'git_revision': run['execution_start']['source']['git_revision'], 'reward_revision': 'gymnasium-humanoid-standing-v1',
              'study_id': Path(root).name, 'run_key': run['run_key']}
    store.create({'id': identifier, 'slug': key.replace('_', '-'), 'name': f'Standing · {run["condition"].replace("_", " ")} · seed {run["training_seed"]}',
                  'task_summary': 'Local controlled MuJoCo humanoid standing study; validation checkpoint.',
                  'skill_id': key, 'environment': {'id': 'Humanoid-v5', 'revision': run['execution_start']['runtime']['dependencies']['gymnasium']},
                  'algorithm': {'id': 'PPO', 'revision': run['execution_start']['runtime']['dependencies']['stable-baselines3']},
                  'visibility': 'private', 'verification_status': 'reference', 'created_at': now, 'updated_at': now,
                  'latest_revision': {'id': 'rev_' + identifier[4:], 'version': 1, 'promoted_at': now,
                  'evidence_provenance': 'local_training_evaluation', 'source': source, 'run_plan': run_plan,
                  'execution_start': run['execution_start'], 'execution_identity': run['execution_identity'],
                  'robustness': run['robustness'], 'model': {'format': 'rl-studio-sb3-package' if plan['conditions'][run['condition']]['norm_obs'] else 'stable-baselines3-zip',
                  'framework': 'Stable-Baselines3', 'framework_version': run['execution_start']['runtime']['dependencies']['stable-baselines3']},
                  'spaces': {'observation': 'Humanoid-v5 reduced observation', 'action': '17 actuator commands', 'action_meanings': ['joint control']},
                  'normalization': {'observations': 'frozen packaged statistics' if plan['conditions'][run['condition']]['norm_obs'] else 'none',
                  'rewards': 'normalized during training' if plan['conditions'][run['condition']]['norm_reward'] else 'none', 'actions': 'native action bounds'},
                  'seed_set': plan['validation']['seeds'], 'evaluation': evaluation,
                  'compatibility': {'runtimes': ['Gymnasium + MuJoCo + SB3; versions in execution provenance'], 'onnx_status': 'not_exported'},
                  'known_limitations': ['Simulation only.', 'One training seed for this checkpoint; study report compares independent training seeds.',
                  'Smoke' if plan['purpose'] == 'smoke' else 'Research', 'Checkpoint replay is not training reproduction.'],
                  'bundle': {'format': 'rl-studio-reproducibility-zip-v1', 'contents': ['checkpoint', 'effective configuration', 'source patch and untracked source', 'normalization', 'robustness report', 'recorded trajectories']}}})


def finalize(root, plan):
    from policy_loop.humanoid_robustness import evaluate_robustness
    report = write_report(root, plan)
    if report['status'] != 'training_completed':
        raise ValueError('All preregistered training runs must complete before test access')
    selection = Path(root) / 'selection.json'
    if not selection.exists():
        candidates = [(item['estimate'], name) for name, item in report['conditions'].items() if item['comparable'] and item['estimate'] is not None]
        selected = max(candidates)[1]
        _write(selection, {'selected_condition': selected, 'rule': plan['selection_rule'],
                           'plan_hash': canonical_hash(plan), 'frozen_at': datetime.now(timezone.utc).isoformat()})
    frozen = json.loads(selection.read_text())
    if frozen['plan_hash'] != canonical_hash(plan):
        raise ValueError('Selection plan changed after freeze')
    results = []
    for run in report['runs']:
        directory = Path(root) / run['run_key']
        verify_completed_run(directory, run, plan)
        path = directory / 'test.json'
        if path.exists():
            evaluation = json.loads(path.read_text())
            if evaluation['checkpoint_sha256'] != run['checkpoint_sha256'] or evaluation['protocol_hash'] != canonical_hash(plan['test']):
                raise ValueError('Test identity changed')
        else:
            evaluation = evaluate_robustness(directory / 'checkpoint.zip', plan['test'], directory / 'test-trajectories')
            _write(path, evaluation)
        results.append({**run, 'episodes': evaluation['episodes'], 'evaluation_protocol_hash': evaluation['protocol_hash']})
    _write(Path(root) / 'test-report.json', {'selection': frozen, 'protocol': plan['test'],
        'conditions': {name: summarize_condition([run for run in results if run['condition'] == name], plan['training_seeds']) for name in plan['conditions']},
        'runs': [{'condition': run['condition'], 'training_seed': run['training_seed'], 'checkpoint_sha256': run['checkpoint_sha256'], 'episodes': run['episodes']} for run in results]})
    write_report(root, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['init', 'train', 'finalize', 'report'])
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--steps', type=int, default=1048576)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    plan_path = args.root / 'plan.json'
    if args.command == 'init':
        if plan_path.exists():
            raise ValueError('Plan already exists; choose a new study directory to change protocol')
        _write(plan_path, create_plan(args.steps, args.smoke))
        write_report(args.root, json.loads(plan_path.read_text()))
        return
    plan = json.loads(plan_path.read_text())
    if args.command == 'train':
        if (args.root / 'selection.json').exists():
            raise ValueError('Test selection is frozen; create a separate study to retrain')
        start = execution_start()
        for condition in plan['conditions']:
            for seed in plan['training_seeds']:
                train_run(args.root, plan, condition, seed, start)
    elif args.command == 'finalize':
        finalize(args.root, plan)
    else:
        report = write_report(args.root, plan)
        print(json.dumps({'status': report['status'], 'claim_ready': report['claim_ready'], 'conditions': report['conditions']}, indent=2))


if __name__ == '__main__':
    main()
