"""Execution identity captured from the running learner and source checkout."""
import hashlib
import importlib.metadata
import inspect
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SOURCE_SUFFIXES = {'.py', '.ts', '.tsx', '.js', '.mjs', '.css', '.html', '.md', '.toml', '.yaml', '.yml', '.txt'}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def capture_source(root=None):
    root = Path(root or Path(__file__).resolve().parents[2])
    def git(*args):
        result = subprocess.run(['git', '-C', str(root), *args], capture_output=True, check=True)
        return result.stdout.decode('utf-8', errors='replace')
    try:
        revision = git('rev-parse', 'HEAD').strip()
        patch = git('diff', 'HEAD', '--binary')
        untracked = {}
        omitted = []
        for name in git('ls-files', '--others', '--exclude-standard', '-z').split('\0'):
            if not name:
                continue
            path = root / name
            if path.suffix in SOURCE_SUFFIXES and not path.is_symlink() and path.stat().st_size <= 2_000_000:
                untracked[name] = path.read_text(encoding='utf-8')
            else:
                omitted.append(name)
        identity = dict(git_revision=revision, patch=patch, untracked_source=untracked)
        return {**identity, 'identity_sha256': canonical_hash(identity),
                'dirty': bool(patch or untracked or omitted), 'omitted_untracked': omitted,
                'scope': 'HEAD plus tracked binary patch and untracked source; ignored files and omitted paths are not captured'}
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        return {'git_revision': None, 'dirty': None, 'identity_sha256': None, 'error': str(error)}


def runtime_identity():
    versions = {}
    for package in ('stable-baselines3', 'gymnasium', 'mujoco', 'torch', 'numpy', 'scipy', 'cloudpickle'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {'python': platform.python_version(), 'platform': platform.platform(), 'dependencies': versions}


def _safe(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if inspect.isclass(value):
        return f'{value.__module__}.{value.__qualname__}'
    if type(value).__module__ == 'stable_baselines3.common.utils':
        if type(value).__name__ == 'ConstantSchedule':
            return float(value.val)
        if type(value).__name__ == 'FloatSchedule':
            return _safe(value.value_schedule)
        if type(value).__name__ == 'LinearSchedule':
            return {'schedule': 'linear', 'start': float(value.start), 'end': float(value.end), 'end_fraction': float(value.end_fraction)}
    if callable(value):
        return {'callable': f'{getattr(value, "__module__", type(value).__module__)}.{getattr(value, "__qualname__", type(value).__name__)}',
                'reconstructable_from_json': False}
    return str(value)


def learner_identity(model):
    if model is None:
        return {'actual_timesteps': None, 'effective_parameters': None, 'normalization': None}
    parameters = {}
    for cls in reversed(type(model).__mro__):
        try:
            signature = inspect.signature(cls.__init__)
        except (TypeError, ValueError):
            continue
        for name in signature.parameters:
            if name not in {'self', 'env', 'policy', 'args', 'kwargs', '_init_setup_model'} and hasattr(model, name):
                parameters[name] = _safe(getattr(model, name))
    parameters['policy_class'] = _safe(getattr(model, 'policy_class', None))
    parameters['device'] = str(getattr(model, 'device', 'unknown'))
    normalization = {'observations': 'none', 'rewards': 'none'}
    getter = getattr(model, 'get_vec_normalize_env', None)
    env = getter() if callable(getter) else None
    if env is not None:
        def rms(stats):
            if isinstance(stats, dict):
                return {key: rms(item) for key, item in stats.items()}
            return {'mean': stats.mean.tolist(), 'var': stats.var.tolist(), 'count': float(stats.count)}
        normalization = {'observations': bool(env.norm_obs), 'rewards': bool(env.norm_reward),
                         'obs_rms': rms(env.obs_rms) if env.norm_obs else None,
                         'ret_rms': rms(env.ret_rms), 'epsilon': float(env.epsilon),
                         'clip_obs': float(env.clip_obs), 'clip_reward': float(env.clip_reward),
                         'gamma': float(env.gamma), 'training': bool(env.training)}
    environment = None
    vector = model.get_env() if hasattr(model, 'get_env') else None
    envs = getattr(vector, 'envs', None) if vector is not None else None
    if envs:
        env = envs[0]
        spec = getattr(env.unwrapped, 'spec', None)
        environment = {'id': getattr(spec, 'id', None), 'kwargs': _safe(getattr(spec, 'kwargs', {})),
                       'wrappers': [], 'reward_definition': None}
        current = env
        while current is not None:
            environment['wrappers'].append(_safe(type(current)))
            reward = vars(current).get('reward_policy')
            if reward is not None and hasattr(reward, 'to_dict'):
                environment['reward_definition'] = reward.to_dict()
                environment['reward_definition_sha256'] = canonical_hash(reward.to_dict())
            current = vars(current).get('env')
    return {'environment': environment, 'algorithm_class': _safe(type(model)), 'actual_timesteps': int(model.num_timesteps),
            'effective_parameters': parameters, 'normalization': normalization}


def execution_start():
    return {'captured_at': datetime.now(timezone.utc).isoformat(), 'source': capture_source(), 'runtime': runtime_identity()}
