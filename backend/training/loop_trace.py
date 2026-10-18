"""Bounded, JSON-safe samples from SB3's actual environment transitions."""
import math
import threading
import numpy as np


def scalar(value):
    number = float(value)
    return number if math.isfinite(number) else None


def tensor(value):
    if isinstance(value, dict):
        return {key: tensor(item) for key, item in value.items()}
    array = np.asarray(value)
    # SB3 callback values carry a leading vector-environment dimension.
    array = array[0] if array.ndim else array
    flat = array.reshape(-1)
    return {'dtype': str(array.dtype), 'shape': list(array.shape),
            'values': [scalar(item) for item in flat[:64]], 'preview': flat.size > 64}


class LoopTrace:
    def __init__(self, session_id, run_id, environment_id, algorithm, limit=512):
        self.metadata = dict(session_id=session_id, run_id=run_id, environment_id=environment_id,
                             algorithm_name=algorithm, source='training', sampling='First 64 steps, then every 100th step; at most 512 samples. Environment index 0.')
        self.limit = limit
        self.samples = []
        self.lock = threading.Lock()

    def capture(self, observation, local, episode, step, update=None):
        with self.lock:
            if len(self.samples) >= self.limit or (step > 64 and step % 100):
                return
            if observation is None or 'new_obs' not in local or 'actions' not in local:
                return
            done = bool(local.get('dones', [False])[0])
            info = local.get('infos', [{}])[0]
            next_obs = local['new_obs']
            if done:
                # VecEnv auto-resets; do not present the reset state as the terminal state.
                if 'terminal_observation' not in info:
                    next_obs = None
                else:
                    terminal = info['terminal_observation']
                    next_obs = {k: np.expand_dims(v, 0) for k, v in terminal.items()} if isinstance(terminal, dict) else np.expand_dims(terminal, 0)
            truncated = bool(done and info.get('TimeLimit.truncated', False))
            stats = {key: scalar(value) for key, value in (update or {}).items()
                     if key.startswith('train/') and isinstance(value, (int, float, np.number))}
            self.samples.append(dict(episode=episode, step=step,
                observation=tensor(observation), action=tensor(local.get('clipped_actions', local['actions'])),
                next_observation=tensor(next_obs) if next_obs is not None else None,
                reward=scalar(local.get('rewards', [0])[0]), terminated=done and not truncated,
                truncated=truncated, update=stats,
                update_note='Most recently logged learner statistics; not necessarily an update at this step.'))

    def snapshot(self):
        with self.lock:
            return dict(self.metadata, samples=list(self.samples))
