"""Loop samples must describe the applied transition, including terminal states."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

class LoopTraceTests(unittest.TestCase):
    def test_capture_uses_applied_action_and_terminal_observation(self):
        from training.loop_trace import LoopTrace
        trace = LoopTrace('s', 'r', 'Pendulum-v1', 'PPO', limit=2)
        trace.capture(np.array([[1., 0., .2]], dtype=np.float32), {
            'actions': np.array([[3.]], dtype=np.float32),
            'clipped_actions': np.array([[2.]], dtype=np.float32),
            'new_obs': np.array([[1., 0., 0.]], dtype=np.float32),
            'rewards': np.array([-1.25]), 'dones': np.array([True]),
            'infos': [{'terminal_observation': np.array([.9, .1, .4]), 'TimeLimit.truncated': True}],
        }, episode=1, step=3, update={'train/loss': .5})
        sample = trace.snapshot()['samples'][0]
        self.assertEqual(sample['action']['values'], [2.])
        self.assertEqual(sample['observation']['shape'], [3])
        self.assertEqual(sample['next_observation']['values'], [.9, .1, .4])
        self.assertEqual(sample['reward'], -1.25)
        self.assertTrue(sample['truncated'])
        self.assertFalse(sample['terminated'])
        self.assertEqual(sample['update']['train/loss'], .5)
        json.dumps(trace.snapshot(), allow_nan=False)

    def test_samples_are_bounded_and_large_tensors_are_labeled_previews(self):
        from training.loop_trace import LoopTrace
        trace = LoopTrace('s', 'r', 'ImageEnv', 'DQN', limit=2)
        for step in range(1, 100):
            trace.capture(np.zeros((1, 3000)), {'actions': np.array([1]), 'new_obs': np.ones((1, 3000)), 'rewards': [float('nan')], 'dones': [False], 'infos': [{}]}, 1, step)
        samples = trace.snapshot()['samples']
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]['observation']['shape'], [3000])
        self.assertTrue(samples[0]['observation']['preview'])
        self.assertLessEqual(len(samples[0]['observation']['values']), 64)
        self.assertIsNone(samples[0]['reward'])
        json.dumps(trace.snapshot(), allow_nan=False)

    def test_recorded_trace_survives_restart_and_old_runs_remain_selectable(self):
        from training.run_artifacts import RunArtifacts
        with tempfile.TemporaryDirectory() as root:
            store = RunArtifacts(root)
            save = lambda path: Path(path + '.zip').write_bytes(b'model')
            store.save('s', 'old', save, {'environment_id': 'Pendulum-v1'}, {})
            store.save('s', 'new', save, {'environment_id': 'Pendulum-v1'}, {}, trace={'samples': [{'step': 1}]})
            restarted = RunArtifacts(root)
            self.assertIsNone(restarted.get('s', 'old')['trace_url'])
            self.assertTrue(restarted.get('s', 'new')['trace_url'])
            self.assertEqual(json.loads(restarted.file('s', 'new', 'trace.json').read_text())['samples'][0]['step'], 1)
            self.assertEqual({r['run_id'] for r in restarted.list_runs()}, {'old', 'new'})

class LoopTraceRouteTests(unittest.TestCase):
    def test_live_and_recorded_runs_are_distinct_and_trace_is_run_scoped(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.api import sessions
        from training.loop_trace import LoopTrace
        from training.run_artifacts import RunArtifacts
        from types import SimpleNamespace
        from unittest.mock import patch
        live = LoopTrace('s', 'live-run', 'Pendulum-v1', 'PPO')
        manager = SimpleNamespace(algorithm_manager=SimpleNamespace(_session_callbacks={'s': SimpleNamespace(loop_trace=live)}),
                                  active_sessions={'s': SimpleNamespace(run_id='live-run', state=SimpleNamespace(value='training'))})
        with tempfile.TemporaryDirectory() as root:
            store = RunArtifacts(root)
            store.save('s', 'old-run', lambda path: Path(path + '.zip').write_bytes(b'model'), {'environment_id': 'Pendulum-v1'}, {})
            app = FastAPI()
            app.include_router(sessions.router)
            with patch.object(sessions.state, 'rl_manager', manager), patch.object(sessions, 'RunArtifacts', lambda: store):
                client = TestClient(app)
                listing = client.get('/loop-traces')
                self.assertEqual(listing.status_code, 200)
                self.assertEqual({r['run_id'] for r in listing.json()['runs']}, {'old-run', 'live-run'})
                self.assertEqual(client.get('/sessions/s/runs/live-run/trace').json()['source'], 'training')
                self.assertEqual(client.get('/sessions/s/runs/wrong/trace').status_code, 404)

class LoopTraceTrainingTests(unittest.TestCase):
    def test_actual_ppo_callback_records_coherent_terminal_transitions(self):
        import gymnasium as gym
        from stable_baselines3 import PPO
        from training.algorithm_manager import AlgorithmManager
        env = gym.make('Pendulum-v1', max_episode_steps=4)
        try:
            model = PPO('MlpPolicy', env, n_steps=8, batch_size=8, n_epochs=1, device='cpu', seed=5)
            manager = object.__new__(AlgorithmManager)
            manager.active_models = {'actual-session': model}
            manager._session_callbacks = {}
            manager._session_metrics = {}
            manager.session_training_data = {}
            manager.train_algorithm('actual-session', 16, lambda *args: None, update_frequency=1000,
                                    run_id='actual-run', environment_id='Pendulum-v1')
            callback = manager.get_callback('actual-session')
            trace = callback.loop_trace.snapshot()
            self.assertEqual(trace['run_id'], 'actual-run')
            self.assertEqual(len(trace['samples']), 16)
            first = trace['samples'][0]
            self.assertEqual(first['observation']['shape'], [3])
            self.assertEqual(first['action']['shape'], [1])
            self.assertTrue(-2 <= first['action']['values'][0] <= 2)
            self.assertEqual(first['next_observation'], trace['samples'][1]['observation'])
            terminal = trace['samples'][3]
            self.assertTrue(terminal['truncated'])
            self.assertFalse(terminal['terminated'])
            self.assertEqual(trace['samples'][4]['episode'], 2)
            self.assertTrue(trace['samples'][-1]['update'])
            json.dumps(trace, allow_nan=False)
            from training import rl_manager as module
            from training.run_artifacts import RunArtifacts
            from types import SimpleNamespace
            from datetime import datetime
            from unittest.mock import patch
            owner = object.__new__(module.RLManager)
            owner.algorithm_manager = manager
            owner.active_sessions = {'actual-session': SimpleNamespace(
                environment_id='Pendulum-v1', algorithm_name='PPO', hyperparameters={}, total_timesteps=16,
                max_episodes=None, reward_policy_id=None, success_threshold=None,
                state=module.TrainingState.COMPLETED, created_at=datetime.now(), run_id='actual-run')}
            owner.get_session_summary = lambda _: {'metrics_snapshot': {}}
            with tempfile.TemporaryDirectory() as root:
                store = RunArtifacts(root)
                with patch.object(module, 'RunArtifacts', lambda: store):
                    persisted = owner.persist_run('actual-session')
                self.assertTrue(persisted['trace_url'])
                recovered = json.loads(store.file('actual-session', 'actual-run', 'trace.json').read_text())
                self.assertEqual(recovered['samples'][0]['next_observation'], trace['samples'][1]['observation'])
        finally:
            env.close()
