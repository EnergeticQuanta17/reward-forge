"""Durable training execution and restart/replay contracts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class RunArtifactTests(unittest.TestCase):
    def test_runs_keep_distinct_models_metrics_and_video_after_restart(self):
        from training.run_artifacts import RunArtifacts
        with tempfile.TemporaryDirectory() as root:
            store = RunArtifacts(root)
            def save(path):
                Path(str(path) + '.zip').write_bytes(b'model one')
            first = store.save('session/unsafe', 'first', save, {'environment_id': 'MountainCar-v0', 'algorithm_name': 'DQN'}, {'episode_rewards': [-200, -150]})
            video = Path(root) / 'temporary.mp4'
            video.write_bytes(b'recorded video')
            store.record_video('session/unsafe', 'first', str(video))
            store.save('session/unsafe', 'second', lambda path: Path(str(path) + '.zip').write_bytes(b'model two'), {}, {})
            restarted = RunArtifacts(root)
            self.assertEqual(restarted.latest('session/unsafe')['run_id'], 'second')
            self.assertEqual(restarted.get('session/unsafe', 'first')['video_status'], 'saved')
            self.assertEqual(restarted.file('session/unsafe', 'first', 'model.zip').read_bytes(), b'model one')
            self.assertEqual(json.loads(restarted.file('session/unsafe', 'first', 'metrics.json').read_text())['episode_rewards'], [-200, -150])
            self.assertEqual(restarted.file('session/unsafe', 'first', 'demo.mp4').read_bytes(), b'recorded video')
            with self.assertRaises(ValueError):
                restarted.file('session/unsafe', 'first', '../temporary.mp4')
            self.assertTrue(first['model_available'])

    def test_failed_save_does_not_publish_a_model_and_missing_video_is_explicit(self):
        from training.run_artifacts import RunArtifacts
        with tempfile.TemporaryDirectory() as root:
            store = RunArtifacts(root)
            def fail(path):
                raise OSError('disk full')
            result = store.save('session', 'run', fail, {}, {})
            self.assertFalse(result['model_available'])
            self.assertIn('disk full', result['model_error'])
            store.record_video('session', 'run', None, 'renderer unavailable')
            self.assertEqual(store.latest('session')['video_status'], 'failed')

    def test_demo_restores_original_session_and_model_from_disk(self):
        from training import rl_manager as module
        from training.run_artifacts import RunArtifacts
        with tempfile.TemporaryDirectory() as root:
            artifacts = RunArtifacts(root)
            artifacts.save('old-session', 'run', lambda path: Path(str(path) + '.zip').write_bytes(b'model'), {'environment_id': 'MountainCar-v0', 'algorithm_name': 'DQN', 'hyperparameters': {}, 'total_timesteps': 10}, {})
            manager = object.__new__(module.RLManager)
            manager.active_sessions = {}
            manager.algorithm_manager = Mock()
            manager.algorithm_manager.active_models = {}
            manager.algorithm_manager.model_configs = {}
            loaded = Mock()
            manager.algorithm_manager.algorithm_classes = {'DQN': Mock(load=Mock(return_value=loaded))}
            with patch.object(module, 'RunArtifacts', return_value=RunArtifacts(root)):
                manager.restore_run('old-session')
            self.assertEqual(manager.active_sessions['old-session'].environment_id, 'MountainCar-v0')
            self.assertIs(manager.algorithm_manager.active_models['old-session'], loaded)

class RealLearnerPersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_mountaincar_training_saves_replay_and_reloads_without_live_session(self):
        import asyncio
        import os
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        from training import rl_manager as module
        from training import algorithm_manager as algorithms
        from training.run_artifacts import RunArtifacts
        from database.session_store import SessionStore
        from app import state
        with tempfile.TemporaryDirectory() as root:
            store = RunArtifacts(Path(root) / 'runs')
            manager = module.RLManager(max_concurrent_sessions=1)
            messages = []
            async def receive(message):
                messages.append(json.loads(message))
            with patch.object(module, 'RunArtifacts', return_value=store), patch.object(module.redis_manager, 'add_session_id'), patch.object(state, 'session_store', SessionStore(str(Path(root) / 'sessions.db'))), patch.object(algorithms, 'VIDEO_SAVE_PATH', str(Path(root) / 'videos')):
                manager.set_main_event_loop(asyncio.get_running_loop())
                sid = await manager.create_session('MountainCar-v0', 'DQN', {'learning_starts': 10, 'buffer_size': 500, 'batch_size': 16, 'seed': 7}, total_timesteps=200, max_episodes=1)
                await manager.start_training(sid, receive, max_episodes=1, auto_demo=False)
                await asyncio.wait_for(asyncio.wrap_future(manager.training_futures[sid]), timeout=60)
                saved = store.latest(sid)
                self.assertTrue(saved['model_available'], saved)
                self.assertEqual(saved['execution_identity']['effective_parameters']['seed'], 7)
                self.assertEqual(saved['execution_identity']['effective_parameters']['gamma'], .99)
                self.assertEqual(saved['execution_identity']['actual_timesteps'], 200)
                self.assertTrue(saved['execution_start']['source']['identity_sha256'])
                self.assertEqual(saved['video_status'], 'saved', saved)
                self.assertGreater(store.file(sid, saved['run_id'], 'demo.mp4').stat().st_size, 100)
                import imageio.v2 as imageio
                with imageio.get_reader(str(store.file(sid, saved['run_id'], 'demo.mp4'))) as video:
                    self.assertEqual(video.get_data(0).ndim, 3)
                summary = manager.get_session_summary(sid)
                self.assertEqual(len(summary['metrics_snapshot']['episode_rewards']), 1)
                manager.algorithm_manager.delete_model(sid)
                manager.active_sessions.clear()
                manager.restore_run(sid)
                self.assertIsNotNone(manager.algorithm_manager.get_model(sid))
                self.assertEqual(manager.get_session_summary(sid)['artifacts']['video_status'], 'saved')
                await asyncio.sleep(0)
                self.assertTrue(any(message['type'] == 'run_artifacts_ready' for message in messages))
            manager.executor.shutdown(wait=True)

class RunArtifactHTTPTests(unittest.TestCase):
    def test_saved_video_supports_download_and_byte_range_requests(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.api import sessions
        from training.run_artifacts import RunArtifacts
        with tempfile.TemporaryDirectory() as root:
            store = RunArtifacts(root)
            store.save('session', 'run', lambda path: Path(str(path) + '.zip').write_bytes(b'model'), {}, {})
            source = Path(root) / 'video.mp4'
            source.write_bytes(b'0123456789')
            store.record_video('session', 'run', str(source))
            app = FastAPI()
            app.include_router(sessions.router)
            with patch.object(sessions, 'RunArtifacts', return_value=store), TestClient(app) as client:
                response = client.get('/sessions/session/runs/run/artifacts/demo.mp4', headers={'Range': 'bytes=2-5'})
                self.assertEqual(response.status_code, 206)
                self.assertEqual(response.content, b'2345')
                self.assertEqual(response.headers['content-type'], 'video/mp4')
                self.assertEqual(client.get('/sessions/session/runs/run/artifacts/demo.mp4', headers={'Range': 'bytes=-3'}).content, b'789')
                self.assertEqual(client.get('/sessions/session/runs/run/artifacts/demo.mp4', headers={'Range': 'bytes=20-'}).status_code, 416)
                self.assertEqual(client.get('/sessions/session/runs/run/artifacts/model.zip').content, b'model')
                self.assertEqual(client.get('/sessions/session/runs/run/artifacts/private.txt').status_code, 404)

class QueuedRunHistoryTests(unittest.TestCase):
    def test_history_survives_redis_metrics_expiry(self):
        from training import run_artifacts
        from jobs.queue_manager import JobQueueManager
        from jobs.models import Job, JobStatus, JobPriority
        with tempfile.TemporaryDirectory() as root:
            store = run_artifacts.RunArtifacts(root)
            store.save('session', 'run', lambda path: Path(str(path) + '.zip').write_bytes(b'model'), {}, {'episode_rewards': [-200, -160], 'episode_lengths': [200, 160]})
            manager = object.__new__(JobQueueManager)
            manager.jobs = {'job': Job(id='job', name='MountainCar', environment='MountainCar-v0', algorithm='DQN', status=JobStatus.COMPLETED, priority=JobPriority.NORMAL, episodes=2, sessionId='session')}
            manager.metrics_persistence = Mock()
            manager.metrics_persistence.get_metrics.return_value = None
            with patch.object(run_artifacts, 'RunArtifacts', return_value=store):
                history = manager.get_job_history('job')
            self.assertEqual([episode['reward'] for episode in history.historicalMetrics['episode_data']], [-200, -160])
