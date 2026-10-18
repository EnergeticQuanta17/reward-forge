import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from unittest.mock import Mock


class ShutdownIntegrityTests(unittest.TestCase):
    def test_paused_learner_is_unblocked_and_stopped_before_executor_join(self):
        from training.rl_manager import RLManager, TrainingSession, TrainingState
        manager = object.__new__(RLManager)
        session = TrainingSession('paused', 'CartPole-v1', 'PPO', {}, 64, TrainingState.PAUSED, datetime.utcnow())
        manager.active_sessions = {'paused': session}
        stopped = threading.Event()
        paused = threading.Event()
        paused.set()
        manager.training_stop_events = {'paused': stopped}
        manager.training_pause_events = {'paused': paused}
        manager._persist_terminal = Mock()
        manager._send_websocket_message = Mock()
        manager._cleanup_session = Mock()
        manager.resource_monitor = Mock()
        manager.environment_manager = Mock()
        manager.active_demos = {}
        manager.demo_pause_events = {}
        observed = []
        executor = ThreadPoolExecutor(max_workers=1)
        def worker():
            observed.append(stopped.wait(timeout=.3))
        future = executor.submit(worker)
        manager.training_futures = {'paused': future}
        manager.executor = executor
        manager.shutdown()
        self.assertEqual(observed, [True])
        self.assertFalse(paused.is_set())

    def test_stop_does_not_delete_a_learner_while_worker_is_still_running(self):
        from training.rl_manager import RLManager, TrainingSession, TrainingState
        from concurrent.futures import Future
        manager = object.__new__(RLManager)
        manager.active_sessions = {'s': TrainingSession('s', 'CartPole-v1', 'PPO', {}, 64, TrainingState.TRAINING, datetime.utcnow())}
        manager.training_stop_events = {'s': threading.Event()}
        manager.training_pause_events = {'s': threading.Event()}
        future = Future()
        future.set_running_or_notify_cancel()
        manager.training_futures = {'s': future}
        manager._persist_terminal = Mock()
        manager._send_websocket_message = Mock()
        manager._cleanup_session = Mock()
        manager.stop_training('s')
        manager._cleanup_session.assert_not_called()
        self.assertTrue(manager.training_stop_events['s'].is_set())
        future.set_result(None)
        manager._cleanup_session.assert_called_once_with('s')
