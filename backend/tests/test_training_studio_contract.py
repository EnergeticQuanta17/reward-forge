"""Backend contracts for interactive Training Studio runs and rollouts."""

import json
import hashlib
import os
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DemoCompletionRecordingContractTests(unittest.TestCase):
    def test_demo_completion_exposes_only_the_recording_basename(self):
        from utils.serialization import create_demo_completed

        message = json.loads(create_demo_completed(
            session_id="session-1", run_id="run-1", total_episodes=1,
            average_reward=1.0, best_reward=1.0,
            video_path="/configured/videos/session-1-run-1.mp4",
        ))

        self.assertEqual(message["data"]["video_path"], "session-1-run-1.mp4")

    def test_demo_completion_marks_missing_recording_as_absent(self):
        from utils.serialization import create_demo_completed

        message = json.loads(create_demo_completed(
            session_id="session-1", run_id="run-1", total_episodes=1,
            average_reward=1.0, best_reward=1.0,
        ))

        self.assertIsNone(message["data"]["video_path"])


class CheckpointManifestContractTests(unittest.TestCase):
    def test_save_model_rejects_client_supplied_path_components(self):
        from training import rl_manager as module

        manager = object.__new__(module.RLManager)
        manager.active_sessions = {"session-1": object()}
        manager.algorithm_manager = unittest.mock.Mock()

        with self.assertRaisesRegex(ValueError, "model_name must be a filename"):
            manager.save_model("session-1", "../../outside/checkpoint")

        manager.algorithm_manager.save_model.assert_not_called()

    def test_explicit_save_writes_stable_digest_bound_manifest_and_lookup(self):
        from training import rl_manager as module

        with tempfile.TemporaryDirectory() as model_dir:
            manager = object.__new__(module.RLManager)
            manager.active_sessions = {
                "session-1": module.TrainingSession(
                    session_id="session-1", environment_id="CartPole-v1",
                    algorithm_name="DQN", hyperparameters={"seed": 4},
                    total_timesteps=100, max_episodes=5,
                    state=module.TrainingState.COMPLETED,
                    created_at=module.datetime.utcnow(), run_id="run-abc",
                    reward_policy_id="reward-v2", success_threshold=195,
                )
            }
            manager.algorithm_manager = type("Algorithms", (), {
                "save_model": lambda _self, _sid, _name: os.path.join(model_dir, "agent.zip"),
                "get_model": lambda _self, _sid: None
            })()
            checkpoint = os.path.join(model_dir, "agent.zip")
            with open(checkpoint, "wb") as stream:
                stream.write(b"trained checkpoint")
            with patch.object(module, "MODEL_SAVE_PATH", model_dir):
                manager.save_model("session-1", "agent")
                with open(checkpoint + ".manifest.json", encoding="utf-8") as stream:
                    manifest = json.load(stream)
                loaded = manager.get_checkpoint_manifest(manifest["checkpoint_id"])

        digest = hashlib.sha256(b"trained checkpoint").hexdigest()
        expected_id = "ckpt-" + hashlib.sha256(f"session-1:run-abc:{digest}".encode()).hexdigest()[:24]
        self.assertEqual(manifest["checkpoint_id"], expected_id)
        self.assertEqual(loaded["checkpoint_sha256"], digest)
        self.assertEqual(loaded["checkpoint_path"], "agent.zip")
        self.assertEqual(loaded["run_id"], "run-abc")
        self.assertEqual(loaded["reward_policy_id"], "reward-v2")
        self.assertEqual(loaded["success_threshold"], 195)

    def test_manifest_lookup_rejects_changed_checkpoint_bytes(self):
        from training import rl_manager as module

        with tempfile.TemporaryDirectory() as model_dir:
            checkpoint = os.path.join(model_dir, "agent.zip")
            with open(checkpoint, "wb") as stream:
                stream.write(b"original")
            manager = object.__new__(module.RLManager)
            manifest = {
                "checkpoint_id": "ckpt-original", "checkpoint_path": "agent.zip",
                "checkpoint_sha256": hashlib.sha256(b"original").hexdigest(),
            }
            with open(checkpoint + ".manifest.json", "w", encoding="utf-8") as stream:
                json.dump(manifest, stream)
            with open(checkpoint, "wb") as stream:
                stream.write(b"changed")
            with patch.object(module, "MODEL_SAVE_PATH", model_dir):
                self.assertIsNone(manager.get_checkpoint_manifest("ckpt-original"))


class SavedCheckpointEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_saved_event_adds_checkpoint_id_and_keeps_filepath(self):
        from app.websocket.handlers import model_io

        class FakeRLManager:
            def save_model(self, _session_id, _model_name):
                return "/models/agent.zip"

            def get_checkpoint_manifest_for_path(self, _session_id, _filepath):
                return {"checkpoint_id": "ckpt-stable"}

        class FakeConnectionManager:
            def __init__(self):
                self.messages = []

            async def send_message(self, _connection_id, message):
                self.messages.append(json.loads(message))

        connection_manager = FakeConnectionManager()
        with (
            patch.object(model_io, "handle_received_session_id"),
            patch.object(model_io.state, "rl_manager", FakeRLManager()),
            patch.object(model_io.state, "manager", connection_manager),
        ):
            await model_io.handle_save_model("connection-1", {
                "session_id": "session-1", "model_name": "agent",
            })

        data = connection_manager.messages[-1]["data"]
        self.assertEqual(data["checkpoint_id"], "ckpt-stable")
        self.assertEqual(data["filepath"], "/models/agent.zip")


class TrainingStartAutoDemoContractTests(unittest.IsolatedAsyncioTestCase):
    async def _start(self, payload):
        from app.websocket.handlers import training

        class FakeRLManager:
            def __init__(self):
                self.auto_demo = None

            def session_exists(self, _session_id):
                return True

            def get_session_status(self, _session_id):
                return {"environment_id": "CartPole-v1", "algorithm_name": "DQN", "hyperparameters": {}}

            async def start_training(self, _session_id, _handler, max_episodes=None, auto_demo=True):
                self.auto_demo = auto_demo
                return True

        class FakeConnectionManager:
            def __init__(self):
                self.messages = []

            def associate_session(self, *_args):
                pass

            async def send_message(self, _connection_id, message):
                self.messages.append(message)

        rl_manager = FakeRLManager()
        connection_manager = FakeConnectionManager()
        with (
            patch.object(training, "handle_received_session_id"),
            patch.object(training.state, "rl_manager", rl_manager),
            patch.object(training.state, "manager", connection_manager),
        ):
            await training.handle_start_training("connection-1", payload)
        return rl_manager, connection_manager

    async def test_explicit_false_disables_automatic_demo(self):
        rl_manager, _ = await self._start({
            "session_id": "session-1", "environment": "CartPole-v1",
            "algorithm": "DQN", "total_timesteps": 100, "auto_demo": False,
        })

        self.assertIs(rl_manager.auto_demo, False)

    async def test_omitted_flag_preserves_legacy_automatic_demo(self):
        rl_manager, _ = await self._start({
            "session_id": "session-1", "environment": "CartPole-v1",
            "algorithm": "DQN", "total_timesteps": 100,
        })

        self.assertIs(rl_manager.auto_demo, True)

    async def test_non_boolean_flag_returns_clear_error(self):
        rl_manager, connection_manager = await self._start({
            "session_id": "session-1", "environment": "CartPole-v1",
            "algorithm": "DQN", "total_timesteps": 100, "auto_demo": "false",
        })

        self.assertIsNone(rl_manager.auto_demo)
        response = json.loads(connection_manager.messages[-1])
        self.assertEqual(response["type"], "error")
        self.assertIn("auto_demo must be a boolean", response["data"]["message"])


class TrainingCompletionAutoDemoTests(unittest.TestCase):
    def _run_background_training(self, auto_demo):
        from training import rl_manager as module
        from datetime import datetime
        from unittest.mock import Mock

        session = module.TrainingSession(
            session_id="session-1", environment_id="CartPole-v1",
            algorithm_name="DQN", hyperparameters={}, total_timesteps=100,
            state=module.TrainingState.INITIALIZING, created_at=datetime.utcnow(),
            started_at=datetime.utcnow(), auto_demo=auto_demo, run_id="run-1",
        )
        env = type("Environment", (), {"env": object()})()
        algorithms = Mock()
        algorithms.get_model.return_value = None
        algorithms.create_algorithm.return_value = object()
        algorithms.train_algorithm.return_value = {"episodes_completed": 2}
        algorithms.run_demo.return_value = {"video_path": "/videos/legacy.mp4"}
        environment_manager = Mock()
        environment_manager.create_environment.return_value = env
        manager = object.__new__(module.RLManager)
        manager.active_sessions = {"session-1": session}
        manager.algorithm_manager = algorithms
        manager.environment_manager = environment_manager
        manager.multi_agent_algorithm_manager = Mock()
        manager.multi_agent_algorithm_manager.get_supported_algorithms.return_value = []
        manager.training_pause_events = {}
        manager.training_stop_events = {}
        manager._send_websocket_message = Mock()
        manager._get_websocket_handler = Mock(return_value=lambda _message: None)
        manager._persist_terminal = Mock()
        manager.persist_run = Mock(return_value={"model_available": True})
        artifact_store = Mock()
        artifact_store.record_video.return_value = {"video_status": "saved"}
        with patch.object(module, "PerformanceTracker", return_value=Mock()), patch.object(module, "RunArtifacts", return_value=artifact_store):
            manager._run_training("session-1")
        return algorithms, manager._send_websocket_message

    def test_studio_completion_records_without_streaming_an_automatic_demo(self):
        algorithms, send_message = self._run_background_training(auto_demo=False)

        algorithms.run_demo.assert_called_once()
        self.assertFalse(algorithms.run_demo.call_args.kwargs["realtime"])
        completion = [call for call in send_message.call_args_list if call.args[1] == "training_completed"]
        self.assertEqual(len(completion), 1)
        self.assertIsNone(completion[0].args[2]["video_path"])

    def test_legacy_completion_keeps_automatic_demo(self):
        algorithms, send_message = self._run_background_training(auto_demo=True)

        algorithms.run_demo.assert_called_once()
        completion = [call for call in send_message.call_args_list if call.args[1] == "training_completed"]
        self.assertTrue(completion[0].args[2]["artifacts"]["model_available"])
        self.assertTrue(any(call.args[1] == "run_artifacts_ready" for call in send_message.call_args_list))


if __name__ == "__main__":
    unittest.main()
