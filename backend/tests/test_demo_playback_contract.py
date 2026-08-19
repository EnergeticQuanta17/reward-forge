"""Regression tests for the demo playback WebSocket contract.

These cases preserve the distinction between a historical training episode
selected as context and the new rollout that is streamed to the UI.
"""

import json
import os
import sys
import unittest
from unittest.mock import patch


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.serialization import (  # noqa: E402
    create_demo_completed,
    create_demo_frame,
    create_demo_started,
)


class DemoPlaybackContractTests(unittest.TestCase):
    def test_demo_start_describes_the_new_rollout_without_a_historical_step_total(self):
        """A saved 53-step episode cannot become a new rollout's denominator."""
        message = json.loads(
            create_demo_started(
                session_id="session-1",
                run_id="run-1",
                run_index=1,
                total_runs=1,
                selected_episode="latest",
                source_training_episode=100,
                source_training_episode_reward=53.0,
            )
        )

        self.assertEqual(message["type"], "demo_started")
        self.assertEqual(message["data"]["run_id"], "run-1")
        self.assertEqual(message["data"]["run_index"], 1)
        self.assertEqual(message["data"]["total_runs"], 1)
        self.assertEqual(message["data"]["source_training_episode"], 100)
        self.assertNotIn("total_steps", message["data"])


class DemoStartDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_demo_handler_does_not_emit_a_second_generic_start_event(self):
        """The worker owns the one canonical demo_started event."""
        from app.websocket.handlers import demo

        class AcceptedDemoManager:
            async def run_demo(self, *args, **kwargs):
                return True

        class RecordingConnectionManager:
            def __init__(self):
                self.messages = []

            async def send_message(self, connection_id, message):
                self.messages.append((connection_id, message))

        connection_manager = RecordingConnectionManager()
        with (
            patch.object(demo, "handle_received_session_id"),
            patch.object(demo.state, "rl_manager", AcceptedDemoManager()),
            patch.object(demo.state, "manager", connection_manager),
        ):
            await demo.handle_run_demo(
                "connection-1",
                {
                    "session_id": "session-1",
                    "episodes": 1,
                    "fps": 10.0,
                    "episode_selection": "latest",
                },
            )

        self.assertEqual(connection_manager.messages, [])

    def test_only_a_terminal_frame_reports_the_live_rollout_step_total(self):
        """The live step 125 must remain denominator-free until it terminates."""
        running = json.loads(
            create_demo_frame(
                session_id="session-1",
                run_id="run-1",
                frame_data=None,
                episode=100,
                step=125,
                reward=1.0,
                total_reward=125.0,
                done=False,
            )
        )
        terminal = json.loads(
            create_demo_frame(
                session_id="session-1",
                run_id="run-1",
                frame_data=None,
                episode=100,
                step=125,
                reward=1.0,
                total_reward=125.0,
                done=True,
            )
        )

        self.assertNotIn("total_steps", running["data"])
        self.assertEqual(terminal["data"]["total_steps"], 125)

    def test_completion_is_tied_to_the_run_that_produced_it(self):
        """A late completion from an older replay cannot stop a newer replay."""
        message = json.loads(
            create_demo_completed(
                session_id="session-1",
                run_id="run-1",
                total_episodes=1,
                average_reward=125.0,
                best_reward=125.0,
                episode_rewards=[125.0],
            )
        )

        self.assertEqual(message["data"]["run_id"], "run-1")


if __name__ == "__main__":
    unittest.main()
