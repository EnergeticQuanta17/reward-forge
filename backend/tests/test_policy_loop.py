import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import state
from app.api import policies
from database.policy_store import PolicyStore
from policy_loop.compiler import UnsupportedTaskError, compile_task_description
from scripts.rl_studio import inspect_bundle

from tests.test_policy_artifacts import valid_promotion_payload


class RunPlanCompilerTests(unittest.TestCase):
    def test_cartpole_description_compiles_to_stable_reviewable_plan(self):
        first = compile_task_description(
            "Train a DQN to balance CartPole for at least 195 steps across five evaluation seeds.",
            [11, 23, 37, 41, 59],
        )
        second = compile_task_description(
            "Train a DQN to balance CartPole for at least 195 steps across five evaluation seeds.",
            [11, 23, 37, 41, 59],
        )

        self.assertEqual(first["schema"], "rl-studio-run-plan/v1")
        self.assertEqual(first["environment"]["id"], "CartPole-v1")
        self.assertEqual(first["algorithm"]["id"], "DQN")
        self.assertEqual(first["evaluation"]["threshold"], 195.0)
        self.assertEqual(first["evaluation"]["seeds"], [11, 23, 37, 41, 59])
        self.assertEqual(first["training"]["total_timesteps"], 50_000)
        self.assertEqual(first["config_hash"], second["config_hash"])
        self.assertTrue(first["compiler_notices"])

    def test_unsupported_task_is_rejected_instead_of_guessed(self):
        with self.assertRaisesRegex(UnsupportedTaskError, "CartPole"):
            compile_task_description("Teach a quadruped to run over rocks", [1, 2, 3])


class PolicyEvaluationApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        state.policy_store = PolicyStore(str(self.tmp_path / "policies.db"))
        policies.MODEL_SAVE_PATH = str(self.tmp_path)
        self.app = FastAPI()
        self.app.include_router(policies.router)
        self.client = TestClient(self.app)
        self.artifact = self.client.post("/api/policies/promote", json=valid_promotion_payload()).json()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_evaluation_runs_actual_service_contract_and_persists_episode_evidence(self):
        result = {
            "protocol_revision": "cartpole-deterministic-v1",
            "environment_id": "CartPole-v1",
            "algorithm_id": "DQN",
            "threshold": 195.0,
            "max_steps": 500,
            "seeds": [11, 23],
            "episodes": [
                {"seed": 11, "return": 210.0, "length": 210, "success": True, "termination": "terminated", "failure_label": None},
                {"seed": 23, "return": 74.0, "length": 74, "success": False, "termination": "terminated", "failure_label": "early_termination"},
            ],
            "mean_return": 142.0,
            "success_rate": 0.5,
            "failure_histogram": {"early_termination": 1},
            "evaluated_at": "2026-09-28T12:00:00Z",
        }
        with patch("app.api.policies.evaluate_checkpoint", return_value=result) as evaluator:
            response = self.client.post(
                f"/api/policies/{self.artifact['id']}/evaluations",
                json={"seeds": [11, 23], "threshold": 195, "max_steps": 500},
            )

        self.assertEqual(response.status_code, 201)
        evaluation = response.json()
        self.assertTrue(evaluation["id"].startswith("eval_"))
        self.assertEqual(evaluation["artifact_id"], self.artifact["id"])
        self.assertEqual(evaluation["episodes"][1]["failure_label"], "early_termination")
        evaluator.assert_called_once()

        listing = self.client.get(f"/api/policies/{self.artifact['id']}/evaluations")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()["evaluations"][0]["id"], evaluation["id"])

    def test_evaluation_rejects_duplicate_seeds(self):
        response = self.client.post(
            f"/api/policies/{self.artifact['id']}/evaluations",
            json={"seeds": [11, 11], "threshold": 195, "max_steps": 500},
        )
        self.assertEqual(response.status_code, 422)

    def test_policy_list_exposes_only_existing_recorded_rollout_media(self):
        videos = self.tmp_path / "videos"
        videos.mkdir()
        policies.VIDEO_SAVE_PATH = str(videos)
        (videos / "real-seed-11.mp4").write_bytes(b"video")
        (videos / "real-seed-11.jpg").write_bytes(b"frame")
        state.policy_store.create_evaluation({
            "id": "eval_real", "artifact_id": self.artifact["id"], "evaluated_at": "2026-10-01T00:00:00Z",
            "mean_return": 212.7, "threshold": 195.0, "seeds": [11, 23],
            "episodes": [{"seed": 11, "replay_url": "/videos/real-seed-11.mp4", "thumbnail_url": "/videos/real-seed-11.jpg"}],
        })

        response = self.client.get("/api/policies")

        self.assertEqual(response.status_code, 200)
        preview = response.json()["policies"][0]["latest_revision"]["preview"]
        self.assertEqual(preview, {
            "replay_url": "/videos/real-seed-11.mp4",
            "thumbnail_url": "/videos/real-seed-11.jpg",
            "evaluation": {
                "mean_return": 212.7,
                "threshold": 195.0,
                "completed_seeds": 1,
                "planned_seeds": 2,
                "gate_decision": "inconclusive",
            },
        })

    def test_policy_list_returns_null_media_when_files_are_missing_or_urls_unsafe(self):
        policies.VIDEO_SAVE_PATH = str(self.tmp_path / "videos")
        (self.tmp_path / "videos").mkdir()
        state.policy_store.create_evaluation({
            "id": "eval_unsafe", "artifact_id": self.artifact["id"], "evaluated_at": "2026-10-01T00:00:00Z",
            "episodes": [{"seed": 11, "replay_url": "/videos/../secret.mp4", "thumbnail_url": "/videos/missing.jpg"}],
        })

        response = self.client.get("/api/policies")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["policies"][0]["latest_revision"]["preview"], {
            "replay_url": None,
            "thumbnail_url": None,
            "evaluation": None,
        })


class ReproductionBundleTests(unittest.TestCase):
    def test_dry_run_inspection_validates_manifest_and_suite_without_loading_model(self):
        manifest = {
            "schema": "rl-studio-policy-bundle/v1",
            "artifact_id": "pol_test",
            "environment": {"id": "CartPole-v1", "revision": "gymnasium-1.2.0"},
            "algorithm": {"id": "DQN", "revision": "sb3-2.7.0"},
            "model_included": True,
            "model_path": "model/checkpoint.zip",
        }
        suite = {"protocol_revision": "cartpole-deterministic-v1", "seeds": [11, 23], "threshold": 195, "max_steps": 500}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("manifest.json", json.dumps(manifest))
            bundle.writestr("evaluation-suite.json", json.dumps(suite))
            bundle.writestr("model/checkpoint.zip", b"model")

        with tempfile.TemporaryDirectory() as directory:
            bundle_path = Path(directory) / "policy.zip"
            bundle_path.write_bytes(buffer.getvalue())
            inspection = inspect_bundle(bundle_path)

        self.assertEqual(inspection["artifact_id"], "pol_test")
        self.assertEqual(inspection["seeds"], [11, 23])
        self.assertEqual(inspection["model_path"], "model/checkpoint.zip")


if __name__ == "__main__":
    unittest.main()
