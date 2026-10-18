import tempfile
import unittest
import hashlib
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import state
from app.api import policies
from database.policy_store import PolicyStore


class CheckpointManager:
    def __init__(self, manifest):
        self.manifest = manifest

    def get_checkpoint_manifest(self, checkpoint_id):
        if checkpoint_id == self.manifest["checkpoint_id"]:
            return self.manifest
        return None


def evaluation_result(seeds, threshold):
    episodes = [
        {"seed": seed, "return": 200.0, "length": 200, "success": True, "termination": "terminated", "failure_label": None}
        for seed in seeds
    ]
    return {
        "protocol_revision": "cartpole-deterministic-v1",
        "environment_id": "CartPole-v1",
        "algorithm_id": "DQN",
        "threshold": threshold,
        "max_steps": 500,
        "seeds": seeds,
        "episodes": episodes,
        "mean_return": 200.0,
        "success_rate": 1.0,
        "failure_histogram": {},
        "replay_url": None,
        "evaluated_at": "2026-09-30T00:00:00Z",
    }


class PolicyCandidateStoreTests(unittest.TestCase):
    def test_candidate_records_are_durable_and_idempotent_by_request_key(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = str(Path(directory) / "policies.db")
            store = PolicyStore(db_path)
            candidate = {
                "id": "cand_123",
                "request_key": "checkpoint:sha256:suite-v1",
                "status": "eligible",
                "checkpoint_digest": "sha256:abc",
                "evaluation": {"episodes": [{"seed": 11, "return": 200.0}]},
                "created_at": "2026-09-30T00:00:00Z",
                "updated_at": "2026-09-30T00:00:00Z",
            }

            created, inserted = store.create_candidate(candidate)
            replay, inserted_again = store.create_candidate({**candidate, "id": "cand_other"})
            reopened = PolicyStore(db_path)

            self.assertTrue(inserted)
            self.assertFalse(inserted_again)
            self.assertEqual(created["id"], "cand_123")
            self.assertEqual(replay["id"], "cand_123")
            self.assertEqual(reopened.get_candidate("cand_123"), candidate)
            self.assertEqual(reopened.get_candidate_by_request_key(candidate["request_key"]), candidate)

    def test_candidate_inbox_filters_and_pages_durable_evaluations(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PolicyStore(str(Path(directory) / "policies.db"))
            for index, status in enumerate(("failed", "eligible", "failed")):
                store.create_candidate({
                    "id": f"cand_{index}", "request_key": f"request_{index}",
                    "status": status, "run_id": f"run_{index}",
                    "source": {"environment_id": "CartPole-v1", "algorithm_name": "DQN"},
                    "created_at": f"2026-09-30T00:00:0{index}Z",
                    "updated_at": f"2026-09-30T00:00:0{index}Z",
                })
            page, total = store.search_candidates(status="failed", limit=1, offset=1)
            self.assertEqual(total, 2)
            self.assertEqual([item["id"] for item in page], ["cand_0"])
            match, total = store.search_candidates(query="run_1", limit=10, offset=0)
            self.assertEqual(total, 1)
            self.assertEqual(match[0]["status"], "eligible")


class PolicyCandidateApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        state.policy_store = PolicyStore(str(self.tmp_path / "policies.db"))
        policies.MODEL_SAVE_PATH = str(self.tmp_path)
        policies.VIDEO_SAVE_PATH = str(self.tmp_path / "videos")
        self.checkpoint_bytes = b"durable model checkpoint"
        (self.tmp_path / "checkpoint.zip").write_bytes(self.checkpoint_bytes)
        self.manifest = {
            "checkpoint_id": "ckpt_123",
            "checkpoint_path": "checkpoint.zip",
            "checkpoint_sha256": hashlib.sha256(self.checkpoint_bytes).hexdigest(),
            "session_id": "run_123",
            "run_id": "run_123",
            "environment_id": "CartPole-v1",
            "algorithm_name": "DQN",
            "hyperparameters": {"learning_rate": 0.001, "seed": 7},
        }
        state.rl_manager = CheckpointManager(self.manifest)
        app = FastAPI()
        app.include_router(policies.router)
        self.client = TestClient(app)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_candidate_is_server_evaluated_bound_to_checkpoint_and_idempotent(self):
        with patch("app.api.policies.evaluate_checkpoint", side_effect=lambda **kwargs: evaluation_result(kwargs["seeds"], kwargs["threshold"])) as evaluator:
            first = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"})
            replay = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"})

        self.assertEqual(first.status_code, 201)
        self.assertEqual(first.json()["status"], "eligible")
        self.assertEqual(first.json()["checkpoint_digest"], self.manifest["checkpoint_sha256"])
        self.assertEqual(first.json()["run_id"], "run_123")
        self.assertEqual(first.json()["evaluation"]["episodes"][0]["seed"], 11)
        self.assertEqual(first.json()["evaluation"]["gate_decision"], "passed")
        self.assertEqual(first.json()["evaluation"]["completed_seeds"], 5)
        self.assertEqual(replay.json()["id"], first.json()["id"])
        self.assertEqual(evaluator.call_count, 1)
        self.assertEqual(evaluator.call_args.kwargs["video_dir"], Path(policies.VIDEO_SAVE_PATH))
        self.assertTrue(evaluator.call_args.kwargs["video_stem"].startswith("candidate-cand_"))
        self.assertEqual(self.client.get(f"/api/policy-candidates/{first.json()['id']}").json(), first.json())
        inbox = self.client.get("/api/policy-candidates", params={"status": "eligible", "limit": 1}).json()
        self.assertEqual(inbox["total"], 1)
        self.assertEqual(inbox["candidates"][0]["id"], first.json()["id"])

        forged = self.client.post("/api/policy-candidates", json={
            "checkpoint_id": "ckpt_123", "evaluation": {"gate_decision": "passed", "estimate": 500},
        })
        self.assertEqual(forged.status_code, 422)

    def test_candidate_rejects_missing_or_unsupported_checkpoint_and_digest_change(self):
        self.assertEqual(self.client.post("/api/policy-candidates", json={"checkpoint_id": "missing"}).status_code, 404)

        self.manifest["environment_id"] = "MountainCar-v0"
        unsupported = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"})
        self.assertEqual(unsupported.status_code, 422)
        self.manifest["environment_id"] = "CartPole-v1"

        (self.tmp_path / "checkpoint.zip").write_bytes(b"changed checkpoint")
        changed = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"})
        self.assertEqual(changed.status_code, 409)

    def test_stale_running_candidate_is_recovered_on_retry(self):
        with patch("app.api.policies.evaluate_checkpoint", side_effect=lambda **kwargs: evaluation_result(kwargs["seeds"], kwargs["threshold"])):
            candidate = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"}).json()
        candidate.update({"status": "running", "evaluation": None, "gate": {"decision": "running"}, "updated_at": "2020-01-01T00:00:00Z"})
        state.policy_store.update_candidate(candidate)

        with patch("app.api.policies.evaluate_checkpoint", side_effect=lambda **kwargs: evaluation_result(kwargs["seeds"], kwargs["threshold"])) as evaluator:
            recovered = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"})

        self.assertEqual(recovered.status_code, 201)
        self.assertEqual(recovered.json()["id"], candidate["id"])
        self.assertEqual(recovered.json()["status"], "eligible")
        evaluator.assert_called_once()

    def test_candidate_reports_partial_and_below_threshold_evidence_without_eligibility(self):
        single_seed = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123", "seeds": [11]})
        self.assertEqual(single_seed.status_code, 422)

        partial = evaluation_result([11], 195.0)
        with patch("app.api.policies.evaluate_checkpoint", return_value=partial):
            response = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123", "seeds": [11, 23]})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["status"], "inconclusive")

        failed = evaluation_result([11, 23], 195.0)
        failed["episodes"] = [{**episode, "return": 20.0, "success": False} for episode in failed["episodes"]]
        failed["mean_return"] = 20.0
        with patch("app.api.policies.evaluate_checkpoint", return_value=failed):
            response = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123", "seeds": [11, 23], "threshold": 190})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["status"], "failed")
        self.assertEqual(response.json()["gate"]["decision"], "failed")

    def test_candidate_requires_run_identity(self):
        self.manifest["run_id"] = ""
        response = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"})
        self.assertEqual(response.status_code, 422)

    def test_promotion_uses_server_candidate_and_legacy_assertion_is_reference_only(self):
        with patch("app.api.policies.evaluate_checkpoint", side_effect=lambda **kwargs: evaluation_result(kwargs["seeds"], kwargs["threshold"])):
            candidate = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_123"}).json()

        forged = self.client.post("/api/policies/promote", json={
            "candidate_id": candidate["id"], "slug": "trusted-policy", "name": "Trusted policy",
            "task_summary": "A server evaluated CartPole balancing candidate.",
        })
        self.assertEqual(forged.status_code, 201)
        self.assertEqual(forged.json()["verification_status"], "verified")
        self.assertEqual(forged.json()["latest_revision"]["source"]["run_id"], "run_123")
        self.assertEqual(forged.json()["latest_revision"]["source"]["checkpoint_digest"], self.manifest["checkpoint_sha256"])

        second_bytes = b"second checkpoint"
        (self.tmp_path / "second.zip").write_bytes(second_bytes)
        self.manifest.update({"checkpoint_id": "ckpt_456", "checkpoint_path": "second.zip", "checkpoint_sha256": hashlib.sha256(second_bytes).hexdigest()})
        with patch("app.api.policies.evaluate_checkpoint", side_effect=lambda **kwargs: evaluation_result(kwargs["seeds"], kwargs["threshold"])):
            stale_candidate = self.client.post("/api/policy-candidates", json={"checkpoint_id": "ckpt_456"}).json()
        (self.tmp_path / "second.zip").write_bytes(b"changed checkpoint")
        # Promotion rechecks the exact bytes after candidate evaluation.
        stale = self.client.post("/api/policies/promote", json={
            "candidate_id": stale_candidate["id"], "slug": "stale-policy", "name": "Stale policy",
            "task_summary": "A candidate whose checkpoint changed afterward.",
        })
        self.assertEqual(stale.status_code, 409, stale.text)

    def test_verified_bundle_uses_recorded_suite_and_rechecks_checkpoint_bytes(self):
        with patch("app.api.policies.evaluate_checkpoint", side_effect=lambda **kwargs: evaluation_result(kwargs["seeds"], kwargs["threshold"])):
            candidate = self.client.post("/api/policy-candidates", json={
                "checkpoint_id": "ckpt_123", "seeds": [11, 23], "threshold": 180, "max_steps": 300,
            }).json()
        promoted = self.client.post("/api/policies/promote", json={
            "candidate_id": candidate["id"], "slug": "recorded-source-policy", "name": "Recorded source policy",
            "task_summary": "User editable description unrelated to the evaluation threshold.",
        })
        self.assertEqual(promoted.status_code, 201, promoted.text)
        artifact_id = promoted.json()["id"]
        bundle = self.client.get(f"/api/policies/{artifact_id}/bundle")
        self.assertEqual(bundle.status_code, 200, bundle.text)
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
            suite = json.loads(archive.read("evaluation-suite.json"))
            run_plan = json.loads(archive.read("run-plan.json"))
            self.assertEqual(suite["threshold"], 180)
            self.assertEqual(suite["max_steps"], 300)
            self.assertEqual(run_plan["source"]["run_id"], "run_123")
            self.assertEqual(run_plan["training"]["hyperparameters"], self.manifest["hyperparameters"])

        (self.tmp_path / "checkpoint.zip").write_bytes(b"changed after promotion")
        stale = self.client.get(f"/api/policies/{artifact_id}/bundle")
        self.assertEqual(stale.status_code, 409)
        with patch.object(state.rl_manager, "get_checkpoint_manifest", return_value=None):
            missing = self.client.get(f"/api/policies/{artifact_id}/bundle")
        self.assertEqual(missing.status_code, 409)


if __name__ == "__main__":
    unittest.main()
