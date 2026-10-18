import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import state
from app.api import policies
from database.policy_store import PolicyStore


def valid_promotion_payload(checkpoint_path: str = "cartpole-reference.zip") -> dict:
    return {
        "slug": "cartpole-balance-reference",
        "name": "CartPole balance reference",
        "task_summary": "Balance the pole for at least 195 steps across five held-out seeds.",
        "environment": {"id": "CartPole-v1", "revision": "gymnasium-1.2.0"},
        "algorithm": {"id": "DQN", "revision": "sb3-2.7.0"},
        "source": {
            "experiment_id": "exp_cartpole_control",
            "run_id": "run_five_seed_reference",
            "checkpoint_path": checkpoint_path,
            "config_hash": "cfg_71d94ce",
            "git_revision": "c9fd2a2",
            "reward_revision": "balance-v0.1.0",
        },
        "model": {"format": "stable-baselines3-zip", "framework": "Stable-Baselines3", "framework_version": "2.7.0"},
        "spaces": {
            "observation": "Box([-4.8, -inf, -0.418, -inf], [4.8, inf, 0.418, inf], (4,), float32)",
            "action": "Discrete(2)",
            "action_meanings": ["push left", "push right"],
        },
        "normalization": {"observations": "none", "rewards": "none", "actions": "native discrete"},
        "seed_set": [11, 23, 37, 41, 59],
        "evaluation": {
            "gate_decision": "passed",
            "primary_metric": "mean_episode_return",
            "estimate": 212.7,
            "confidence_interval": {"lower": 203.1, "upper": 222.3, "level": 0.95},
            "threshold": 195.0,
            "planned_seeds": 5,
            "completed_seeds": 5,
            "protocol_revision": "cartpole-balance-gate-v1",
            "evaluated_at": "2026-09-28T09:30:00Z",
        },
        "compatibility": {
            "runtimes": ["Python 3.10", "Stable-Baselines3 2.7", "Gymnasium 1.2"],
            "onnx_status": "not_exported",
        },
        "known_limitations": ["Evaluated only on CartPole-v1 state observations.", "ONNX export is not available for this revision."],
    }


def make_client(tmp_path: Path) -> TestClient:
    state.policy_store = PolicyStore(str(tmp_path / "policies.db"))
    policies.MODEL_SAVE_PATH = str(tmp_path)
    app = FastAPI()
    app.include_router(policies.router)
    return TestClient(app)


class PolicyArtifactApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.client = make_client(self.tmp_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_promotion_rejects_evidence_that_is_not_complete_and_passed(self):
        inconclusive = valid_promotion_payload()
        inconclusive["evaluation"]["gate_decision"] = "inconclusive"
        response = self.client.post("/api/policies/promote", json=inconclusive)
        self.assertEqual(response.status_code, 422)
        self.assertIn("passed evaluation gate", response.json()["detail"])

        incomplete = valid_promotion_payload()
        incomplete["evaluation"]["completed_seeds"] = 4
        response = self.client.post("/api/policies/promote", json=incomplete)
        self.assertEqual(response.status_code, 422)
        self.assertIn("all planned seeds", response.json()["detail"])

        duplicate_seeds = valid_promotion_payload()
        duplicate_seeds["seed_set"] = [11, 11, 37, 41, 59]
        response = self.client.post("/api/policies/promote", json=duplicate_seeds)
        self.assertEqual(response.status_code, 422)
        self.assertIn("unique seeds", response.json()["detail"])

        inverted_interval = valid_promotion_payload()
        inverted_interval["evaluation"]["confidence_interval"] = {"lower": 220.0, "upper": 200.0, "level": 0.95}
        response = self.client.post("/api/policies/promote", json=inverted_interval)
        self.assertEqual(response.status_code, 422)
        self.assertIn("confidence interval", response.json()["detail"])

        below_threshold = valid_promotion_payload()
        below_threshold["evaluation"]["estimate"] = 190.0
        response = self.client.post("/api/policies/promote", json=below_threshold)
        self.assertEqual(response.status_code, 422)
        self.assertIn("declared threshold", response.json()["detail"])

    def test_promotion_rejects_blank_identity_and_resource_metadata(self):
        blank_name = valid_promotion_payload()
        blank_name["name"] = "   "
        self.assertEqual(self.client.post("/api/policies/promote", json=blank_name).status_code, 422)

        blank_environment = valid_promotion_payload()
        blank_environment["environment"]["id"] = "   "
        self.assertEqual(self.client.post("/api/policies/promote", json=blank_environment).status_code, 422)

    def test_valid_promotion_creates_a_private_versioned_policy_and_duplicate_conflicts(self):
        payload = valid_promotion_payload()

        response = self.client.post("/api/policies/promote", json=payload)
        self.assertEqual(response.status_code, 201)
        artifact = response.json()
        self.assertEqual(artifact["visibility"], "private")
        self.assertEqual(artifact["verification_status"], "reference")
        self.assertEqual(artifact["latest_revision"]["evidence_provenance"], "client_asserted_reference")
        self.assertEqual(artifact["latest_revision"]["version"], 1)
        self.assertEqual(artifact["latest_revision"]["evaluation"]["completed_seeds"], 5)
        self.assertEqual(artifact["latest_revision"]["compatibility"]["onnx_status"], "not_exported")

        listing = self.client.get("/api/policies")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual([item["id"] for item in listing.json()["policies"]], [artifact["id"]])

        detail = self.client.get(f"/api/policies/{artifact['id']}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["latest_revision"]["source"]["config_hash"], "cfg_71d94ce")

        duplicate = self.client.post("/api/policies/promote", json=payload)
        self.assertEqual(duplicate.status_code, 409)
        self.assertIn("already exists", duplicate.json()["detail"])

    def test_registry_search_filter_and_pagination(self):
        first = self.client.post("/api/policies/promote", json=valid_promotion_payload()).json()
        second_payload = valid_promotion_payload()
        second_payload["slug"] = "cartpole-fast-balance"
        second_payload["name"] = "Fast balance"
        second_payload["task_summary"] = "Balance CartPole quickly with this reference policy."
        second = self.client.post("/api/policies/promote", json=second_payload).json()

        search = self.client.get("/api/policies", params={"query": "fast", "limit": 1, "offset": 0}).json()
        self.assertEqual(search["total"], 1)
        self.assertEqual([item["id"] for item in search["policies"]], [second["id"]])
        page = self.client.get("/api/policies", params={"environment": "CartPole-v1", "verification": "reference", "sort": "name", "limit": 1, "offset": 1}).json()
        self.assertEqual(page["total"], 2)
        self.assertEqual([item["id"] for item in page["policies"]], [second["id"]])

    def test_checkpoint_archive_lists_legacy_files_without_claiming_evaluation(self):
        (self.tmp_path / "old-policy.zip").write_bytes(b"legacy checkpoint")
        (self.tmp_path / "another-policy.zip").write_bytes(b"another checkpoint")
        response = self.client.get("/api/policy-checkpoints", params={"query": "old", "limit": 1})
        self.assertEqual(response.status_code, 200)
        archive = response.json()
        self.assertEqual(archive["total"], 1)
        self.assertEqual(archive["checkpoints"][0]["filename"], "old-policy.zip")
        self.assertEqual(archive["checkpoints"][0]["evidence_status"], "legacy_without_run_evidence")
        self.assertNotIn("filepath", archive["checkpoints"][0])
        download = self.client.get("/api/policy-checkpoints/old-policy.zip/download")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.content, b"legacy checkpoint")
        self.assertIn("attachment", download.headers["content-disposition"])
        self.assertEqual(self.client.get("/api/policy-checkpoints/not-a-zip/download").status_code, 404)

    def test_bundle_contains_reproducibility_metadata_and_native_checkpoint(self):
        checkpoint_bytes = b"stable-baselines3-checkpoint"
        (self.tmp_path / "cartpole-reference.zip").write_bytes(checkpoint_bytes)

        artifact = self.client.post("/api/policies/promote", json=valid_promotion_payload()).json()
        response = self.client.get(f"/api/policies/{artifact['id']}/bundle")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
            self.assertEqual(
                set(bundle.namelist()),
                {
                    "README.md",
                    "provenance.json",
                    "evaluation.json",
                    "evaluation-suite.json",
                    "manifest.json",
                    "run-plan.json",
                    "model/cartpole-reference.zip",
                },
            )
            manifest = json.loads(bundle.read("manifest.json"))
            self.assertEqual(manifest["artifact_id"], artifact["id"])
            self.assertTrue(manifest["model_included"])
            self.assertEqual(manifest["model_path"], "model/cartpole-reference.zip")
            self.assertEqual(manifest["normalization"]["observations"], "none")
            run_plan = json.loads(bundle.read("run-plan.json"))
            self.assertEqual(run_plan["schema"], "rl-studio-run-plan/v1")
            self.assertEqual(run_plan["evaluation"]["seeds"], [11, 23, 37, 41, 59])
            self.assertEqual(bundle.read("model/cartpole-reference.zip"), checkpoint_bytes)

    def test_bundle_discloses_when_checkpoint_bytes_are_missing(self):
        artifact = self.client.post("/api/policies/promote", json=valid_promotion_payload("missing.zip")).json()

        response = self.client.get(f"/api/policies/{artifact['id']}/bundle")

        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
            self.assertNotIn("model/missing.zip", bundle.namelist())
            manifest = json.loads(bundle.read("manifest.json"))
            self.assertFalse(manifest["model_included"])
            self.assertEqual(manifest["model_omission_reason"], "Referenced checkpoint file is not available on this machine.")


if __name__ == "__main__":
    unittest.main()
