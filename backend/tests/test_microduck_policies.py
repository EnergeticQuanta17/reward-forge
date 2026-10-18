"""Policy-family isolation and native Microduck bundle integrity."""
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from database.policy_store import PolicyStore
from tests.test_policy_artifacts import make_client, valid_promotion_payload
from app.api import policies
from app import state
from scripts.rl_studio import inspect_bundle


class MicroduckPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.client = make_client(Path(self.temporary.name))

    def tearDown(self):
        self.temporary.cleanup()

    def test_microduck_collection_is_separate_from_humanoids_and_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PolicyStore(str(Path(directory) / "policies.db"))
            for index, environment in enumerate(["CartPole-v1", "Humanoid-v5", "Microduck-walk", "Microduck-roll"]):
                store.create({"id": str(index), "slug": str(index), "name": environment, "environment": {"id": environment},
                              "created_at": "now", "updated_at": "now"})
            self.assertEqual(store.search_policies(family="microduck")[1], 2)
            self.assertEqual(store.search_policies(family="humanoid")[1], 1)
            baselines, count = store.search_policies(family="baseline")
            self.assertEqual(count, 1)
            self.assertEqual(baselines[0]["environment"]["id"], "CartPole-v1")

    def test_microduck_bundle_preserves_native_package_and_rejects_changed_weights(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(policies, "MODEL_SAVE_PATH", directory):
            root = Path(directory)
            artifact = policies._build_artifact(policies.PolicyPromotionRequest.model_validate(valid_promotion_payload()))
            artifact["environment"] = {"id": "Microduck-kick", "revision": "pinned"}
            artifact["algorithm"] = {"id": "PPO", "revision": "upstream"}
            artifact["verification_status"] = "reference"
            checkpoint = root / "microduck.zip"
            checkpoint.write_bytes(b"native package")
            revision = artifact["latest_revision"]
            revision["evidence_provenance"] = "microduck_local_rehearsal"
            revision["source"].update(checkpoint_path=checkpoint.name, checkpoint_digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            revision["run_plan"] = {"environment_kwargs": {}, "evaluation": {"seeds": [11, 23], "threshold": .9, "max_steps": 400, "protocol_revision": "microduck-bam-rehearsal-v1"}}
            state.policy_store.create(artifact)
            response = self.client.get(f"/api/policies/{artifact['id']}/bundle")
            self.assertEqual(response.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
                self.assertEqual(bundle.read("model/microduck.zip"), checkpoint.read_bytes())
                self.assertEqual(json.loads(bundle.read("run-plan.json")), revision["run_plan"])
            bundle_path = root / "download.zip"
            bundle_path.write_bytes(response.content)
            self.assertEqual(inspect_bundle(bundle_path)["environment_id"], "Microduck-kick")
            checkpoint.write_bytes(b"changed")
            self.assertEqual(self.client.get(f"/api/policies/{artifact['id']}/bundle").status_code, 409)


if __name__ == "__main__": unittest.main()
