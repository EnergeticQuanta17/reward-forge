import tempfile
import unittest
import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import state
from app.api import lineage
from database.lineage_store import LineageStore
from database.session_store import SessionStore
from core.config import ALLOWED_ORIGIN_REGEX


BASE_CONFIG = {
    "environment": {"id": "CartPole-v1", "revision": "gymnasium-1.2.0"},
    "algorithm": {"id": "DQN", "revision": "sb3-2.7.0"},
    "training": {
        "total_timesteps": 50_000,
        "hyperparameters": {"learning_rate": 0.0001, "gamma": 0.99, "target_update_interval": 50},
    },
    "evaluation": {"seeds": [11, 23, 37, 41, 59], "threshold": 50},
}


def root_payload(name: str = "CartPole DQN baseline") -> dict:
    return {
        "name": name,
        "hypothesis": "A DQN baseline establishes the control result for later ablations.",
        "environment_id": "CartPole-v1",
        "algorithm_id": "DQN",
        "config_snapshot": BASE_CONFIG,
        "status": "completed",
        "evaluation": {"primary_metric": "mean_episode_return", "estimate": 56.8, "gate_decision": "passed", "seed_count": 5},
    }


class ExperimentLineageApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        directory = Path(self.temp_dir.name)
        state.lineage_store = LineageStore(str(directory / "lineage.db"))
        state.session_store = SessionStore(str(directory / "sessions.db"))
        app = FastAPI()
        app.include_router(lineage.router)
        self.client = TestClient(app)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_root(self) -> dict:
        response = self.client.post("/api/experiment-lineage/roots", json=root_payload())
        self.assertEqual(response.status_code, 201)
        return response.json()

    def test_short_hypothesis_draft_can_be_saved_and_assigned_without_starting_compute(self):
        payload = {**root_payload("aaa"), "hypothesis": "aaaa"}
        payload.pop("status")
        payload.pop("evaluation")
        response = self.client.post("/api/experiment-lineage/roots", json=payload)
        self.assertEqual(response.status_code, 201)
        draft = response.json()
        self.assertEqual(draft["hypothesis"], "aaaa")
        self.assertEqual(draft["status"], "draft")
        self.assertIsNone(draft["session_id"])
        project = self.client.post("/api/projects", json={"name": "Humanoid testing"}).json()
        assigned = self.client.put(f"/api/projects/{project['id']}/roots/{draft['id']}")
        self.assertEqual(assigned.status_code, 200)
        self.assertEqual(assigned.json()["root_ids"], [draft["id"]])
        self.assertEqual(self.client.get(f"/api/experiment-lineage/{draft['id']}").json()["config_snapshot"], BASE_CONFIG)

    def test_blank_draft_hypothesis_is_rejected(self):
        response = self.client.post("/api/experiment-lineage/roots", json={**root_payload(), "hypothesis": "   "})
        self.assertEqual(response.status_code, 422)

    def test_root_and_branch_are_returned_parent_before_child_with_server_diff(self):
        root = self.create_root()
        branch_config = {**BASE_CONFIG, "training": {**BASE_CONFIG["training"], "hyperparameters": {**BASE_CONFIG["training"]["hyperparameters"], "target_update_interval": 100}}}

        response = self.client.post(
            f"/api/experiment-lineage/{root['id']}/branches",
            json={
                "name": "Slower target updates",
                "hypothesis": "A slower target update interval reduces oscillation without changing the seed budget.",
                "config_snapshot": branch_config,
            },
        )

        self.assertEqual(response.status_code, 201)
        branch = response.json()
        self.assertEqual(branch["parent_id"], root["id"])
        self.assertEqual(branch["root_id"], root["id"])
        self.assertEqual(branch["relation"], "fork")
        self.assertEqual(branch["status"], "draft")
        self.assertEqual(branch["change_set"], [{"path": "training.hyperparameters.target_update_interval", "before": 50, "after": 100}])
        self.assertNotEqual(branch["config_hash"], root["config_hash"])

        tree = self.client.get("/api/experiment-lineage").json()["nodes"]
        self.assertEqual([node["id"] for node in tree], [root["id"], branch["id"]])

    def test_branch_with_no_configuration_change_is_rejected(self):
        root = self.create_root()
        response = self.client.post(
            f"/api/experiment-lineage/{root['id']}/branches",
            json={
                "name": "No-op branch",
                "hypothesis": "This branch intentionally changes nothing and must be rejected by the server.",
                "config_snapshot": BASE_CONFIG,
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("at least one configuration field", response.json()["detail"])

    def test_single_factor_ablation_creates_unique_grouped_variants_atomically(self):
        root = self.create_root()
        response = self.client.post(
            "/api/ablation-studies",
            json={
                "name": "Target update sweep",
                "hypothesis": "Target update cadence changes value stability while every other control remains fixed.",
                "baseline_node_id": root["id"],
                "parameter_path": "training.hyperparameters.target_update_interval",
                "values": [10, 100, 200],
            },
        )

        self.assertEqual(response.status_code, 201)
        study = response.json()
        self.assertEqual(study["baseline_node_id"], root["id"])
        self.assertEqual(len(study["variant_node_ids"]), 3)
        tree = self.client.get("/api/experiment-lineage").json()
        variants = [node for node in tree["nodes"] if node.get("ablation_study_id") == study["id"]]
        self.assertEqual([node["change_set"][0]["after"] for node in variants], [10, 100, 200])
        self.assertTrue(all(len(node["change_set"]) == 1 for node in variants))

    def test_ablation_rejects_duplicate_values_and_unknown_parameter_path(self):
        root = self.create_root()
        base = {
            "name": "Invalid sweep",
            "hypothesis": "This study request is invalid and should keep the baseline untouched.",
            "baseline_node_id": root["id"],
            "parameter_path": "training.hyperparameters.target_update_interval",
            "values": [10, 10],
        }
        duplicate = self.client.post("/api/ablation-studies", json=base)
        self.assertEqual(duplicate.status_code, 422)
        self.assertIn("unique", duplicate.json()["detail"])

        unknown = self.client.post("/api/ablation-studies", json={**base, "parameter_path": "training.hyperparameters.missing", "values": [10, 20]})
        self.assertEqual(unknown.status_code, 422)
        self.assertIn("does not exist", unknown.json()["detail"])

        unchanged = self.client.post("/api/ablation-studies", json={**base, "values": [10, 50]})
        self.assertEqual(unchanged.status_code, 422)
        self.assertIn("baseline value", unchanged.json()["detail"])

        tree = self.client.get("/api/experiment-lineage").json()
        self.assertEqual(len(tree["nodes"]), 1)
        self.assertEqual(tree["studies"], [])

    def test_unlinked_sessions_are_projected_as_legacy_roots_and_linked_sessions_are_not_duplicated(self):
        state.session_store.upsert(
            session_id="session_legacy",
            name="Legacy CartPole run",
            environment_id="CartPole-v1",
            algorithm_name="DQN",
            status="completed",
            created_at="2026-09-20T10:00:00Z",
            hyperparameters={"learning_rate": 0.001},
            final_reward=42.0,
        )
        first_tree = self.client.get("/api/experiment-lineage").json()["nodes"]
        self.assertEqual(len(first_tree), 1)
        self.assertTrue(first_tree[0]["legacy"])
        self.assertEqual(first_tree[0]["session_id"], "session_legacy")

        linked = root_payload("Registered legacy run")
        linked["session_id"] = "session_legacy"
        self.assertEqual(self.client.post("/api/experiment-lineage/roots", json=linked).status_code, 201)
        second_tree = self.client.get("/api/experiment-lineage").json()["nodes"]
        self.assertEqual(len(second_tree), 1)
        self.assertFalse(second_tree[0]["legacy"])

    def test_legacy_root_is_materialized_when_it_is_branched(self):
        state.session_store.upsert(
            session_id="session_branchable",
            name="Historical control run",
            environment_id="CartPole-v1",
            algorithm_name="DQN",
            status="completed",
            created_at="2026-09-20T10:00:00Z",
            hyperparameters={"learning_rate": 0.001},
            final_reward=42.0,
        )
        legacy = self.client.get("/api/experiment-lineage").json()["nodes"][0]
        changed = {
            **legacy["config_snapshot"],
            "training": {
                **legacy["config_snapshot"]["training"],
                "hyperparameters": {"learning_rate": 0.0005},
            },
        }

        response = self.client.post(
            f"/api/experiment-lineage/{legacy['id']}/branches",
            json={
                "name": "Historical learning-rate fork",
                "hypothesis": "A lower learning rate should improve stability over the imported historical control.",
                "config_snapshot": changed,
            },
        )

        self.assertEqual(response.status_code, 201)
        branch = response.json()
        self.assertEqual(branch["parent_id"], legacy["id"])
        self.assertEqual(branch["root_id"], legacy["id"])
        tree = self.client.get("/api/experiment-lineage").json()["nodes"]
        self.assertEqual(len(tree), 2)
        materialized = next(node for node in tree if node["id"] == legacy["id"])
        self.assertFalse(materialized["legacy"])
        self.assertEqual(materialized["session_id"], "session_branchable")

    def test_missing_parent_returns_clear_not_found(self):
        response = self.client.post(
            "/api/experiment-lineage/missing/branches",
            json={"name": "Orphan", "hypothesis": "An orphan branch must not be silently created in the tree.", "config_snapshot": BASE_CONFIG},
        )
        self.assertEqual(response.status_code, 404)
        self.assertIn("missing", response.json()["detail"])

    def test_project_can_organize_existing_and_new_experiment_roots(self):
        root = self.create_root()
        project_response = self.client.post(
            "/api/projects",
            json={"name": "CartPole stability", "description": "Study target updates and discount factors."},
        )
        self.assertEqual(project_response.status_code, 201)
        project = project_response.json()
        self.assertEqual(project["root_ids"], [])

        assign = self.client.put(f"/api/projects/{project['id']}/roots/{root['id']}")
        self.assertEqual(assign.status_code, 200)
        self.assertEqual(assign.json()["root_ids"], [root["id"]])
        self.assertEqual(self.client.get("/api/projects").json()["projects"][0]["root_ids"], [root["id"]])

        branch_config = {**BASE_CONFIG, "training": {**BASE_CONFIG["training"], "total_timesteps": 60_000}}
        branch = self.client.post(f"/api/experiment-lineage/{root['id']}/branches", json={
            "name": "Longer budget",
            "hypothesis": "A longer budget should separate convergence from early stopping.",
            "config_snapshot": branch_config,
        }).json()
        self.assertEqual(branch["root_id"], root["id"])

    def test_project_assignment_rejects_unknown_root_and_unknown_project(self):
        root = self.create_root()
        project = self.client.post("/api/projects", json={"name": "CartPole stability", "description": "Study reproducible controls."}).json()
        self.assertEqual(self.client.put(f"/api/projects/{project['id']}/roots/missing").status_code, 404)
        self.assertEqual(self.client.put(f"/api/projects/missing/roots/{root['id']}").status_code, 404)

    def test_project_can_adopt_a_historical_run_without_duplicating_it(self):
        state.session_store.upsert(
            session_id="historical_project_run", environment_id="CartPole-v1", algorithm_name="DQN",
            status="completed", created_at="2026-09-20T10:00:00Z", final_reward=42.0,
        )
        root = self.client.get("/api/experiment-lineage").json()["nodes"][0]
        project = self.client.post("/api/projects", json={"name": "Imported controls"}).json()
        assigned = self.client.put(f"/api/projects/{project['id']}/roots/{root['id']}")
        self.assertEqual(assigned.status_code, 200)
        self.assertEqual(assigned.json()["root_ids"], [root["id"]])
        tree = self.client.get("/api/experiment-lineage").json()["nodes"]
        self.assertEqual(len(tree), 1)
        self.assertEqual(tree[0]["id"], root["id"])
        self.assertFalse(tree[0]["legacy"])

        reopened = LineageStore(state.lineage_store.db_path)
        self.assertEqual(reopened.list_projects()[0]["root_ids"], [root["id"]])

    def test_initialized_sessions_without_work_are_not_experiment_roots(self):
        state.session_store.upsert(
            session_id="empty_session", environment_id="CartPole-v1", algorithm_name="DQN",
            status="idle", created_at="2026-09-20T10:00:00Z", total_timesteps=50000,
        )
        state.session_store.upsert(
            session_id="trained_session", environment_id="CartPole-v1", algorithm_name="DQN",
            status="completed", created_at="2026-09-20T11:00:00Z", total_timesteps=50000,
        )
        nodes = self.client.get("/api/experiment-lineage").json()["nodes"]
        self.assertEqual([node["session_id"] for node in nodes], ["trained_session"])

    def test_tailnet_browser_origin_is_allowed(self):
        self.assertIsNotNone(re.fullmatch(ALLOWED_ORIGIN_REGEX, "http://100.84.147.46:4173"))
        self.assertIsNone(re.fullmatch(ALLOWED_ORIGIN_REGEX, "http://100.128.0.1:4173"))


class ForgeLineageNormalizationTests(unittest.TestCase):
    """Forge-created nodes are persisted without name/status; the API must fill them from real forge records."""

    def setUp(self):
        from database.forge_store import ForgeStore
        self.temp_dir = tempfile.TemporaryDirectory()
        directory = Path(self.temp_dir.name)
        self.previous = (state.lineage_store, state.session_store, getattr(state, "forge_store", None), getattr(state, "policy_store", None))
        state.lineage_store = LineageStore(str(directory / "lineage.db"))
        state.session_store = SessionStore(str(directory / "sessions.db"))
        state.forge_store = ForgeStore(str(directory / "forge.db"))
        state.policy_store = None
        app = FastAPI()
        app.include_router(lineage.router)
        self.client = TestClient(app)

    def tearDown(self):
        state.lineage_store, state.session_store, state.forge_store, state.policy_store = self.previous
        self.temp_dir.cleanup()

    def test_forge_root_and_candidate_get_names_status_and_provenance(self):
        from forge.models import ForgeRecord, RewardCandidate, RewardTerm
        root = state.lineage_store.create_root({
            "hypothesis": "hopper hops backwards",
            "environment_id": "Hopper-v5",
            "algorithm_id": "PPO",
            "config_snapshot": {"environment_id": "Hopper-v5", "algorithm_id": "PPO", "preset": "quick", "contract": {}},
        })
        child = state.lineage_store.create_branch(root["id"], {
            "hypothesis": "Reward negative x velocity directly.",
            "environment_id": "Hopper-v5",
            "algorithm_id": "PPO",
            "config_snapshot": {"policy_id": "p1", "base_reward_mode": "replace", "terms": [], "timesteps": 1000, "seed": 42},
        })
        state.lineage_store.attach_session(child["id"], "sess-1", "completed")
        forge = state.forge_store.create_forge(ForgeRecord(id="forge_test", goal="hopper hops backwards", environment_id="Hopper-v5", status="completed", lineage_root_id=root["id"]))
        state.forge_store.save_candidate(RewardCandidate(
            id="forge_test_c0", forge_id=forge.id, label="Backward velocity", strategy="Reward negative x velocity directly.",
            terms=[RewardTerm(name="back", expression="-info['x_velocity']", weight=1.0, intent="go backwards")],
            status="evaluated", score=1.25, lineage_node_id=child["id"],
        ))

        tree = self.client.get("/api/experiment-lineage").json()
        by_id = {node["id"]: node for node in tree["nodes"]}
        self.assertEqual(by_id[root["id"]]["status"], "completed")
        self.assertIn("hopper hops backwards", by_id[root["id"]]["name"])
        self.assertEqual(by_id[child["id"]]["name"], "Backward velocity")

        detail = self.client.get(f"/api/experiment-lineage/{child['id']}").json()
        self.assertEqual(detail["forge"]["forge_id"], "forge_test")
        self.assertEqual(detail["forge"]["role"], "candidate")
        self.assertEqual(detail["forge"]["candidate"]["score"], 1.25)
        self.assertEqual(detail["parent"]["id"], root["id"])

        root_detail = self.client.get(f"/api/experiment-lineage/{root['id']}").json()
        self.assertEqual(root_detail["forge"]["role"], "root")
        self.assertEqual(root_detail["children"][0]["forge_score"], 1.25)

    def test_manual_nodes_have_no_forge_provenance(self):
        root = self.client.post("/api/experiment-lineage/roots", json=root_payload()).json()
        detail = self.client.get(f"/api/experiment-lineage/{root['id']}").json()
        self.assertIsNone(detail["forge"])
        self.assertEqual(detail["children"], [])


if __name__ == "__main__":
    unittest.main()
