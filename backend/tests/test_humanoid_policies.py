"""Real simulator checks for humanoid policy evaluation and catalog isolation."""
import tempfile
import hashlib
import io
import json
import unittest
import zipfile
from pathlib import Path

from database.policy_store import PolicyStore
from policy_loop.evaluator import evaluate_checkpoint
from app import state
from app.api import policies
from scripts.rl_studio import inspect_bundle
from tests.test_policy_artifacts import make_client, valid_promotion_payload


class HumanoidPolicyTests(unittest.TestCase):
    def test_gallery_shows_latest_checkpoint_for_each_skill_and_archive_retains_every_run(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PolicyStore(str(Path(directory) / "policies.db"))
            for index in range(2):
                store.create({"id": str(index), "slug": str(index), "name": "Finding balance",
                              "skill_id": "humanoid-stand", "environment": {"id": "Humanoid-v5"},
                              "created_at": f"2026-10-01T00:00:0{index}Z", "updated_at": f"2026-10-01T00:00:0{index}Z"})
            gallery, total = store.search_policies(family="humanoid", latest_per_skill=True)
            self.assertEqual(total, 1)
            self.assertEqual(gallery[0]["id"], "1")
            archive, total = store.search_policies(family="humanoid")
            self.assertEqual(total, 2)

    def test_local_humanoid_bundle_preserves_plan_and_rejects_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            client = make_client(root)
            payload = valid_promotion_payload("humanoid.zip")
            artifact = policies._build_artifact(policies.PolicyPromotionRequest.model_validate(payload))
            artifact["environment"] = {"id": "Humanoid-v5", "revision": "1.2.0"}
            artifact["algorithm"] = {"id": "PPO", "revision": "2.7.0"}
            artifact["verification_status"] = "reference"
            revision = artifact["latest_revision"]
            revision["evidence_provenance"] = "local_training_evaluation"
            checkpoint = root / "humanoid.zip"
            checkpoint.write_bytes(b"original checkpoint")
            revision["source"]["checkpoint_digest"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            revision["run_plan"] = {"environment_kwargs": {"forward_reward_weight": 0}, "evaluation": {
                "seeds": [11, 23], "threshold": 1000, "max_steps": 500,
                "protocol_revision": "humanoid-deterministic-v1"}}
            state.policy_store.create(artifact)
            response = client.get(f"/api/policies/{artifact['id']}/bundle")
            self.assertEqual(response.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
                self.assertEqual(json.loads(bundle.read("run-plan.json")), revision["run_plan"])
                self.assertEqual(json.loads(bundle.read("evaluation-suite.json"))["environment_kwargs"], {"forward_reward_weight": 0})
            bundle_path = root / "bundle.zip"
            bundle_path.write_bytes(response.content)
            self.assertEqual(inspect_bundle(bundle_path)["environment_kwargs"], {"forward_reward_weight": 0})
            checkpoint.write_bytes(b"different checkpoint")
            self.assertEqual(client.get(f"/api/policies/{artifact['id']}/bundle").status_code, 409)

    def test_humanoid_ppo_evaluates_declared_environment_settings(self):
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        settings = {"forward_reward_weight": 0.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "standing.zip"
            env = gym.make("Humanoid-v5", **settings)
            try:
                model = PPO("MlpPolicy", env, seed=7, n_steps=16, batch_size=16, n_epochs=1, device="cpu")
                model.learn(32)
                model.save(path)
            finally:
                env.close()
            result = evaluate_checkpoint(path, "Humanoid-v5", "PPO", [11, 23], 100, 20, environment_kwargs=settings)
            self.assertEqual(result["protocol_revision"], "humanoid-deterministic-v1")
            self.assertEqual(result["environment_kwargs"], settings)
            self.assertEqual([item["seed"] for item in result["episodes"]], [11, 23])
            self.assertTrue(all(0 < item["length"] <= 20 for item in result["episodes"]))
            self.assertTrue(all("distance_m" in item for item in result["episodes"]))

    def test_humanoid_catalog_excludes_cartpole_and_baselines_exclude_humanoids(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PolicyStore(str(Path(directory) / "policies.db"))
            for index, environment in enumerate(["CartPole-v1", "Humanoid-v5", "HumanoidStandup-v5"]):
                store.create({"id": str(index), "slug": str(index), "name": environment,
                              "environment": {"id": environment}, "created_at": "now", "updated_at": "now"})
            robots, count = store.search_policies(family="humanoid")
            self.assertEqual(count, 2)
            self.assertEqual({item["environment"]["id"] for item in robots}, {"Humanoid-v5", "HumanoidStandup-v5"})
            baselines, count = store.search_policies(family="baseline")
            self.assertEqual(count, 1)
            self.assertEqual(baselines[0]["environment"]["id"], "CartPole-v1")

    def test_packaged_humanoid_observation_normalization_matches_manual_rollout(self):
        import gymnasium as gym
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = gym.make("Humanoid-v5")
            try:
                model = PPO("MlpPolicy", env, seed=7, n_steps=16, batch_size=16, device="cpu")
                model.save(root / "weights.zip")
                stats = {"mean": [100.0] * env.observation_space.shape[0], "var": [1.0] * env.observation_space.shape[0], "epsilon": 1e-8, "clip_obs": 10.0}
                observation, _ = env.reset(seed=11)
                expected = 0
                for _ in range(20):
                    normalized = np.clip((observation - np.array(stats["mean"])) / np.sqrt(np.array(stats["var"]) + stats["epsilon"]), -10, 10).astype(np.float32)
                    action, _ = model.predict(normalized, deterministic=True)
                    observation, reward, terminated, truncated, _ = env.step(action)
                    expected += reward
                    if terminated or truncated:
                        break
                with zipfile.ZipFile(root / "package.zip", "w") as bundle:
                    bundle.write(root / "weights.zip", "model_weights.zip")
                    bundle.writestr("observation-normalization.json", json.dumps(stats))
            finally:
                env.close()
            result = evaluate_checkpoint(root / "package.zip", "Humanoid-v5", "PPO", [11], 100, 20)
            self.assertAlmostEqual(result["episodes"][0]["return"], expected, places=3)
