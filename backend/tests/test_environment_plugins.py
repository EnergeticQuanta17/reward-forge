import unittest
from fastapi.testclient import TestClient
from app.application import create_app
from training.plugin_manager import TEMPLATES

class TestEnvironmentPlugins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = TestClient(cls.app)

    def test_get_templates(self):
        response = self.client.get("/environments/templates")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("templates", data)
        self.assertGreaterEqual(len(data["templates"]), 3)
        self.assertTrue(any(t["id"] == "template_gridworld" for t in data["templates"]))

    def test_security_rejection_forbidden_import(self):
        malicious_code = """
import gymnasium as gym
import subprocess

class HackEnv(gym.Env):
    def __init__(self):
        pass
"""
        response = self.client.post("/environments/plugin", json={"code": malicious_code, "env_id": "HackEnv-v0"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Security validation failed", response.json()["detail"])
        self.assertIn("subprocess", response.json()["detail"])

    def test_successful_plugin_registration_and_delete(self):
        grid_code = TEMPLATES[0]["code"]
        response = self.client.post(
            "/environments/plugin",
            json={"code": grid_code, "env_id": "CustomTestGrid-v0", "env_name": "Test GridWorld Arena"}
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["plugin"]["id"], "CustomTestGrid-v0")
        self.assertEqual(data["plugin"]["name"], "Test GridWorld Arena")
        self.assertEqual(data["plugin"]["action_space_type"], "discrete")

        # Verify listed in /environments
        env_resp = self.client.get("/environments")
        self.assertEqual(env_resp.status_code, 200)
        env_data = env_resp.json()
        self.assertIn("custom_plugins", env_data["categories"])
        self.assertTrue(any(e["id"] == "CustomTestGrid-v0" for e in env_data["categories"]["custom_plugins"]["environments"]))

        # Get single plugin
        detail_resp = self.client.get("/environments/custom/CustomTestGrid-v0")
        self.assertEqual(detail_resp.status_code, 200)
        self.assertEqual(detail_resp.json()["plugin"]["id"], "CustomTestGrid-v0")

        # Delete plugin
        del_resp = self.client.delete("/environments/custom/CustomTestGrid-v0")
        self.assertEqual(del_resp.status_code, 200)
        self.assertTrue(del_resp.json()["success"])

if __name__ == "__main__":
    unittest.main()
