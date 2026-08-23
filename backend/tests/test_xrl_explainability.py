import unittest
from fastapi.testclient import TestClient
from app.application import create_app
from schemas.xrl import WhatIfRequest
from utils.xrl_mock import evaluate_what_if_mock, generate_episode


class TestXrlExplainability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = TestClient(cls.app)

    def test_xrl_episodes_list(self):
        response = self.client.get("/xrl/episodes?count=3")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data), 3)
        self.assertIn("episode_id", data[0])
        self.assertIn("total_steps", data[0])
        self.assertIn("total_reward", data[0])

    def test_xrl_single_episode_with_attributions(self):
        response = self.client.get("/xrl/episodes/1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("steps", data)
        self.assertGreater(len(data["steps"]), 0)
        step_1 = data["steps"][0]
        self.assertIn("explanation", step_1)
        exp = step_1["explanation"]
        self.assertIn("feature_attributions", exp)
        self.assertIn("is_pivotal", exp)
        self.assertIn("entropy", exp)
        self.assertGreater(len(exp["feature_attributions"]), 0)

    def test_xrl_what_if_counterfactual_endpoint(self):
        req_payload = {
            "observation": {
                "Cart Position": 0.05,
                "Cart Velocity": -0.1,
                "Pole Angle": 0.18,
                "Pole Angular Velocity": 0.35,
            },
            "original_action": 0,
            "algorithm": "DQN",
        }
        response = self.client.post("/xrl/what-if", json=req_payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("chosen_action", data)
        self.assertIn("chosen_action_name", data)
        self.assertIn("confidence_score", data)
        self.assertIn("decision_shifted", data)
        self.assertIn("shift_explanation", data)
        self.assertIn("feature_attributions", data)
        self.assertEqual(len(data["feature_attributions"]), 4)

    def test_xrl_what_if_mock_direct(self):
        req = WhatIfRequest(
            observation={"Pole Angle": 0.25, "Cart Velocity": 0.5},
            original_action=0,
            algorithm="PPO",
        )
        res = evaluate_what_if_mock(req)
        self.assertIsNotNone(res.chosen_action)
        self.assertGreater(len(res.feature_attributions), 0)


if __name__ == "__main__":
    unittest.main()
