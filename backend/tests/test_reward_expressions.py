import tempfile
from pathlib import Path
import unittest

import gymnasium as gym
import numpy as np

from rewards.expression import evaluate_expression, parse_expression
from rewards.env_wrapper import CustomRewardWrapper
from rewards.policy_manager import RewardPolicy, RewardPolicyManager, RewardRule


class RewardExpressionsTest(unittest.TestCase):
    def test_numeric_formula_and_conditionals(self):
        context = {"obs": [1, 0, 2], "prev_obs": [.5, 0, 3], "action": [.2], "original_reward": -3}
        self.assertAlmostEqual(evaluate_expression("obs[0] - 0.05 * obs[2] ** 2", context), .8)
        self.assertAlmostEqual(evaluate_expression("obs[0] - prev_obs[0] - abs(action[0])", context), .3)
        self.assertEqual(evaluate_expression("1 if abs(obs[2]) < 3 and obs[0] > 0 else -1", context), 1)
        self.assertEqual(evaluate_expression("clip(original_reward, -2, 2)", context), -2)

    def test_only_numeric_language_is_allowed(self):
        for formula in ["__import__('os')", "obs.__class__", "[x for x in obs]", "open('file')", "obs[-1]", "obs[0:2]", "obs[obs[0]]", "2 ** 10000", "2 ** obs[0]", "'text'", "1e999", "abs(x=1)", "min()"]:
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                parse_expression(formula)
        with self.assertRaises(ValueError):
            parse_expression("1+" * 1000)

    def test_invalid_runtime_results(self):
        for formula in ["1 / 0", "sqrt(-1)", "obs[8]", "1e300 ** 8", "(((10 ** 8) ** 8) ** 8) ** 8"]:
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                evaluate_expression(formula, {"obs": [0]})

    def test_validation_and_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = RewardPolicyManager(directory)
            rule = RewardRule("custom", "", "Expression", reward=.5, name="Upright and smooth", expression="obs[0] - .05 * obs[2] ** 2")
            policy = RewardPolicy("policy", "My reward", "Pendulum-v1", [rule])
            config = {"id": "Pendulum-v1", "observation_space": {"type": "Box", "shape": [3]}, "action_space": {"type": "Box", "shape": [1]}}
            self.assertTrue(manager.validate_policy(policy, config)["valid"])
            self.assertTrue(manager.save_policy(policy))
            restored = manager.load_policy("Pendulum-v1", "policy")
            self.assertEqual(restored.rules[0].expression, rule.expression)
            self.assertEqual(restored.rules[0].name, rule.name)
            for expression in ["obs[3]", "prev_obs[3]", "action[1]", "__import__('os')"]:
                rule.expression = expression
                self.assertFalse(manager.validate_policy(policy, config)["valid"])
            rule.expression = "1"
            rule.name = ""
            self.assertFalse(manager.validate_policy(policy, config)["valid"])
            rule.name = "My reward"
            rule.reward = float("nan")
            self.assertFalse(manager.validate_policy(policy, config)["valid"])

    def test_real_pendulum_step_uses_formula_and_preserves_base_reward(self):
        env = gym.make("Pendulum-v1")
        formula = "obs[0] - 0.05 * obs[2] ** 2 - abs(action[0])"
        rule = RewardRule("custom", "", "Expression", reward=.5, name="Balance", expression=formula)
        wrapper = CustomRewardWrapper(env, RewardPolicy("p", "Balance", "Pendulum-v1", [rule]), [])
        try:
            previous, _ = wrapper.reset(seed=42)
            obs, reward, _, _, info = wrapper.step(np.array([.25], dtype=np.float32))
            breakdown = info["reward_breakdown"]
            expected = .5 * evaluate_expression(formula, {"obs": obs, "prev_obs": previous, "action": [.25], "original_reward": breakdown["original_reward"]})
            self.assertAlmostEqual(breakdown["custom_reward"], expected, places=6)
            self.assertAlmostEqual(reward, breakdown["original_reward"] + expected, places=6)
            self.assertEqual(breakdown["rule_activations"]["custom"], 1)
        finally:
            wrapper.close()

    def test_existing_rules_still_work_alongside_formulas(self):
        env = gym.make("Pendulum-v1")
        rules = [RewardRule("old", "Angle", "Goes Above", threshold=-2, reward=1), RewardRule("new", "", "Expression", reward=2, name="Constant bonus", expression="0.25")]
        wrapper = CustomRewardWrapper(env, RewardPolicy("p", "Combined", "Pendulum-v1", rules), ["Angle"])
        try:
            wrapper.reset(seed=7)
            _, reward, _, _, info = wrapper.step(np.array([0], dtype=np.float32))
            self.assertEqual(info["reward_breakdown"]["custom_reward"], 1.5)
            self.assertAlmostEqual(reward, info["reward_breakdown"]["original_reward"] + 1.5)
        finally:
            wrapper.close()


class RewardExpressionHandlerTest(unittest.IsolatedAsyncioTestCase):
    async def test_save_handler_accepts_formula_and_rejects_invalid_input(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        from app.websocket.handlers import reward as handler

        config = {"id": "Pendulum-v1", "observation_space": {"type": "Box", "shape": [3]}, "action_space": {"type": "Box", "shape": [1]}}
        with tempfile.TemporaryDirectory() as directory:
            manager = RewardPolicyManager(directory)
            transport = SimpleNamespace(send_message=AsyncMock())
            with patch.object(handler, "get_config_manager", return_value=SimpleNamespace(get_environment=lambda _: config)), patch.object(handler, "get_reward_policy_manager", return_value=manager), patch.object(handler.state, "manager", transport):
                policy = RewardPolicy("custom-pendulum", "Custom balance", "Pendulum-v1", [RewardRule("custom", "", "Expression", reward=.5, name="Balance", expression="obs[0] - obs[2] ** 2")])
                await handler.handle_save_reward_policy("test", {"policy": policy.to_dict()})
                message = json.loads(transport.send_message.call_args.args[1])
                self.assertEqual(message["type"], "reward_policy_saved")
                self.assertEqual(manager.load_policy("Pendulum-v1", policy.id).rules[0].expression, "obs[0] - obs[2] ** 2")
                policy.id = "invalid"
                policy.rules[0].expression = "obs[4]"
                await handler.handle_save_reward_policy("test", {"policy": policy.to_dict()})
                message = json.loads(transport.send_message.call_args.args[1])
                self.assertEqual(message["type"], "reward_policy_validation_error")
                self.assertIn("outside", message["data"]["errors"][0])
                self.assertFalse(list(Path(directory).rglob("invalid.json")))


if __name__ == "__main__":
    unittest.main()
