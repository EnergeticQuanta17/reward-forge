"""Tests for CustomRewardWrapper modes (add vs replace), per-term accounting, and info/t expressions."""
import unittest
import gymnasium as gym
import numpy as np

from rewards.expression import parse_expression, evaluate_expression
from rewards.env_wrapper import CustomRewardWrapper
from rewards.policy_manager import RewardPolicy, RewardRule


class RewardWrapperModesTest(unittest.TestCase):
    def test_expression_info_and_t(self):
        context = {
            "obs": [1.0, 2.0],
            "prev_obs": [1.0, 2.0],
            "action": [0.5],
            "original_reward": 1.0,
            "info": {"x_velocity": 2.5, "x_pos": -1.0},
            "t": 42.0,
        }
        # Parsing valid info keys and t
        self.assertAlmostEqual(evaluate_expression('info["x_velocity"] * 2.0', context), 5.0)
        self.assertAlmostEqual(evaluate_expression('t + 8.0', context), 50.0)
        self.assertAlmostEqual(evaluate_expression('info["x_pos"] + obs[0]', context), 0.0)

        # Invalid info key syntax
        for bad in ['info[0]', 'info[x]', 'info["123bad"]', 'info["invalid-char"]', 'info[""]']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_expression(bad)

        # Missing info key raises ValueError at runtime
        with self.assertRaises(ValueError):
            evaluate_expression('info["nonexistent_key"]', context)

    def test_replace_mode_vs_add_mode(self):
        env = gym.make("CartPole-v1")
        try:
            rule = RewardRule("r1", "", "Expression", reward=2.0, name="term1", expression="1.0")
            
            # Mode "add": total = original_reward + custom_reward
            policy_add = RewardPolicy("p_add", "Add Policy", "CartPole-v1", [rule], base_reward_mode="add")
            wrapper_add = CustomRewardWrapper(env, policy_add, [])
            wrapper_add.reset(seed=123)
            _, total_r_add, _, _, info_add = wrapper_add.step(0)
            orig_r = info_add["reward_breakdown"]["original_reward"]  # CartPole gives 1.0
            custom_r = info_add["reward_breakdown"]["custom_reward"]  # 2.0 * 1.0 = 2.0
            self.assertEqual(custom_r, 2.0)
            self.assertEqual(total_r_add, orig_r + 2.0)

            # Mode "replace": total = custom_reward
            policy_rep = RewardPolicy("p_rep", "Replace Policy", "CartPole-v1", [rule], base_reward_mode="replace")
            wrapper_rep = CustomRewardWrapper(env, policy_rep, [])
            wrapper_rep.reset(seed=123)
            _, total_r_rep, _, _, info_rep = wrapper_rep.step(0)
            self.assertEqual(info_rep["reward_breakdown"]["custom_reward"], 2.0)
            self.assertEqual(total_r_rep, 2.0)
        finally:
            env.close()

    def test_per_term_sums_equal_total_custom_reward(self):
        env = gym.make("CartPole-v1")
        try:
            rule1 = RewardRule("r1", "", "Expression", reward=1.5, name="center_bonus", expression="abs(obs[0]) < 1.0")
            rule2 = RewardRule("r2", "", "Expression", reward=-0.5, name="angle_penalty", expression="abs(obs[2])")
            policy = RewardPolicy("p", "Multi Term", "CartPole-v1", [rule1, rule2], base_reward_mode="replace")
            wrapper = CustomRewardWrapper(env, policy, [])

            wrapper.reset(seed=42)
            total_custom_accum = 0.0
            for step_i in range(5):
                _, total_r, term, trunc, info = wrapper.step(0)
                breakdown = info["reward_breakdown"]
                step_terms = breakdown["terms"]
                self.assertIn("center_bonus", step_terms)
                self.assertIn("angle_penalty", step_terms)
                self.assertAlmostEqual(step_terms["center_bonus"] + step_terms["angle_penalty"], breakdown["custom_reward"])
                total_custom_accum += breakdown["custom_reward"]
                if term or trunc:
                    break

            # Term totals in wrapper must match sum of step custom rewards
            term_totals = wrapper.term_totals
            self.assertAlmostEqual(term_totals["r1"] + term_totals["r2"], total_custom_accum)
        finally:
            env.close()

    def test_per_term_reset_per_episode(self):
        env = gym.make("CartPole-v1")
        try:
            rule = RewardRule("r1", "", "Expression", reward=1.0, name="step_term", expression="1.0")
            policy = RewardPolicy("p", "Step Counter", "CartPole-v1", [rule])
            wrapper = CustomRewardWrapper(env, policy, [])

            wrapper.reset(seed=1)
            for _ in range(3):
                wrapper.step(0)
            self.assertEqual(wrapper.term_totals["r1"], 3.0)

            # Reset clears term totals
            wrapper.reset(seed=2)
            self.assertEqual(wrapper.term_totals["r1"], 0.0)
            self.assertEqual(wrapper.total_custom_reward, 0.0)
            self.assertEqual(wrapper.step_count, 0)
        finally:
            env.close()

    def test_term_errors_tracked_and_resilient(self):
        env = gym.make("CartPole-v1")
        try:
            # Rule referencing a missing info key
            bad_rule = RewardRule("bad", "", "Expression", reward=1.0, name="bad_term", expression='info["missing"]')
            good_rule = RewardRule("good", "", "Expression", reward=2.0, name="good_term", expression="1.0")
            policy = RewardPolicy("p", "Fault Tolerant", "CartPole-v1", [bad_rule, good_rule], base_reward_mode="replace")
            wrapper = CustomRewardWrapper(env, policy, [])

            wrapper.reset(seed=1)
            _, reward, _, _, info = wrapper.step(0)
            # Bad term should fail safely with 0 contribution, good term works
            self.assertEqual(reward, 2.0)
            self.assertEqual(wrapper.term_errors["bad"], 1)
            self.assertEqual(wrapper.term_errors["good"], 0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
