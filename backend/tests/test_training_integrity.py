"""Regression checks for learner parameters, real IPPO updates and explanations."""
from types import SimpleNamespace
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import unittest
import torch
from stable_baselines3 import DQN, PPO

from utils.serialization import validate_hyperparameters
from multiagent.algorithm_manager import IndependentPPOTrainer
from explainability.handler import ExplainableAIHandler


class JointBandit:
    agent_ids = ['a', 'b']
    num_agents = 2
    observation_spaces = {agent: gym.spaces.Box(-1, 1, (2,), dtype=np.float32) for agent in agent_ids}
    action_spaces = {agent: gym.spaces.Discrete(2) for agent in agent_ids}

    def __init__(self):
        self.steps = 0

    def reset(self, seed=None):
        self.elapsed = 0
        return {agent: np.array([1, 0], np.float32) for agent in self.agent_ids}, {}

    def step(self, actions):
        self.steps += 1
        self.elapsed += 1
        return (
            {agent: np.array([1, 0], np.float32) for agent in self.agent_ids},
            {agent: float(actions[agent] == 1) for agent in self.agent_ids},
            {agent: self.elapsed == 4 for agent in self.agent_ids},
            {agent: False for agent in self.agent_ids},
            {agent: {} for agent in self.agent_ids},
        )


def test_ippo_updates_every_agent_from_joint_environment():
    env = JointBandit()
    trainer = IndependentPPOTrainer(env, {'seed': 3, 'n_steps': 8, 'batch_size': 4, 'n_epochs': 2}, 'test')
    before = {agent: {name: value.clone() for name, value in model.policy.state_dict().items()}
              for agent, model in trainer.policies.items()}
    trainer.train(18)  # two full rollouts plus a short final rollout
    assert env.steps == 18
    for agent, model in trainer.policies.items():
        assert any(not torch.equal(before[agent][name], value) for name, value in model.policy.state_dict().items())
        assert model.num_timesteps == 18
        assert model._n_updates == 6


def check_explanation(algorithm):
    env = gym.make('CartPole-v1')
    try:
        model = algorithm('MlpPolicy', env, seed=7)
        handler = ExplainableAIHandler(SimpleNamespace(active_sessions={}))
        obs = np.zeros(4, np.float32)
        if algorithm is DQN:
            with torch.no_grad():
                model.q_net.q_net[-1].weight.zero_()
                model.q_net.q_net[-1].bias.copy_(torch.tensor([2., -2.]))
            explanation = handler._explain_dqn_action(model, obs, 1, 'test')
            assert abs(explanation['confidence_score'] - 0.0179862) < 1e-6
            assert explanation['confidence_semantics'] == 'softmax_q_score_not_calibrated'
        else:
            explanation = handler._explain_policy_gradient_action(model, obs, 1, 'test')
            assert explanation['confidence_semantics'] == 'policy_action_probability_not_calibrated'
        assert len(explanation['confidence_heatmap']) == 1
        assert abs(sum(explanation['confidence_heatmap'][0]) - 1.) < 0.001
        assert abs(explanation['confidence_heatmap'][0][1] - explanation['confidence_score']) < 0.001
    finally:
        env.close()


def test_generic_explanation_does_not_invent_confidence():
    handler = ExplainableAIHandler(SimpleNamespace(active_sessions={}))
    result = handler._explain_generic_action(None, np.zeros(4), 0, 'test')
    assert result['confidence_score'] is None
    assert result['entropy'] is None
    assert result['confidence_heatmap'] == []


class TrainingIntegrityTests(unittest.TestCase):
    def test_seeds(self):
        for algorithm in ['DQN', 'PPO', 'A2C', 'SAC', 'TD3']:
            for seed in [0, 17, '42', None]:
                with self.subTest(algorithm=algorithm, seed=seed):
                    params = validate_hyperparameters(algorithm, {'seed': seed})
                    self.assertEqual(params.get('seed', 'missing'), int(seed) if seed is not None else None)

    def test_invalid_seeds(self):
        for seed in [-1, 1.5, True, 'oops', 2**32]:
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, 'seed'):
                validate_hyperparameters('PPO', {'seed': seed})

    def test_main_learner_receives_seed_and_initializes_reproducibly(self):
        from training.algorithm_manager import AlgorithmManager
        for algorithm in ['DQN', 'PPO']:
            first_env, second_env = gym.make('CartPole-v1'), gym.make('CartPole-v1')
            try:
                manager = AlgorithmManager()
                first = manager.create_algorithm('a', algorithm, first_env, seed=17)
                second = manager.create_algorithm('b', algorithm, second_env, seed=17)
                self.assertEqual(first.seed, 17)
                self.assertEqual(second.seed, 17)
                for name, value in first.policy.state_dict().items():
                    self.assertTrue(torch.equal(value, second.policy.state_dict()[name]))
                np.testing.assert_array_equal(first.get_env().reset(), second.get_env().reset())
            finally:
                first_env.close()
                second_env.close()

    def test_ippo_single_tail_is_not_dropped(self):
        env = JointBandit()
        trainer = IndependentPPOTrainer(env, {'seed': 3, 'n_steps': 8, 'batch_size': 4, 'n_epochs': 1}, 'tail')
        trainer.train(9)
        self.assertEqual(env.steps, 9)
        for model in trainer.policies.values():
            self.assertEqual(model.num_timesteps, 9)
            self.assertEqual(model._n_updates, 1)

    def test_ippo_truncation_bootstraps_terminal_value(self):
        class TimeLimitedBandit(JointBandit):
            def step(self, actions):
                obs, rewards, dones, truncated, info = super().step(actions)
                return obs, {agent: 0. for agent in self.agent_ids}, {agent: False for agent in self.agent_ids}, dones, info
        trainer = IndependentPPOTrainer(TimeLimitedBandit(), {'seed': 3, 'n_steps': 4, 'batch_size': 4, 'n_epochs': 1}, 'timeout')
        for model in trainer.policies.values():
            with torch.no_grad():
                model.policy.value_net.weight.zero_()
                model.policy.value_net.bias.fill_(2.)
        trainer.train(4)
        for model in trainer.policies.values():
            self.assertAlmostEqual(float(model.rollout_buffer.rewards[-1, 0]), 1.98, places=5)

    def test_ippo_rejects_asynchronous_episode_endings(self):
        class AsyncBandit(JointBandit):
            def step(self, actions):
                obs, rewards, dones, truncated, info = super().step(actions)
                dones['a'] = True
                return obs, rewards, dones, truncated, info
        trainer = IndependentPPOTrainer(AsyncBandit(), {'n_steps': 4, 'batch_size': 4}, 'async')
        with self.assertRaisesRegex(NotImplementedError, 'synchronized'):
            trainer.train(4)

    def test_ippo_updates(self):
        test_ippo_updates_every_agent_from_joint_environment()

    def test_ippo_loaded_policies_can_continue_training(self):
        trainer = IndependentPPOTrainer(JointBandit(), {'seed': 3, 'n_steps': 4, 'batch_size': 4, 'n_epochs': 1}, 'resume')
        trainer.train(4)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'joint')
            trainer.save(path)
            trainer.load(path)
            trainer.train(4)
        for model in trainer.policies.values():
            self.assertEqual(model.num_timesteps, 8)

    def test_dqn_explanation(self):
        check_explanation(DQN)

    def test_ppo_explanation(self):
        check_explanation(PPO)

    def test_generic_explanation(self):
        test_generic_explanation_does_not_invent_confidence()

    def test_explanation_accepts_native_sb3_action(self):
        env = gym.make('CartPole-v1')
        try:
            for algorithm in [DQN, PPO]:
                model = algorithm('MlpPolicy', env, seed=7)
                action, _ = model.predict(np.zeros(4, np.float32))
                handler = ExplainableAIHandler(SimpleNamespace(active_sessions={}))
                explain = handler._explain_dqn_action if algorithm is DQN else handler._explain_policy_gradient_action
                result = explain(model, np.zeros(4, np.float32), action, 'test')
                self.assertIsNotNone(result.get('confidence_score'))
                self.assertIsInstance(result['chosen_action'], int)
        finally:
            env.close()

    def test_attribution_failure_does_not_invent_importance(self):
        handler = ExplainableAIHandler(SimpleNamespace(active_sessions={}))
        self.assertEqual(handler._compute_feature_attributions(None, np.ones(4), 0, 'Generic', 'test'), [])

    def test_counterfactual_without_model_rejects_synthetic_fallback(self):
        handler = ExplainableAIHandler(SimpleNamespace(active_sessions={}))
        with self.assertRaisesRegex(ValueError, 'model'):
            handler.evaluate_counterfactual('missing', [0., 0., 0., 0.])

    def test_zero_sensitivity_does_not_invent_importance(self):
        env = gym.make('CartPole-v1')
        try:
            model = DQN('MlpPolicy', env, seed=3)
            with torch.no_grad():
                model.q_net.q_net[-1].weight.zero_()
            handler = ExplainableAIHandler(SimpleNamespace(active_sessions={}))
            attributions = handler._compute_feature_attributions(model, np.ones(4), 0, 'DQN', 'test')
            self.assertEqual(sum(item['importance_pct'] for item in attributions), 0)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()

class MonitoringIntegrityTests(unittest.TestCase):
    def test_unobserved_exploration_is_not_randomly_invented(self):
        import random
        from training.algorithm_manager import WebSocketCallback
        callback = WebSocketCallback(lambda message: None, 's', 100)
        callback.model = SimpleNamespace(exploration_rate=.5)
        state = random.getstate()
        self.assertIsNone(callback._is_exploration_step())
        self.assertEqual(random.getstate(), state)
