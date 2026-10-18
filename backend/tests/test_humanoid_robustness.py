import tempfile
import unittest
from pathlib import Path


class HumanoidRobustnessTests(unittest.TestCase):
    def test_reset_is_seeded_and_parameters_do_not_compound(self):
        import gymnasium as gym
        import numpy as np
        from policy_loop.humanoid_robustness import ControlledHumanoid
        env = ControlledHumanoid(gym.make('Humanoid-v5'), {'mass_scale': 1.2, 'friction_scale': .8, 'observation_noise_std': .01})
        try:
            first, _ = env.reset(seed=11)
            masses = env.unwrapped.model.body_mass.copy()
            second, _ = env.reset(seed=11)
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(masses, env.unwrapped.model.body_mass)
            self.assertFalse(np.array_equal(first, env.reset(seed=12)[0]))
        finally:
            env.close()

    def test_robustness_report_has_trajectory_and_digest(self):
        import gymnasium as gym
        from stable_baselines3 import PPO
        from policy_loop.humanoid_robustness import evaluate_robustness
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = gym.make('Humanoid-v5', forward_reward_weight=0)
            try:
                model = PPO('MlpPolicy', env, seed=7, n_steps=16, batch_size=16, n_epochs=1, device='cpu')
                model.save(root / 'checkpoint.zip')
            finally:
                env.close()
            protocol = {'revision': 'test-v1', 'split': 'validation', 'seeds': [101], 'max_steps': 8,
                        'scenarios': [{'id': 'push', 'force_newtons': 30, 'force_step': 2, 'force_duration_steps': 1}],
                        'environment_kwargs': {'forward_reward_weight': 0}}
            result = evaluate_robustness(root / 'checkpoint.zip', protocol, root / 'trajectories')
            episode = result['episodes'][0]
            self.assertIn('checkpoint_sha256', result)
            self.assertEqual(episode['length'], 8)
            self.assertIn('control_effort_integral', episode)
            self.assertIn('standing_duration_seconds', episode)
            self.assertTrue((root / 'trajectories' / episode['trajectory_file']).is_file())
            self.assertTrue(episode['trajectory_sha256'])
            self.assertEqual(episode['scenario_id'], 'push')

    def test_recovery_requires_steady_health_and_never_counts_predisturbance_time(self):
        from policy_loop.humanoid_robustness import recovery_time
        self.assertIsNone(recovery_time([True] * 10, force_step=20, force_duration=2, dt=.015, stable_steps=3))
        self.assertIsNone(recovery_time([True] * 3 + [False] * 5, force_step=2, force_duration=1, dt=.015, stable_steps=3))
        self.assertAlmostEqual(recovery_time([True] * 3 + [False] * 2 + [True] * 3, force_step=2, force_duration=1, dt=.015, stable_steps=3), .03)

    def test_nominal_wrapper_preserves_native_environment_transitions(self):
        import gymnasium as gym
        import numpy as np
        from policy_loop.humanoid_robustness import ControlledHumanoid
        native = gym.make('Humanoid-v5')
        wrapped = ControlledHumanoid(gym.make('Humanoid-v5'))
        try:
            first, _ = native.reset(seed=11)
            second, _ = wrapped.reset(seed=11)
            np.testing.assert_allclose(first, second, atol=1e-12)
            action = np.zeros(native.action_space.shape, dtype=np.float32)
            for _ in range(4):
                one, two = native.step(action), wrapped.step(action)
                np.testing.assert_allclose(one[0], two[0], atol=1e-12)
                self.assertAlmostEqual(one[1], two[1], places=10)
        finally:
            native.close()
            wrapped.close()
