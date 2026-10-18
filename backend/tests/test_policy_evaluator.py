import unittest

from policy_loop.evaluator import _recording_fps


class PolicyEvaluatorRecordingTests(unittest.TestCase):
    def test_short_rollouts_use_a_slow_frame_rate_for_a_watchable_clip(self):
        self.assertEqual(_recording_fps(9), 4)

    def test_long_rollouts_keep_the_standard_frame_rate(self):
        self.assertEqual(_recording_fps(76), 30)
        self.assertEqual(_recording_fps(501), 30)


if __name__ == "__main__":
    unittest.main()

class EvaluationTraceTests(unittest.TestCase):
    def test_episode_results_identify_checkpoint_protocol_and_real_trajectory(self):
        import hashlib
        import json
        import tempfile
        import gymnasium as gym
        from stable_baselines3 import DQN
        from pathlib import Path
        from policy_loop.evaluator import evaluate_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = gym.make('CartPole-v1')
            try:
                model = DQN('MlpPolicy', env, seed=7, buffer_size=100, device='cpu')
                model.save(root / 'checkpoint.zip')
            finally:
                env.close()
            result = evaluate_checkpoint(root / 'checkpoint.zip', 'CartPole-v1', 'DQN', [101], 195, 20,
                                         trajectory_dir=root / 'trajectories')
            self.assertEqual(result['checkpoint_sha256'], hashlib.sha256((root / 'checkpoint.zip').read_bytes()).hexdigest())
            episode = result['episodes'][0]
            trace = json.loads((root / 'trajectories' / episode['trajectory_file']).read_text())
            self.assertEqual(trace['checkpoint_sha256'], result['checkpoint_sha256'])
            self.assertEqual(trace['protocol_hash'], result['protocol_hash'])
            self.assertEqual(len(trace['samples']), episode['length'])
            self.assertAlmostEqual(sum(sample['reward'] for sample in trace['samples']), episode['return'])
            self.assertEqual(trace['samples'][0]['next_observation'], trace['samples'][1]['observation'])
