import json
import subprocess
import tempfile
import unittest
from pathlib import Path


class ExecutionProvenanceTests(unittest.TestCase):
    def test_source_identity_retains_dirty_patch_and_untracked_code(self):
        from training.provenance import capture_source
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(['git', 'init', '-q', directory], check=True)
            subprocess.run(['git', '-C', directory, 'config', 'user.email', 'test@example.com'], check=True)
            subprocess.run(['git', '-C', directory, 'config', 'user.name', 'test'], check=True)
            (root / 'train.py').write_text('seed = 1\n')
            subprocess.run(['git', '-C', directory, 'add', 'train.py'], check=True)
            subprocess.run(['git', '-C', directory, 'commit', '-qm', 'initial'], check=True)
            (root / 'train.py').write_text('seed = 7\n')
            (root / 'wrapper.py').write_text('noise = 0.1\n')
            source = capture_source(root)
            self.assertTrue(source['dirty'])
            self.assertIn('+seed = 7', source['patch'])
            self.assertEqual(source['untracked_source']['wrapper.py'], 'noise = 0.1\n')
            first = source['identity_sha256']
            (root / 'wrapper.py').write_text('noise = 0.2\n')
            self.assertNotEqual(first, capture_source(root)['identity_sha256'])

    def test_effective_parameters_are_learner_defaults_and_actual_steps(self):
        import gymnasium as gym
        from stable_baselines3 import PPO
        from training.provenance import learner_identity
        env = gym.make('CartPole-v1')
        try:
            model = PPO('MlpPolicy', env, seed=17, n_steps=16, batch_size=16, n_epochs=1, device='cpu')
            model.learn(17)
            identity = learner_identity(model)
            self.assertEqual(identity['effective_parameters']['seed'], 17)
            self.assertEqual(identity['effective_parameters']['gamma'], .99)
            self.assertEqual(identity['actual_timesteps'], 32)
            self.assertEqual(identity['normalization']['observations'], 'none')
        finally:
            env.close()

    def test_artifacts_export_provenance_and_detect_tampering(self):
        from training.run_artifacts import RunArtifacts
        with tempfile.TemporaryDirectory() as directory:
            store = RunArtifacts(directory)
            result = store.save('s', 'r', lambda p: Path(p + '.zip').write_bytes(b'weights'), {'execution_identity': {'actual_timesteps': 32}}, {})
            self.assertTrue(result['provenance_url'])
            identity = json.loads(store.file('s', 'r', 'provenance.json').read_text())
            self.assertEqual(identity['execution']['actual_timesteps'], 32)
            self.assertEqual(identity['training_reproduction'], 'not_verified')
            store.file('s', 'r', 'model.zip').write_bytes(b'changed')
            self.assertFalse(store.get('s', 'r')['model_available'])

    def test_restored_session_retains_original_execution_source(self):
        from training.run_artifacts import RunArtifacts
        from training import rl_manager as module
        from unittest.mock import Mock, patch
        with tempfile.TemporaryDirectory() as directory:
            store = RunArtifacts(directory)
            start = {'source': {'git_revision': 'revision', 'dirty': True, 'identity_sha256': 'sourcehash'}}
            store.save('s', 'r', lambda p: Path(p + '.zip').write_bytes(b'weights'),
                       {'environment_id': 'CartPole-v1', 'algorithm_name': 'PPO', 'execution_start': start}, {})
            manager = object.__new__(module.RLManager)
            manager.active_sessions = {}
            manager.algorithm_manager = Mock()
            manager.algorithm_manager.active_models = {}
            manager.algorithm_manager.model_configs = {}
            manager.algorithm_manager.algorithm_classes = {'PPO': Mock(load=Mock(return_value=Mock()))}
            with patch.object(module, 'RunArtifacts', return_value=store):
                manager.restore_run('s')
            self.assertEqual(manager.active_sessions['s'].execution_start, start)

    def test_constant_schedule_default_and_reward_definition_are_recorded(self):
        import gymnasium as gym
        from stable_baselines3 import PPO
        from training.provenance import learner_identity
        from rewards.policy_manager import RewardPolicy
        from rewards.env_wrapper import CustomRewardWrapper
        policy = RewardPolicy.from_dict({'id': 'test', 'name': 'Declared reward', 'environment_id': 'CartPole-v1',
            'description': 'Test reward', 'rules': [], 'base_reward_weight': .5})
        env = CustomRewardWrapper(gym.make('CartPole-v1'), policy, ['cart_position', 'cart_velocity', 'pole_angle', 'pole_velocity'])
        try:
            model = PPO('MlpPolicy', env, seed=7, n_steps=16, batch_size=16)
            identity = learner_identity(model)
            self.assertEqual(identity['effective_parameters']['clip_range'], .2)
            self.assertEqual(identity['environment']['reward_definition']['id'], 'test')
        finally:
            env.close()

    def test_missing_declared_reward_cannot_silently_train_with_native_reward(self):
        from training import rl_manager as module
        from unittest.mock import Mock, patch
        manager = object.__new__(module.RLManager)
        session = module.TrainingSession('s', 'CartPole-v1', 'DQN', {'seed': 7}, 100,
                                        module.TrainingState.INITIALIZING, module.datetime.utcnow(), reward_policy_id='missing')
        manager.active_sessions = {'s': session}
        manager.environment_manager = Mock()
        manager.algorithm_manager = Mock()
        manager.algorithm_manager.get_model.return_value = None
        manager.multi_agent_algorithm_manager = Mock()
        manager.multi_agent_algorithm_manager.get_supported_algorithms.return_value = []
        manager.training_pause_events = {}
        manager.training_stop_events = {}
        manager._persist_terminal = Mock()
        manager._send_websocket_message = Mock()
        manager._get_websocket_handler = Mock()
        with patch.object(module, 'get_reward_policy_manager') as factory:
            factory.return_value.load_policy.return_value = None
            manager._run_training('s')
        manager.algorithm_manager.create_algorithm.assert_not_called()
        self.assertEqual(session.state, module.TrainingState.FAILED)
        self.assertIn('reward', session.error_message.lower())
