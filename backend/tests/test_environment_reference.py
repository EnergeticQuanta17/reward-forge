"""Prevent silent missing environments, shifted indices and mutable shared metadata."""
import json
import unittest
from pathlib import Path
import gymnasium as gym
from training.environment_reference import get_environment_reference, CATALOG_PATH

class EnvironmentReferenceTests(unittest.TestCase):
    def test_catalog_covers_every_supported_environment_and_document(self):
        root = CATALOG_PATH.parents[3]
        supported = json.loads((root / 'frontend/src/config/environment-algorithm-compatibility.json').read_text())['environments']
        records = json.loads(CATALOG_PATH.read_text())['environments']
        self.assertEqual(set(records), set(supported))
        for id, record in records.items():
            with self.subTest(environment=id):
                self.assertTrue((root / 'frontend/public' / record['documentationPath'].lstrip('/')).is_file())
                for kind in ['observation', 'action']:
                    group = record[kind]
                    indices = [i for v in group['variables'] for i in range(v['index'], v.get('end',v['index'])+1)]
                    self.assertEqual(sorted(indices), list(range(group['space']['size'])))
                    self.assertTrue(all(v['description'] and v['unit'] and v['range'] for v in group['variables']))

    def test_recorded_default_spaces_match_installed_environments(self):
        records = json.loads(CATALOG_PATH.read_text())['environments']
        for id, record in records.items():
            if id == 'simple_spread_v3':
                self.assertIn('unavailable', record['source']['status'])
                continue
            with self.subTest(environment=id):
                self.assertEqual(record['source']['version'], gym.__version__)
                env = gym.make(id)
                try:
                    observation, _ = env.reset(seed=42)
                    self.assertTrue(env.observation_space.contains(observation))
                    for kind, actual in [('observation',env.observation_space),('action',env.action_space)]:
                        expected=record[kind]['space']
                        self.assertEqual(type(actual).__name__,expected['type'])
                        self.assertEqual(list(actual.shape or ()), expected['shape'])
                        if isinstance(actual,gym.spaces.Discrete):self.assertEqual(actual.n,expected['n'])
                    self.assertEqual(gym.spec(id).max_episode_steps, record['episode']['maxSteps'])
                finally:env.close()

    def test_reference_is_isolated_and_unknown_environment_has_no_guessed_layout(self):
        ref=get_environment_reference('Pendulum-v1')
        ref['observation']['variables'][0]['name']='changed'
        self.assertEqual(get_environment_reference('Pendulum-v1')['observation']['variables'][0]['name'],'Upright alignment')
        self.assertIsNone(get_environment_reference('custom-unknown'))
        self.assertEqual(get_environment_reference('Taxi-v3')['action']['space']['size'],1)
        self.assertEqual(get_environment_reference('Pendulum-v1')['episode']['maxSteps'],200)

class EnvironmentReferenceHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_details_exposes_reference_without_mutating_legacy_config(self):
        from app.websocket.handlers import config_queries
        from unittest.mock import AsyncMock, MagicMock, patch
        config=MagicMock()
        config.get_environment.return_value={'id':'Pendulum-v1'}
        config.get_compatible_algorithms.return_value=['PPO']
        connection=MagicMock()
        connection.send_message=AsyncMock()
        with patch.object(config_queries,'get_config_manager',return_value=config), patch.object(config_queries.state,'manager',connection):
            await config_queries.handle_get_environment_details('test',{'environment_id':'Pendulum-v1'})
        message=json.loads(connection.send_message.call_args.args[1])
        self.assertEqual(message['type'],'environment_details')
        self.assertEqual(message['data']['reference']['observation']['variables'][0]['name'],'Upright alignment')
        self.assertEqual(config.get_environment.return_value, {'id':'Pendulum-v1'})

if __name__ == '__main__':unittest.main()
