import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path


class BundleIdentityTests(unittest.TestCase):
    def test_cli_checks_checkpoint_digest_before_replay(self):
        from scripts.rl_studio import inspect_bundle
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bundle.zip'
            manifest = {'schema': 'rl-studio-policy-bundle/v1', 'environment': {'id': 'CartPole-v1'},
                        'algorithm': {'id': 'DQN'}, 'model_included': True, 'model_path': 'model.zip',
                        'source': {'checkpoint_digest': hashlib.sha256(b'original').hexdigest()}}
            suite = {'seeds': [101], 'threshold': 195, 'max_steps': 500, 'protocol_revision': 'cartpole-deterministic-v1'}
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('manifest.json', json.dumps(manifest))
                archive.writestr('evaluation-suite.json', json.dumps(suite))
                archive.writestr('model.zip', b'changed')
            with self.assertRaisesRegex(ValueError, 'digest'):
                inspect_bundle(path)
