import tempfile
import unittest
from pathlib import Path


class StudyReproductionTests(unittest.TestCase):
    def test_captured_dirty_source_can_be_restored_without_current_checkout_changes(self):
        import subprocess
        from training.provenance import capture_source
        from scripts.reproduce_study import restore_source
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'repo'
            root.mkdir()
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            subprocess.run(['git', '-C', str(root), 'config', 'user.email', 'test@example.com'], check=True)
            subprocess.run(['git', '-C', str(root), 'config', 'user.name', 'test'], check=True)
            (root / 'train.py').write_text('seed = 1\n')
            subprocess.run(['git', '-C', str(root), 'add', 'train.py'], check=True)
            subprocess.run(['git', '-C', str(root), 'commit', '-qm', 'initial'], check=True)
            (root / 'train.py').write_text('seed = 7\n')
            (root / 'wrapper.py').write_text('scale = 1.1\n')
            source = capture_source(root)
            (root / 'train.py').write_text('seed = 99\n')
            target = Path(directory) / 'snapshot'
            restore_source(root, source, target)
            self.assertEqual((target / 'train.py').read_text(), 'seed = 7\n')
            self.assertEqual((target / 'wrapper.py').read_text(), 'scale = 1.1\n')
            self.assertEqual((root / 'train.py').read_text(), 'seed = 99\n')
