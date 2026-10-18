import tempfile
import unittest
from pathlib import Path


class OperationalEvidenceTests(unittest.TestCase):
    def test_separate_process_retraining_reload_and_monitoring_are_measured(self):
        from scripts.verify_operations import run_checks
        with tempfile.TemporaryDirectory() as directory:
            report = run_checks(Path(directory), steps=256, repetitions=2)
            self.assertTrue(report['fresh_training_reproduction']['matched_policy_parameters'])
            self.assertTrue(report['restart_recovery']['matched_trajectory'])
            self.assertTrue(report['clean_shutdown']['all_processes_exited_zero'])
            self.assertEqual(len(report['monitoring']['paired_measurements']), 2)
            self.assertIn('elapsed_seconds', report['monitoring']['paired_measurements'][0]['enabled'])
            self.assertEqual(report['fresh_training_reproduction']['scope'], 'CartPole-v1 PPO CPU on this runtime only')
