import json
import tempfile
import unittest
from pathlib import Path


class HumanoidStudyTests(unittest.TestCase):
    def test_protocol_disjoint_seeds_and_equal_budgets(self):
        from scripts.humanoid_study import create_plan
        plan = create_plan(4096)
        self.assertEqual(len(plan['training_seeds']), 5)
        self.assertEqual(len(plan['conditions']), 4)
        train, validation, test = map(set, [plan['training_seeds'], plan['validation']['seeds'], plan['test']['seeds']])
        self.assertFalse(train & validation or train & test or validation & test)
        self.assertNotEqual(plan['validation']['scenarios'], plan['test']['scenarios'])
        with self.assertRaises(ValueError):
            create_plan(4097)

    def test_completed_run_resume_rejects_changed_identity(self):
        from scripts.humanoid_study import verify_completed_run
        from training.provenance import canonical_hash
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint.zip'
            checkpoint.write_bytes(b'weights')
            plan = {'steps': 4096}
            result = {'status': 'completed', 'plan_hash': canonical_hash(plan), 'checkpoint_sha256': hashlib.sha256(b'weights').hexdigest()}
            self.assertTrue(verify_completed_run(root, result, plan))
            checkpoint.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify_completed_run(root, result, plan)

    def test_smoke_study_is_never_claim_ready(self):
        from scripts.humanoid_study import write_report, create_plan
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = create_plan(4096, smoke=True)
            (root / 'plan.json').write_text(json.dumps(plan))
            report = write_report(root, plan)
            self.assertEqual(report['status'], 'incomplete')
            self.assertFalse(report['claim_ready'])
            self.assertTrue((root / 'report.json').is_file())
