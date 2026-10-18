import json
import tempfile
import unittest
from pathlib import Path
from database.lineage_store import LineageStore


class StudyLineageTests(unittest.TestCase):
    def test_executed_conditions_have_real_one_factor_ancestry_and_failed_runs(self):
        from scripts.study_lineage import synchronize_study
        from scripts.humanoid_study import create_plan
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'standing'
            root.mkdir()
            plan = create_plan(4096, smoke=True)
            (root / 'plan.json').write_text(json.dumps(plan))
            runs = []
            for name in plan['conditions']:
                runs.append({'condition': name, 'training_seed': 7, 'status': 'completed',
                             'episodes': [{'scenario_id': 'nominal', 'return': 12, 'seed': 101}], 'checkpoint_sha256': name,
                             'actual_timesteps': 4096})
            runs.append({'condition': 'baseline', 'training_seed': 17, 'status': 'failed', 'error': 'training incident'})
            (root / 'report.json').write_text(json.dumps({'runs': runs}))
            store = LineageStore(str(Path(directory) / 'lineage.db'))
            synchronize_study(root, store)
            synchronize_study(root, store)
            nodes = store.list_nodes()
            self.assertEqual(len(nodes), 5)
            branches = [node for node in nodes if node['parent_id']]
            self.assertEqual(len(branches), 3)
            self.assertTrue(all(len(node['change_set']) == 1 for node in branches))
            self.assertTrue(all(node['status'] == 'completed' for node in branches))
            failed = next(node for node in nodes if node['status'] == 'failed')
            self.assertEqual(failed['incident'], 'training incident')
            self.assertTrue(all(node.get('initialization') == 'fresh_training' for node in nodes))
