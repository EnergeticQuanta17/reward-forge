import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient


class StudyAPITests(unittest.TestCase):
    def test_report_and_bundle_keep_identity_and_reject_changed_checkpoint(self):
        from app.api import studies
        from scripts.humanoid_study import create_plan, write_report
        from training.provenance import canonical_hash
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / 'study'
            run_dir = root / 'baseline' / 'seed-7'
            run_dir.mkdir(parents=True)
            plan = create_plan(4096, smoke=True)
            (root / 'plan.json').write_text(json.dumps(plan))
            (run_dir / 'checkpoint.zip').write_bytes(b'weights')
            (run_dir / 'result.json').write_text(json.dumps({'condition': 'baseline', 'training_seed': 7,
                'status': 'completed', 'run_key': 'baseline/seed-7', 'plan_hash': canonical_hash(plan),
                'checkpoint_sha256': hashlib.sha256(b'weights').hexdigest(), 'actual_timesteps': 4096,
                'contract_hash': 'contract', 'evaluation_protocol_hash': 'protocol', 'episodes': [],
                'execution_start': {'source': {'patch': 'private patch', 'untracked_source': {'train.py': 'source'}, 'identity_sha256': 'sourcehash'}}}))
            write_report(root, plan)
            (root / 'README.md').write_text('Measured case study')
            (root / 'figure.svg').write_text('<svg/>')
            app = FastAPI()
            app.include_router(studies.router)
            with patch.object(studies, 'STUDIES_ROOT', parent), TestClient(app) as client:
                self.assertEqual(client.get('/api/studies').json()['studies'][0]['study_id'], 'study')
                report = client.get('/api/studies/study').json()
                self.assertNotIn('patch', report['runs'][0]['execution_start']['source'])
                bundle = client.get('/api/studies/study/bundle')
                self.assertEqual(bundle.status_code, 200)
                with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
                    self.assertEqual(archive.read('baseline/seed-7/checkpoint.zip'), b'weights')
                    self.assertIn('private patch', archive.read('baseline/seed-7/result.json').decode())
                    self.assertEqual(archive.read('README.md'), b'Measured case study')
                    self.assertEqual(archive.read('figure.svg'), b'<svg/>')
                (run_dir / 'checkpoint.zip').write_bytes(b'changed')
                self.assertEqual(client.get('/api/studies/study/bundle').status_code, 409)
                self.assertEqual(client.get('/api/studies/unknown').status_code, 404)
