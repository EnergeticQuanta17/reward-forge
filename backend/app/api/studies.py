"""Read-only study evidence, preserving incomplete and failed training runs."""
import copy
import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from scripts.humanoid_study import DEFAULT_ROOT, verify_completed_run

router = APIRouter()
STUDIES_ROOT = DEFAULT_ROOT.parent


def _study(study_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', study_id):
        raise HTTPException(404, 'Study not found')
    root = (STUDIES_ROOT / study_id).resolve()
    if not root.is_relative_to(STUDIES_ROOT.resolve()) or not (root / 'report.json').is_file():
        raise HTTPException(404, 'Study not found')
    return root


def _public_report(report):
    report = copy.deepcopy(report)
    for run in report['runs']:
        source = run.get('execution_start', {}).get('source', {})
        source.pop('patch', None)
        source.pop('untracked_source', None)
        # Aggregate report remains lightweight; trajectory and full provenance are exported.
        run.pop('robustness', None)
    return report


@router.get('/api/studies')
def list_studies():
    summaries = []
    for path in sorted(STUDIES_ROOT.glob('*/report.json')):
        try:
            report = json.loads(path.read_text())
            summaries.append({key: report[key] for key in ('study_id', 'purpose', 'status', 'updated_at', 'claim_ready')})
        except (OSError, ValueError, KeyError):
            continue
    return {'studies': summaries}


@router.get('/api/studies/{study_id}')
def get_study(study_id: str):
    return _public_report(json.loads((_study(study_id) / 'report.json').read_text()))


@router.get('/api/studies/{study_id}/bundle')
def download_study(study_id: str):
    root = _study(study_id)
    plan = json.loads((root / 'plan.json').read_text())
    report = json.loads((root / 'report.json').read_text())
    try:
        for run in report['runs']:
            directory = root / run['condition'] / f'seed-{run["training_seed"]}'
            if not directory.resolve().is_relative_to(root):
                raise ValueError('Invalid run path')
            if run.get('status') == 'completed':
                verify_completed_run(directory, run, plan)
            test_path = directory / 'test.json'
            if test_path.exists():
                result = json.loads(test_path.read_text())
                if result['checkpoint_sha256'] != run.get('checkpoint_sha256'):
                    raise ValueError('Test checkpoint identity changed')
                for episode in result['episodes']:
                    path = directory / 'test-trajectories' / episode['trajectory_file']
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != episode['trajectory_sha256']:
                        raise ValueError('Test trajectory changed')
    except (ValueError, KeyError) as error:
        raise HTTPException(409, str(error)) from error
    with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as temporary:
        archive_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob('*')):
                if path.is_file() and not path.is_symlink() and path.name not in {'weights.zip', 'evidence.zip', 'README.md'} and path.suffix in {'.json', '.zip', '.pkl', '.md', '.png', '.svg'}:
                    archive.write(path, str(path.relative_to(root)))
            archive.writestr('README.md', (root / 'README.md').read_text() if (root / 'README.md').is_file() else 'This study bundle retains failed and incomplete runs. result.json records checkpoint/source hashes, effective parameters, runtime and dirty source patch/untracked code. Normalization is packaged with each normalized checkpoint. Trajectories identify the policy and protocol. Checkpoint re-evaluation is replay; training reproduction is a separate verified experiment.\n')
    except BaseException:
        archive_path.unlink(missing_ok=True)
        raise
    return FileResponse(archive_path, media_type='application/zip', filename=study_id + '-evidence.zip',
                        background=BackgroundTask(archive_path.unlink, missing_ok=True))
