"""Atomic, execution-scoped artifacts, independent of live sessions and Redis."""
import hashlib
import json
import os
import shutil
import threading
import uuid
from pathlib import Path
from urllib.parse import quote
from core.config import RUN_SAVE_PATH

_LOCK = threading.RLock()


class RunArtifacts:
    def __init__(self, root=None):
        self.root = Path(root or RUN_SAVE_PATH).resolve()

    def _session(self, session_id):
        return self.root / hashlib.sha256(session_id.encode()).hexdigest()

    def _directory(self, session_id, run_id):
        return self._session(session_id) / hashlib.sha256(run_id.encode()).hexdigest()

    @staticmethod
    def _json(path, value):
        temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            temp.write_text(json.dumps(value, default=str, allow_nan=False, indent=2), encoding='utf-8')
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def save(self, session_id, run_id, save_model, config, metrics, trace=None):
        with _LOCK:
            directory = self._directory(session_id, run_id)
            directory.mkdir(parents=True, exist_ok=True)
            manifest = dict(config, session_id=session_id, run_id=run_id, model_available=False, video_status='pending')
            provenance = {
                'schema': 'rl-studio-execution-identity/v1',
                'execution': config.get('execution_identity', {}),
                'start': config.get('execution_start'),
                'training_reproduction': 'not_verified',
                'checkpoint_replay': 'checkpoint reload only; does not retrain the learner',
            }
            self._json(directory / 'provenance.json', provenance)
            self._json(directory / 'config.json', config)
            self._json(directory / 'metrics.json', metrics)
            if trace is not None:
                self._json(directory / 'trace.json', trace)
            try:
                save_model(str(directory / 'model.tmp'))
                source = directory / 'model.tmp.zip'
                if not source.is_file():
                    source = directory / 'model.tmp'
                if not source.is_file():
                    raise OSError('Trainer did not produce a model file')
                os.replace(source, directory / 'model.zip')
                manifest.update(model_available=True, model_sha256=hashlib.sha256((directory / 'model.zip').read_bytes()).hexdigest())
            except Exception as error:
                manifest['model_error'] = str(error)
            manifest['provenance_sha256'] = hashlib.sha256((directory / 'provenance.json').read_bytes()).hexdigest()
            self._json(directory / 'manifest.json', manifest)
            self._json(self._session(session_id) / 'latest.json', {'run_id': run_id})
            return self.get(session_id, run_id)

    def record_video(self, session_id, run_id, source, error=None):
        with _LOCK:
            directory = self._directory(session_id, run_id)
            manifest = json.loads((directory / 'manifest.json').read_text())
            if source and Path(source).is_file():
                temporary = directory / ('demo.' + uuid.uuid4().hex + '.tmp')
                shutil.copyfile(source, temporary)
                os.replace(temporary, directory / 'demo.mp4')
                manifest['video_status'] = 'saved'
                manifest.pop('video_error', None)
            else:
                manifest.update(video_status='failed', video_error=error or 'No recording was produced')
            self._json(directory / 'manifest.json', manifest)
            return self.get(session_id, run_id)

    def latest(self, session_id):
        try:
            latest = json.loads((self._session(session_id) / 'latest.json').read_text())
            return self.get(session_id, latest['run_id'])
        except (OSError, ValueError, KeyError):
            return None

    def get(self, session_id, run_id):
        directory = self._directory(session_id, run_id)
        try:
            result = json.loads((directory / 'manifest.json').read_text())
        except (OSError, ValueError):
            return None
        if result.get('session_id') != session_id or result.get('run_id') != run_id:
            return None
        base = f'/sessions/{quote(session_id, safe="")}/runs/{quote(run_id, safe="")}/artifacts'
        model = directory / 'model.zip'
        result['model_available'] = bool(result.get('model_available') and model.is_file() and
                                         hashlib.sha256(model.read_bytes()).hexdigest() == result.get('model_sha256'))
        if model.is_file() and not result['model_available']:
            result['model_error'] = 'Saved model checksum does not match its execution manifest'
        result['model_url'] = base + '/model.zip' if result['model_available'] else None
        result['video_url'] = base + '/demo.mp4' if (directory / 'demo.mp4').is_file() else None
        result['provenance_url'] = base + '/provenance.json' if (directory / 'provenance.json').is_file() else None
        result['metrics_url'] = base + '/metrics.json'
        result['config_url'] = base + '/config.json'
        result['trace_url'] = base + '/trace.json' if (directory / 'trace.json').is_file() else None
        return result

    def list_runs(self):
        results = []
        for path in self.root.glob('*/*/manifest.json'):
            try:
                manifest = json.loads(path.read_text())
                result = self.get(manifest['session_id'], manifest['run_id'])
                if result:
                    results.append(result)
            except (OSError, ValueError, KeyError):
                continue
        return sorted(results, key=lambda run: run.get('created_at', ''), reverse=True)

    ALLOWED_ARTIFACTS = {
        'model.zip', 'demo.mp4', 'config.json', 'metrics.json',
        'manifest.json', 'trace.json', 'provenance.json',
        'episode_terms.jsonl', 'forge_evaluation.json', 'evaluation.json',
        # GPU (mjx) backend: worker result + numpy policy export
        'mjx_result.json', 'policy_numpy.npz'
    }

    def save_json(self, session_id, run_id, name, data):
        if name not in self.ALLOWED_ARTIFACTS:
            raise ValueError(f'Unknown run artifact name: {name}')
        with _LOCK:
            directory = self._directory(session_id, run_id)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / name
            self._json(path, data)
            return path

    def save_text(self, session_id, run_id, name, text):
        if name not in self.ALLOWED_ARTIFACTS:
            raise ValueError(f'Unknown run artifact name: {name}')
        with _LOCK:
            directory = self._directory(session_id, run_id)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / name
            temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
            try:
                temp.write_text(text, encoding='utf-8')
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
            return path

    def file(self, session_id, run_id, name):
        if name not in self.ALLOWED_ARTIFACTS:
            raise ValueError('Unknown run artifact')
        path = self._directory(session_id, run_id) / name
        if not path.is_file() or not path.resolve().is_relative_to(self.root):
            raise FileNotFoundError('Run artifact is unavailable')
        return path
