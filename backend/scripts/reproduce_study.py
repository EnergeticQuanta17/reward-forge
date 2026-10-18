"""Reconstruct captured source and retrain one standing seed in a fresh process."""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from training.provenance import canonical_hash, runtime_identity


def restore_source(repository, source, target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(['git', '-C', str(repository), 'archive', source['git_revision']],
                             capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        for member in stream.getmembers():
            path = (target / member.name).resolve()
            if not path.is_relative_to(target.resolve()) or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe or unsupported captured source member')
        stream.extractall(target)
    patch = source.get('patch')
    if patch:
        subprocess.run(['git', 'apply', '--binary', '-'], input=patch.encode(), cwd=target,
                       capture_output=True, check=True)
    for name, content in source.get('untracked_source', {}).items():
        path = (target / name).resolve()
        if not path.is_relative_to(target.resolve()):
            raise ValueError('Untracked source path escapes snapshot')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return target


def policy_fingerprint(checkpoint):
    from policy_loop.humanoid_robustness import load_policy
    model, normalization = load_policy(Path(checkpoint))
    signature = hashlib.sha256()
    for name, tensor in sorted(model.policy.state_dict().items()):
        signature.update(name.encode())
        signature.update(tensor.detach().cpu().numpy().tobytes())
    return signature.hexdigest(), normalization


def reproduce_training(study_root, condition, seed, output):
    study_root, output = Path(study_root).resolve(), Path(output).resolve()
    original_dir = study_root / condition / f'seed-{seed}'
    original = json.loads((original_dir / 'result.json').read_text())
    if original['status'] != 'completed':
        raise ValueError('Reproduction requires a completed original seed')
    expected_start = original['execution_start']
    current_runtime = runtime_identity()
    if current_runtime != expected_start['runtime']:
        raise ValueError('Runtime differs from the captured execution; refusing a faithful reproduction claim')
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((study_root / 'plan.json').read_text())
    if canonical_hash(plan) != original['plan_hash']:
        raise ValueError('Original plan changed after execution')
    repository = Path(__file__).resolve().parents[2]
    original_weights, original_normalization = policy_fingerprint(original_dir / 'checkpoint.zip')
    with tempfile.TemporaryDirectory(prefix='rl-studio-captured-source-') as directory:
        snapshot = restore_source(repository, expected_start['source'], Path(directory) / 'source')
        start = {**expected_start, 'captured_at': datetime.now(timezone.utc).isoformat(),
                 'reproduction_of': original['checkpoint_sha256'],
                 'source_restoration': 'git archive of captured revision, binary tracked patch, captured untracked source'}
        (output / 'plan.json').write_text(json.dumps(plan))
        (output / 'execution-start.json').write_text(json.dumps(start))
        bootstrap = """import json, sys
from pathlib import Path
from scripts.humanoid_study import train_run
root = Path(sys.argv[1])
plan = json.loads((root / 'plan.json').read_text())
start = json.loads((root / 'execution-start.json').read_text())
train_run(root, plan, sys.argv[2], int(sys.argv[3]), start)
"""
        with (output / 'retraining-process.log').open('w') as log:
            process = subprocess.run([sys.executable, '-c', bootstrap, str(output), condition, str(seed)],
                                     cwd=snapshot / 'backend', stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, 'MPLCONFIGDIR': str(output / 'matplotlib'),
                                          'PYTHONPATH': str(snapshot / 'backend')})
    reproduced_dir = output / condition / f'seed-{seed}'
    if process.returncode != 0 or not (reproduced_dir / 'result.json').exists():
        raise RuntimeError('Fresh retraining process did not exit cleanly')
    reproduced = json.loads((reproduced_dir / 'result.json').read_text())
    if reproduced['status'] != 'completed':
        raise RuntimeError('Fresh retraining failed; inspect retained incident')
    reproduced_weights, reproduced_normalization = policy_fingerprint(reproduced_dir / 'checkpoint.zip')
    sample_matches = []
    for episode in original['episodes']:
        name = episode['trajectory_file']
        before = json.loads((original_dir / 'validation-trajectories' / name).read_text())
        after = json.loads((reproduced_dir / 'validation-trajectories' / name).read_text())
        # Checkpoint ZIP timestamps may differ; compare the actual policy/state/transition samples.
        sample_matches.append(canonical_hash(before['samples']) == canonical_hash(after['samples']))
    result = {'schema': 'rl-studio-humanoid-training-reproduction/v1', 'condition': condition, 'training_seed': seed,
              'original_checkpoint_sha256': original['checkpoint_sha256'], 'reproduced_checkpoint_sha256': reproduced['checkpoint_sha256'],
              'matched_policy_parameters': original_weights == reproduced_weights,
              'matched_observation_normalization': original_normalization == reproduced_normalization,
              'matched_training_normalization_statistics': original['execution_identity']['normalization'] == reproduced['execution_identity']['normalization'],
              'matched_all_validation_trajectories': all(sample_matches), 'trajectory_count': len(sample_matches),
              'matched_actual_timesteps': original['actual_timesteps'] == reproduced['actual_timesteps'],
              'captured_source_identity': expected_start['source']['identity_sha256'], 'process_exit_code': process.returncode,
              'runtime': current_runtime, 'scope': 'This condition, training seed, CPU runtime and exact captured source only; not all study seeds or other hardware.'}
    (output / 'reproduction.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reproduce_training(args.study_root, args.condition, args.seed, args.output), indent=2))


if __name__ == '__main__':
    main()
