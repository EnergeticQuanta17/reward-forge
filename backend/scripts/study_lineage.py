"""Link executed standing conditions to true, fresh-training configuration ancestry."""
import argparse
import hashlib
import json
import statistics
from copy import deepcopy
from pathlib import Path

from database.lineage_store import LineageStore, canonical_hash, config_diff, utc_now


def run_configuration(plan, condition, seed):
    return {'environment': {'id': 'Humanoid-v5', 'kwargs': plan['environment_kwargs']},
            'algorithm': {'id': 'PPO', 'hyperparameters': plan['ppo']},
            'training': {'total_timesteps': plan['steps'], 'seed': seed, 'n_envs': plan['n_envs']},
            'treatment': deepcopy(plan['conditions'][condition]), 'evaluation': plan['validation']}


def synchronize_study(root, store=None):
    root = Path(root)
    store = store or LineageStore()
    plan = json.loads((root / 'plan.json').read_text())
    report = json.loads((root / 'report.json').read_text())
    conditions = list(plan['conditions'])
    terminal = {(run['condition'], run['training_seed']): run for run in report['runs'] if run['status'] in {'completed', 'failed'}}
    created = []
    for condition in conditions:
        for seed in plan['training_seeds']:
            run = terminal.get((condition, seed))
            if not run:
                continue
            key = f'{root.name}-{condition}-{seed}'
            if store.get(key):
                continue
            index = conditions.index(condition)
            parent_key = f'{root.name}-{conditions[index - 1]}-{seed}' if index else None
            parent = store.get(parent_key) if parent_key else None
            snapshot = run_configuration(plan, condition, seed)
            nominal = [episode for episode in run.get('episodes', []) if episode['scenario_id'] == 'nominal']
            estimate = statistics.mean(episode['return'] for episode in nominal) if nominal else None
            changes = config_diff(parent['config_snapshot'], snapshot) if parent else []
            now = utc_now()
            node = {'id': key, 'name': f'Standing · {condition.replace("_", " ")} · seed {seed}',
                    'hypothesis': 'Controlled fresh training: change one treatment factor while keeping PPO, environment, budget and evaluation protocol fixed.',
                    'parent_id': parent['id'] if parent else None, 'root_id': parent['root_id'] if parent else key,
                    'relation': 'fork' if parent else 'root', 'legacy': False, 'initialization': 'fresh_training',
                    'session_id': None, 'source_policy_id': 'pol_' + hashlib.sha256(key.encode()).hexdigest()[:12] if run['status'] == 'completed' else None,
                    'environment_id': 'Humanoid-v5', 'algorithm_id': 'PPO', 'status': run['status'],
                    'incident': run.get('error'), 'config_snapshot': snapshot, 'config_hash': canonical_hash(snapshot),
                    'change_set': changes, 'created_at': now, 'updated_at': now,
                    'actual_timesteps': run.get('actual_timesteps'), 'checkpoint_sha256': run.get('checkpoint_sha256'),
                    'study_id': root.name, 'evaluation': {'primary_metric': 'mean_episode_return',
                    'estimate': estimate, 'seed_count': len(nominal), 'gate_decision': 'passed' if estimate is not None and estimate >= 1000 else 'failed'} if nominal else None}
            store.materialize_legacy(node)
            created.append(key)
    return created


def bind_policy_configurations(root, policy_store=None):
    """Amend only local study provenance, retaining the original protocol hash."""
    from database.policy_store import PolicyStore
    from core.config import MODEL_SAVE_PATH
    policy_store = policy_store or PolicyStore()
    root = Path(root)
    plan = json.loads((root / 'plan.json').read_text())
    for path in root.glob('*/seed-*/result.json'):
        run = json.loads(path.read_text())
        if run['status'] != 'completed':
            continue
        key = f'{root.name}-{run["condition"]}-{run["training_seed"]}'
        identifier = 'pol_' + hashlib.sha256(key.encode()).hexdigest()[:12]
        policy = policy_store.get(identifier)
        if not policy:
            continue
        revision = policy['latest_revision']
        source = revision['source']
        checkpoint = Path(MODEL_SAVE_PATH).resolve() / Path(source['checkpoint_path']).name
        if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != run['checkpoint_sha256'] or source.get('checkpoint_digest') != run['checkpoint_sha256']:
            raise ValueError('Policy and study checkpoint identities differ')
        snapshot = run_configuration(plan, run['condition'], run['training_seed'])
        source['study_plan_hash'] = run['plan_hash']
        source['config_hash'] = canonical_hash(snapshot)
        revision['run_configuration'] = snapshot
        # This repairs the scope of config identity without changing the checkpoint or gate.
        with policy_store._lock:
            connection = policy_store._connect()
            try:
                connection.execute('UPDATE policy_artifacts SET payload=? WHERE artifact_id=?',
                                   (json.dumps(policy, sort_keys=True), identifier))
                connection.commit()
            finally:
                connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    created = synchronize_study(args.root)
    bind_policy_configurations(args.root)
    print(json.dumps({'recorded_nodes': created}))


if __name__ == '__main__':
    main()
