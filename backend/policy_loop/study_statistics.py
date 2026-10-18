"""Uncertainty across independent trained checkpoints, never pooled episodes."""
import math
import statistics
import numpy as np


def summarize_condition(runs, planned_seeds, metric='return'):
    completed = [run for run in runs if run.get('status') == 'completed' and run.get('episodes')]
    issues = []
    for key in ('training_seed', 'checkpoint_sha256'):
        values = [run.get(key) for run in completed]
        if None in values or len(values) != len(set(values)):
            issues.append(f'Missing or duplicate {key}')
    for key in ('contract_hash', 'actual_timesteps', 'evaluation_protocol_hash'):
        values = [run.get(key) for run in completed]
        if None in values or len(set(values)) > 1:
            issues.append(f'Missing or mismatched {key}')
    scores = []
    for run in completed:
        values = [float(episode[metric]) for episode in run['episodes'] if episode.get(metric) is not None]
        if len(values) != len(run['episodes']) or not all(math.isfinite(value) for value in values):
            issues.append(f'Incomplete or nonfinite {metric} for seed {run["training_seed"]}')
        elif values:
            scores.append(statistics.mean(values))
    seen = {run['training_seed'] for run in runs}
    failed = sorted({run['training_seed'] for run in runs if run.get('status') == 'failed'})
    missing = sorted(set(planned_seeds) - seen)
    incomplete = sorted({run['training_seed'] for run in runs if run.get('status') not in {'completed', 'failed'}})
    unexpected = seen - set(planned_seeds)
    if unexpected:
        issues.append(f'Unexpected training seeds: {sorted(unexpected)}')
    estimate = statistics.mean(scores) if scores and not issues else None
    interval = None
    if len(scores) >= 2 and not issues:
        # Fixed RNG makes the report reproducible. Resample whole trained policies.
        rng = np.random.default_rng(1729)
        means = rng.choice(scores, size=(10000, len(scores)), replace=True).mean(axis=1)
        low, high = np.quantile(means, [.025, .975])
        interval = {'lower': float(low), 'upper': float(high), 'level': .95,
                    'method': 'percentile_bootstrap_10000', 'unit': 'independent_training_seed'}
    return {'metric': metric, 'estimate': estimate, 'confidence_interval': interval,
            'independent_training_runs': len(completed), 'planned_training_runs': len(planned_seeds),
            'evaluation_episodes': sum(len(run['episodes']) for run in completed),
            'per_training_seed': [{'training_seed': run['training_seed'], 'estimate': score}
                                  for run, score in zip(completed, scores)] if not issues else [],
            'failed_training_seeds': failed, 'missing_training_seeds': missing,
            'incomplete_training_seeds': incomplete, 'issues': issues, 'comparable': not issues,
            'claim_ready': not issues and not failed and not missing and not incomplete and len(completed) >= 5,
            'limitations': ['Small-sample bootstrap intervals can underestimate uncertainty.',
                            'Failed training runs are retained and prevent a complete-study claim.',
                            'Evaluation episodes are averaged within checkpoint before aggregation.']}


def compare_conditions(baseline, treatment):
    """Paired condition effect; the independent unit is a training seed block."""
    control = {item['training_seed']: item['estimate'] for item in baseline['per_training_seed']}
    variant = {item['training_seed']: item['estimate'] for item in treatment['per_training_seed']}
    if not baseline['comparable'] or not treatment['comparable'] or set(control) != set(variant) or len(control) < 2:
        return {'comparable': False, 'estimate': None, 'confidence_interval': None,
                'paired_training_seeds': 0, 'claim_ready': False,
                'reason': 'Comparison requires the same independent training seed blocks and compatible complete evaluations.'}
    differences = [variant[seed] - control[seed] for seed in sorted(control)]
    rng = np.random.default_rng(1729)
    means = rng.choice(differences, size=(10000, len(differences)), replace=True).mean(axis=1)
    lower, upper = np.quantile(means, [.025, .975])
    return {'comparable': True, 'estimate': statistics.mean(differences),
            'confidence_interval': {'lower': float(lower), 'upper': float(upper), 'level': .95,
                                    'method': 'paired_percentile_bootstrap_10000', 'unit': 'independent_training_seed_block'},
            'paired_training_seeds': len(differences),
            'claim_ready': baseline['claim_ready'] and treatment['claim_ready'],
            'reason': 'Native return difference; paired by the predeclared training seeds.'}
