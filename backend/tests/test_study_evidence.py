import unittest


def run(seed, score):
    return dict(condition='baseline', training_seed=seed, status='completed', checkpoint_sha256=str(seed),
                actual_timesteps=4096, contract_hash='fixed', evaluation_protocol_hash='protocol',
                episodes=[{'return': score, 'seed': 101}, {'return': score + 2, 'seed': 103}])


class StudyEvidenceTests(unittest.TestCase):
    def test_uncertainty_uses_training_runs_not_evaluation_episodes(self):
        from policy_loop.study_statistics import summarize_condition
        single = summarize_condition([run(7, 10)], planned_seeds=[7, 8, 9])
        self.assertEqual(single['independent_training_runs'], 1)
        self.assertIsNone(single['confidence_interval'])
        self.assertEqual(single['estimate'], 11)
        repeated = run(8, 100)
        repeated['episodes'] *= 10
        group = summarize_condition([run(7, 10), repeated], planned_seeds=[7, 8])
        self.assertEqual(group['estimate'], 56)
        self.assertEqual(group['independent_training_runs'], 2)
        self.assertEqual(group['confidence_interval']['unit'], 'independent_training_seed')

    def test_failures_and_missing_seeds_remain_visible(self):
        from policy_loop.study_statistics import summarize_condition
        failed = dict(condition='baseline', training_seed=8, status='failed', error='nonfinite loss')
        result = summarize_condition([run(7, 10), failed], planned_seeds=[7, 8, 9])
        self.assertEqual(result['failed_training_seeds'], [8])
        self.assertEqual(result['missing_training_seeds'], [9])
        self.assertFalse(result['claim_ready'])

    def test_duplicate_identity_or_different_contract_is_not_comparable(self):
        from policy_loop.study_statistics import summarize_condition
        for key, value in [('training_seed', 7), ('checkpoint_sha256', '7'), ('contract_hash', 'changed'), ('actual_timesteps', 8192), ('evaluation_protocol_hash', 'changed')]:
            other = run(8, 10)
            other[key] = value
            result = summarize_condition([run(7, 10), other], planned_seeds=[7, 8])
            self.assertFalse(result['comparable'], key)
            self.assertTrue(result['issues'], key)

    def test_paired_difference_resamples_training_seed_blocks(self):
        from policy_loop.study_statistics import summarize_condition, compare_conditions
        baseline = summarize_condition([run(seed, seed * 10) for seed in range(5)], list(range(5)))
        treatment = summarize_condition([run(seed, seed * 10 + 3) for seed in range(5)], list(range(5)))
        effect = compare_conditions(baseline, treatment)
        self.assertEqual(effect['estimate'], 3)
        self.assertEqual(effect['paired_training_seeds'], 5)
        self.assertEqual(effect['confidence_interval']['lower'], 3)
        self.assertEqual(effect['confidence_interval']['upper'], 3)
        different = summarize_condition([run(seed, 20) for seed in range(10, 15)], list(range(10, 15)))
        self.assertFalse(compare_conditions(baseline, different)['comparable'])
