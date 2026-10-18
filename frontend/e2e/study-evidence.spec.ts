import { expect, test } from '@playwright/test';

test('Lineage reports independent training seeds and retains failures', async ({ page }) => {
  await page.route('**/api/studies', route => route.fulfill({ json: { studies: [{ study_id: 'standing', purpose: 'research', status: 'incomplete', claim_ready: false }] } }));
  const summary = { estimate: 120, confidence_interval: { lower: 90, upper: 150 }, independent_training_runs: 2,
    planned_training_runs: 5, evaluation_episodes: 10, failed_training_seeds: [29], missing_training_seeds: [43, 61],
    incomplete_training_seeds: [], comparable: true, claim_ready: false, issues: [], robustness: {}, scenarios: {} };
  await page.route('**/api/studies/standing', route => route.fulfill({ json: { study_id: 'standing', purpose: 'research', status: 'incomplete', claim_ready: false,
    plan: { training_seeds: [7, 17, 29, 43, 61], steps: 1048576, validation: { seeds: [101, 103] }, test: { seeds: [211, 223] } },
    conditions: { baseline: summary }, runs: [{ condition: 'baseline', training_seed: 29, status: 'failed', error: 'nonfinite loss', episodes: [] }] } }));
  await page.goto('/experiments/lineage');
  await expect(page.getByRole('heading', { name: 'Independent training comparison' })).toBeVisible();
  await page.getByRole('button', { name: 'Open standing' }).click();
  await expect(page.getByText('2 / 5 independent training seeds')).toBeVisible();
  await expect(page.getByText('Failed training seeds: 29')).toBeVisible();
  await page.getByText('Every run · source, checkpoint, actual steps and incidents').click();
  await expect(page.getByText('nonfinite loss')).toBeVisible();
  await expect(page.getByText('Evaluation episodes are averaged within each checkpoint. Uncertainty is computed across independent training seeds.')).toBeVisible();
  await expect(page.getByRole('link', { name: 'Export study evidence' })).toHaveAttribute('href', /studies\/standing\/bundle$/);
  await expect(page.getByText('Complete-study claim unavailable')).toBeVisible();
});
