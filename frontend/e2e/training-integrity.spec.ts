import { expect, test } from '@playwright/test';

test('unfinished search cannot launch fabricated trials', async ({ page }) => {
  await page.goto('/hyperparameter-optimization');
  await expect(page.getByRole('heading', { name: 'Search execution unavailable' })).toBeVisible();
  await expect(page.getByRole('button', { name: /launch|start|pause|stop/i })).toHaveCount(0);
  await expect(page.getByRole('link', { name: 'Search studies', exact: true })).toHaveCount(0);
  await expect(page.getByRole('link', { name: 'Open Training Studio', exact: true })).toBeVisible();
});
