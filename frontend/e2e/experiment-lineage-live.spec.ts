import { expect, test } from "@playwright/test";

// Opt-in read-only verification against a running research workspace.
test("live lineage shows real workspace roots and opens a comparison without starting compute", async ({ page }) => {
  test.skip(!process.env.LINEAGE_LIVE_URL, "Set LINEAGE_LIVE_URL to verify a running workspace.");
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem('rl-studio-theme', 'light'));
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.goto(process.env.LINEAGE_LIVE_URL!);
  const graph = page.getByRole('region', { name: 'Experiment ancestry tree' });
  await expect(graph.locator('.react-flow__node').first()).toBeVisible();
  await expect(graph.getByRole('button', { name: 'Switch tree orientation' })).toHaveText('Top → down');
  await expect(graph.getByText(/^Showing 1 of \d+ workspace roots$/)).toBeVisible();
  await graph.getByRole('button', { name: /^Inspect changes from/ }).first().click();
  const transition = page.getByRole('dialog', { name: 'Experiment transition' });
  await expect(transition.getByRole('heading', { name: 'What this experiment tests' })).toBeVisible();
  await expect(transition.getByRole('region', { name: 'Recorded parameter changes' })).toBeVisible();
  await page.screenshot({ path: '../output/playwright/lineage-edge-live.png', animations: 'disabled' });
  await transition.getByRole('button', { name: 'Back to tree' }).click();
  await graph.getByRole('button', { name: /^Select .*Root experiment$/ }).first().click();
  const results = page.getByRole('complementary', { name: 'Selected experiment details' });
  await expect(results.getByRole('heading', { name: 'Training performance' })).toBeVisible();
  await expect(results.getByRole('region', { name: 'Training reward curve' })).toBeVisible();
  await expect(results.getByText('No recorded rollout', { exact: true })).toBeVisible();
  await page.screenshot({ path: '../output/playwright/lineage-results-live.png', fullPage: true, animations: 'disabled' });
  const checks = graph.getByRole('checkbox');
  await checks.nth(0).check();
  await checks.nth(1).check();
  await expect(page.getByRole('dialog', { name: 'Experiment details' })).toBeHidden();
  await page.getByRole('button', { name: 'Compare selected (2/4)' }).click();
  const dialog = page.getByRole('dialog', { name: 'Compare 2 experiments' });
  await expect(dialog).toBeVisible();
  await expect(dialog.locator('.lineage-compare__table article')).toHaveCount(2);
  await page.screenshot({ path: '../output/playwright/lineage-fixes-live-comparison.png', fullPage: true, animations: "disabled" });
  await dialog.getByRole('button', { name: 'Back to tree' }).click();
  await expect(dialog).toBeHidden();
  await page.screenshot({ path: '../output/playwright/lineage-fixes-live-desktop.png', fullPage: true, animations: "disabled" });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  await expect.poll(async () => {
    const outer = await graph.locator('.react-flow__minimap').boundingBox();
    const svg = await graph.locator('.react-flow__minimap svg').boundingBox();
    return Boolean(outer && svg && Math.abs(outer.width - svg.width) < 4);
  }).toBe(true);
  await page.screenshot({ path: '../output/playwright/lineage-fixes-live-mobile.png', fullPage: true, animations: "disabled" });
  expect(errors).toEqual([]);
});
