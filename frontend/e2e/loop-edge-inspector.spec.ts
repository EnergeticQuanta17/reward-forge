import { expect, test } from '@playwright/test';

test('edge inspector pins run data and keeps step selection across arrows', async ({ page }) => {
  const tensor = (values: number[]) => ({ dtype: 'float32', shape: [values.length], values, preview: false });
  await page.route('**/loop-traces', route => route.fulfill({ json: { runs: [
    { session_id: 's', run_id: 'recorded', environment_id: 'CartPole-v1', algorithm_name: 'PPO', trace_available: true, live: false },
    { session_id: 's', run_id: 'legacy', environment_id: 'CartPole-v1', algorithm_name: 'PPO', trace_available: false, live: false },
  ] } }));
  await page.route('**/sessions/s/runs/recorded/trace', route => route.fulfill({ json: {
    source: 'training', sampling: 'Bounded samples', samples: [
      { episode: 1, step: 1, observation: tensor([.1, .2, .3, .4]), next_observation: tensor([.2, .3, .4, .5]), action: tensor([0]), reward: 1, terminated: false, truncated: false, update: {} },
      { episode: 1, step: 2, observation: tensor([.2, .3, .4, .5]), next_observation: tensor([.3, .4, .5, .6]), action: tensor([1]), reward: 2, terminated: true, truncated: false, update: {} },
    ],
  } }));
  await page.goto('/dashboard?setup=graph');
  await page.getByRole('button', { name: 'Inspect Action data' }).hover();
  const popup = page.getByRole('dialog', { name: 'Edge data inspector' });
  await expect(popup).toBeVisible();
  await popup.getByRole('button', { name: 'Pin inspector' }).click();
  await page.mouse.move(0, 0);
  await expect(popup).toContainText('Recorded training');
  await popup.getByRole('button', { name: 'Next sampled step' }).click();
  await expect(popup).toContainText('Step 2');
  await expect(popup.getByLabel('Flow payload')).toContainText('1');
  await page.getByRole('button', { name: 'Inspect Reward data' }).first().click();
  await expect(popup).toContainText('Step 2');
  await expect(popup.getByLabel('Flow payload')).toContainText('2');
  await popup.getByLabel('Source run').selectOption('s/legacy');
  await expect(popup).toContainText('Step data unavailable');
  await expect(popup.getByLabel('Flow payload')).toHaveCount(0);
  await page.keyboard.press('Escape');
  await expect(popup).toHaveCount(0);
});

for (const width of [390, 1487]) {
  test(`edge inspector stays within viewport at ${width}px and works without trace data`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.route('**/loop-traces', route => route.fulfill({ json: { runs: [] } }));
    await page.goto('/dashboard?setup=graph');
    await page.getByRole('button', { name: 'Inspect Action data' }).click();
    const popup = page.getByRole('dialog', { name: 'Edge data inspector' });
    await expect(popup).toContainText('No recorded runs yet');
    const box = await popup.boundingBox();
    expect(box!.x).toBeGreaterThanOrEqual(0);
    expect(box!.x + box!.width).toBeLessThanOrEqual(width);
    expect(box!.y + box!.height).toBeLessThanOrEqual(900);
    await page.screenshot({ path: `../output/playwright/loop-edge-inspector-${width}.png` });
    // Park the pointer away from the graph so a late fit-view re-layout cannot re-hover the edge label and reopen the preview.
    await page.mouse.move(0, 0);
    await page.keyboard.press('Escape');
    await expect(popup).toHaveCount(0);
  });
}

test('keyboard opens an edge and hover preview dismisses after leaving', async ({ page }) => {
  await page.route('**/loop-traces', route => route.fulfill({ json: { runs: [] } }));
  await page.goto('/dashboard?setup=graph');
  const action = page.getByRole('button', { name: 'Inspect Action data' });
  await action.hover();
  const popup = page.getByRole('dialog', { name: 'Edge data inspector' });
  await expect(popup).toBeVisible();
  await page.mouse.move(0, 0);
  await expect(popup).toHaveCount(0);
  await action.focus();
  await expect(popup).toBeVisible();
  await expect(popup.getByRole('button', { name: 'Inspector pinned' })).toHaveAttribute('aria-pressed', 'true');
  await page.keyboard.press('Escape');
  await expect(popup).toHaveCount(0);
});
