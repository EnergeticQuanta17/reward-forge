import { expect, test } from "@playwright/test";

async function openFormula(page, environment: string) {
  await page.addInitScript((environment) => {
    localStorage.setItem('rl-studio-theme', 'light');
    localStorage.setItem('rl-playground-training-state', JSON.stringify({selectedEnvironment: environment, selectedAlgorithm:'PPO'}));
  }, environment);
  await page.goto('/dashboard?setup=graph');
  await page.getByRole('button',{name:'Configure Reward',exact:true}).click();
  await page.getByRole('button',{name:'Add component',exact:true}).click();
  await page.getByLabel('Component type',{exact:true}).selectOption('formula');
}

for (const width of [390,1487]) {
  test(`formula guide explains and inserts current, previous, action and base inputs at ${width}px`, async ({page}) => {
    await page.setViewportSize({width,height:1100});
    await openFormula(page,'Pendulum-v1');
    const guide=page.getByRole('region',{name:'Input guide for Pendulum-v1'});
    await expect(guide).toContainText('+1 is upright');
    await expect(guide).toContainText('rad/s · -8.0 to 8.0');
    const formula=page.getByLabel('Reward formula',{exact:true});
    await page.getByRole('button',{name:'Insert obs[0]',exact:true}).click();
    await expect(formula).toHaveValue('obs[0]');
    await expect(page.getByLabel('Inputs in this formula')).toContainText('Upright alignment');
    await formula.fill('obs[0] - ');
    await guide.getByLabel('Observation timing').selectOption('previous');
    await guide.getByRole('button',{name:'Insert prev_obs[0]',exact:true}).click();
    await expect(formula).toHaveValue('obs[0] - prev_obs[0]');
    await expect(page.getByLabel('Inputs in this formula')).toContainText('Previous: Upright alignment');
    await guide.getByRole('tab',{name:'Actions',exact:true}).click();
    await expect(guide).toContainText('counterclockwise');
    await formula.fill('0.1 * ');
    await guide.getByRole('button',{name:'Insert action[0]',exact:true}).click();
    await expect(formula).toHaveValue('0.1 * action[0]');
    await guide.getByRole('tab',{name:'Base reward',exact:true}).click();
    await formula.fill('0.1 * ');
    await guide.getByRole('button',{name:'Insert original_reward',exact:true}).click();
    await expect(formula).toHaveValue('0.1 * original_reward');
    await guide.getByRole('tab',{name:'Observations',exact:true}).click();
    await guide.getByLabel('Observation timing').selectOption('current');
    await page.getByText('Start from an explained example',{exact:true}).click();
    await page.getByRole('button',{name:'Use smooth upright balance',exact:true}).click();
    await expect(formula).toHaveValue('obs[0] - 0.05 * obs[2] ** 2 - 0.01 * action[0] ** 2');
    await expect(page.getByLabel('Reward name',{exact:true})).toHaveValue('Smooth upright balance');
    await expect(page.getByLabel('Inputs in this formula')).toContainText('Rotation speed');
    await guide.getByText('Layout and documentation',{exact:true}).click();
    const doc=guide.getByRole('link',{name:'Full stored environment reference'});
    const response=await page.request.get((await doc.getAttribute('href'))!);
    expect(response.ok()).toBe(true);
    expect(await response.text()).toContain('Episode Truncation');
    await guide.getByText('Layout and documentation',{exact:true}).click();
    await page.getByLabel('Reward name',{exact:true}).scrollIntoViewIfNeeded();
    expect(await page.evaluate(() => document.documentElement.scrollWidth<=innerWidth+1)).toBe(true);
    await page.screenshot({path:`../output/loop-formula-guide-${width}.png`,fullPage:true});
  });
}

test('discrete action guide uses one action ID and observation semantics change with environment',async ({page})=>{
  await openFormula(page,'CartPole-v1');
  const guide=page.getByRole('region',{name:'Input guide for CartPole-v1'});
  await expect(guide).toContainText('Cart Position');
  await expect(guide).not.toContainText('Upright alignment');
  await guide.getByRole('tab',{name:'Actions',exact:true}).click();
  await expect(guide).toContainText('0: Push cart left; 1: Push cart right');
  await expect(guide.getByRole('button',{name:'Insert action[0]',exact:true})).toHaveCount(1);
  await expect(guide.getByRole('button',{name:'Insert action[1]',exact:true})).toHaveCount(0);
});

test('large observation guide searches grouped features and prevents invalid group indices',async({page})=>{
  await openFormula(page,'Humanoid-v5');
  const guide=page.getByRole('region',{name:'Input guide for Humanoid-v5'});
  await guide.getByLabel('Search formula inputs').fill('Body inertia');
  await expect(guide.locator('.formula-input-card')).toHaveCount(1);
  await guide.getByLabel('Index for Body inertia').fill('174');
  await guide.getByRole('button',{name:'Insert obs[174]',exact:true}).click();
  await expect(page.getByLabel('Reward formula',{exact:true})).toHaveValue('obs[174]');
  await guide.getByLabel('Index for Body inertia').fill('175');
  await expect(guide.getByRole('button',{name:'Insert obs[175]',exact:true})).toBeDisabled();
  await guide.getByLabel('Search formula inputs').fill('not-a-sensor');
  await expect(guide).toContainText('No inputs match your search.');
});
