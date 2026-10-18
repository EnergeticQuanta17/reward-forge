import { expect, test } from "@playwright/test";

for (const [environment, signal, description] of [
  ["Pendulum-v1", "Angular Velocity", "Angular velocity of the pendulum"],
  ["CartPole-v1", "Pole Angular Velocity", "Angular velocity of the pole"],
  ["LunarLander-v3", "Left Leg Contact", "Whether left leg is in contact with ground"],
  ["BipedalWalker-v3", "Vertical speed", "Vertical velocity of the walker"],
]) {
  test(`${environment} adds the chosen signal and condition, never the first signal automatically`, async ({ page }) => {
    let saved: { environment_id: string; rules: Array<{ observation: string; condition: string; threshold?: number; reward: number }> } | undefined;
    await page.setViewportSize({ width: 1487, height: 1100 });
    await page.addInitScript(({ environment }) => {
      localStorage.setItem("rl-studio-theme", "light");
      localStorage.setItem("rl-playground-training-state", JSON.stringify({ selectedEnvironment: environment, selectedAlgorithm: environment === "CartPole-v1" ? "DQN" : "PPO" }));
    }, { environment });
    await page.routeWebSocket("**/ws", (socket) => socket.onMessage((raw) => {
      const request = JSON.parse(String(raw));
      if (request.type === "initialize_session") socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: false } }));
      if (request.type === "save_reward_policy") {
        saved = request.data.policy;
        socket.send(JSON.stringify({ type: "reward_policy_saved", data: { policy_id: request.data.policy.id, policy_name: request.data.policy.name, environment_id: environment } }));
      }
    }));
    await page.goto("/dashboard?setup=graph");
    await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
    const components = page.locator(".loop-reward-component");
    const originalCount = await components.count();
    await page.getByRole("button", { name: "Add component", exact: true }).click();
    await expect(components).toHaveCount(originalCount);
    await expect(page.getByRole("button", { name: "Add reward component", exact: true })).toBeDisabled();
    await expect(page.getByRole("button", { name: "Apply reward", exact: true })).toBeDisabled();
    const choice = page.getByLabel("Environment signal", { exact: true });
    await expect(choice).toHaveValue("");
    if (environment !== "Pendulum-v1") await expect(choice.locator("option")).not.toContainText(["Cosine of Angle"]);
    await choice.selectOption(signal);
    await expect(page.getByRole("form", { name: "New reward component" })).toContainText(description);
    await page.getByLabel("When to trigger", { exact: true }).selectOption("Goes Above");
    await expect(page.getByRole("button", { name: "Add reward component", exact: true })).toBeDisabled();
    await page.getByLabel("Threshold", { exact: true }).fill("0.3");
    await page.getByLabel("Bonus or penalty", { exact: true }).fill("");
    await expect(page.getByRole("button", { name: "Add reward component", exact: true })).toBeDisabled();
    await page.getByLabel("Bonus or penalty", { exact: true }).fill("-0.75");
    await page.screenshot({ path: `../output/loop-reward-compose-${environment}.png`, fullPage: true });
    await page.getByRole("button", { name: "Add reward component", exact: true }).click();
    await expect(components).toHaveCount(originalCount + 1);
    await expect(components.last()).toContainText("Goes Above 0.3 · Penalty");
    await page.getByRole("button", { name: "Apply reward", exact: true }).click();
    await expect(page.getByRole("status").filter({ hasText: "Reward applied" })).toBeVisible();
    expect(saved?.environment_id).toBe(environment);
    expect(saved?.rules.at(-1)).toMatchObject({ observation: signal, condition: "Goes Above", threshold: .3, reward: -.75 });
    await page.getByRole("button", { name: "Close inspector", exact: true }).click();
    await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
    await expect(components).toHaveCount(originalCount + 1);
    await expect(components.last()).toContainText("Goes Above 0.3 · Penalty");
    await page.getByRole("button", { name: "Add component", exact: true }).click();
    await page.getByRole("button", { name: "Cancel", exact: true }).click();
    await expect(components).toHaveCount(originalCount + 1);
    await page.getByRole("button", { name: `Remove reward component ${originalCount + 1}`, exact: true }).click();
    await expect(components).toHaveCount(originalCount);
  });
}

test("live environment metadata supplies reward choices", async ({ page }) => {
  await page.routeWebSocket("**/ws", (socket) => socket.onMessage((raw) => {
    const request = JSON.parse(String(raw));
    if (request.type === "initialize_session") socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: false } }));
    if (request.type === "get_environment_details") socket.send(JSON.stringify({ type: "environment_details", data: { environment: { id: request.data.environment_id, observation_space: { observations: [{ name: "Custom sensor", description: "Signal provided by the current environment" }] } } } }));
  }));
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
  await page.getByRole("button", { name: "Add component", exact: true }).click();
  const choice = page.getByLabel("Environment signal", { exact: true });
  await expect(choice.locator("option")).toHaveCount(2);
  await choice.selectOption("Custom sensor");
  await expect(page.getByRole("form", { name: "New reward component" })).toContainText("Signal provided by the current environment");
});

test("switching environments changes choices and preserves separate drafts", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 1100 });
  await page.addInitScript(() => localStorage.setItem("rl-playground-training-state", JSON.stringify({ selectedEnvironment: "Pendulum-v1", selectedAlgorithm: "PPO" })));
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
  await page.getByRole("button", { name: "Add component", exact: true }).click();
  await page.getByLabel("Environment signal", { exact: true }).selectOption("Sine of Angle");
  await page.getByLabel("When to trigger", { exact: true }).selectOption("Decreases");
  await page.getByLabel("Bonus or penalty", { exact: true }).fill("0.2");
  await page.getByRole("button", { name: "Add reward component", exact: true }).click();
  for (const environment of ["CartPole-v1", "Pendulum-v1"]) {
    await page.getByRole("button", { name: "Configure Environment", exact: true }).click();
    await page.getByLabel("Search environments").fill(environment);
    await page.getByRole("button", { name: `Select ${environment}`, exact: true }).click();
    await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
    await expect(page.locator(".loop-reward-component")).toHaveCount(environment === "Pendulum-v1" ? 4 : 3);
    await page.getByRole("button", { name: "Add component", exact: true }).click();
    const choice = page.getByLabel("Environment signal", { exact: true });
    await expect(choice.locator("option")).toContainText([environment === "Pendulum-v1" ? "Sine of Angle" : "Pole Angle"]);
    await choice.selectOption(environment === "Pendulum-v1" ? "Angular Velocity" : "Cart Velocity");
    await page.getByRole("button", { name: "Add reward component", exact: true }).scrollIntoViewIfNeeded();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
    await page.screenshot({ path: `../output/loop-reward-compose-mobile-${environment}.png`, fullPage: true });
    await page.getByRole("button", { name: "Cancel", exact: true }).click();
  }
  await expect(page.locator(".loop-reward-component").last()).toContainText("Decreases · Bonus");
  await expect(page.getByLabel("Reward value 4", { exact: true })).toHaveValue("0.2");
});

for (const width of [390, 1487]) {
  test(`custom reward formula opens after existing terms at ${width}px and is saved for training`, async ({ page }) => {
    let saved: Record<string, unknown> | undefined;
    let trainingRewardId: unknown;
    await page.setViewportSize({ width, height: 1100 });
    await page.addInitScript(() => localStorage.setItem("rl-playground-training-state", JSON.stringify({ selectedEnvironment: "Pendulum-v1", selectedAlgorithm: "PPO" })));
    await page.routeWebSocket("**/ws", (socket) => socket.onMessage((raw) => {
      const request = JSON.parse(String(raw));
      if (request.type === "initialize_session") socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: false } }));
      if (request.type === "save_reward_policy") {
        saved = request.data.policy;
        socket.send(JSON.stringify({ type: "reward_policy_saved", data: { policy_id: saved!.id, policy_name: saved!.name, environment_id: "Pendulum-v1" } }));
      }
      if (request.type === "start_training") trainingRewardId = request.data.reward_policy_id;
    }));
    await page.goto("/dashboard?setup=graph");
    await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
    await page.getByRole("button", { name: "Add component", exact: true }).click();
    await page.getByLabel("Environment signal", { exact: true }).selectOption("Sine of Angle");
    await page.getByRole("button", { name: "Add reward component", exact: true }).click();
    await expect(page.locator(".loop-reward-component")).toHaveCount(4);
    await page.getByRole("button", { name: "Add component", exact: true }).click();
    expect(await page.evaluate(() => {
      const last = [...document.querySelectorAll(".loop-reward-component")].at(-1)!;
      const composer = document.querySelector(".loop-reward-composer")!;
      return Boolean(last.compareDocumentPosition(composer) & Node.DOCUMENT_POSITION_FOLLOWING) && composer.getBoundingClientRect().top >= last.getBoundingClientRect().bottom;
    })).toBe(true);
    await page.getByLabel("Component type", { exact: true }).selectOption("formula");
    await expect(page.getByRole("button", { name: "Add reward component", exact: true })).toBeDisabled();
    await page.getByLabel("Reward name", { exact: true }).fill("Smooth upright balance");
    const formula = "obs[0] - 0.05 * obs[2] ** 2 - 0.01 * action[0] ** 2";
    await page.getByLabel("Reward formula", { exact: true }).fill(formula);
    await page.getByLabel("Formula scale", { exact: true }).fill("0.5");
    await page.getByRole("button", { name: "Add reward component", exact: true }).scrollIntoViewIfNeeded();
    await page.screenshot({ path: `../output/loop-custom-formula-${width}.png`, fullPage: true });
    await page.getByRole("button", { name: "Add reward component", exact: true }).click();
    const custom = page.locator(".loop-reward-component").last();
    await expect(custom).toContainText("Smooth upright balance");
    await custom.locator("summary").click();
    await expect(page.getByLabel("Custom reward formula 5", { exact: true })).toHaveValue(formula);
    await page.getByRole("button", { name: "Apply reward", exact: true }).click();
    await expect(page.getByRole("status").filter({ hasText: "Reward applied" })).toBeVisible();
    expect((saved!.rules as Record<string, unknown>[]).at(-1)).toMatchObject({ name: "Smooth upright balance", condition: "Expression", expression: formula, reward: .5 });
    await page.getByRole("button", { name: "Close inspector", exact: true }).click();
    await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
    await page.locator(".loop-reward-component").last().locator("summary").click();
    await expect(page.getByLabel("Custom reward formula 5", { exact: true })).toHaveValue(formula);
    await page.getByRole("button", { name: "Start training", exact: true }).click();
    await expect.poll(() => trainingRewardId).toBe(saved!.id);
  });
}
