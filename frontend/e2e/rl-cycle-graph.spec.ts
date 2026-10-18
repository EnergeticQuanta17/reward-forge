import { expect, test } from "@playwright/test";

test("graph config carries through Classic and survives a refresh", async ({ page }) => {
  await page.goto("/dashboard");
  await page.getByRole("button", { name: "RL Loop", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build the learning loop" })).toBeVisible();
  await page.getByRole("button", { name: "Configure Environment", exact: true }).click();
  await page.getByLabel("Search environments").fill("Pendulum");
  await page.getByRole("button", { name: "Select Pendulum-v1", exact: true }).click();
  await expect(page.getByLabel("Environment details")).toContainText("Box(3)");
  await page.getByRole("button", { name: "Configure Hyperparameters", exact: true }).click();
  await page.getByLabel("Learning Rate (α)", { exact: true }).fill("0.002");
  await page.getByRole("button", { name: "Classic", exact: true }).click();
  await expect(page.getByRole("button", { name: "Choose environment, current Pendulum-v1" })).toBeVisible();
  await page.getByRole("button", { name: "RL Loop", exact: true }).click();
  await page.getByRole("button", { name: "Configure Hyperparameters", exact: true }).click();
  await expect(page.getByLabel("Learning Rate (α)", { exact: true })).toHaveValue("0.002");
  await page.reload();
  await expect(page.getByRole("heading", { name: "Build the learning loop" })).toBeVisible();
});

test("graph prevents incompatible algorithms and validates settings", async ({ page }) => {
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Configure Policy", exact: true }).click();
  await expect(page.getByRole("button", { name: "Select SAC", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Select PPO", exact: true }).click();
  await page.getByRole("button", { name: "Configure Hyperparameters", exact: true }).click();
  await page.getByLabel("Learning Rate (α)", { exact: true }).fill("2");
  await expect(page.getByRole("alert").filter({ hasText: "Learning Rate" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Start training", exact: true })).toBeDisabled();
  await page.getByLabel("Learning Rate (α)", { exact: true }).fill("");
  await expect(page.getByRole("alert").filter({ hasText: "Enter a finite number" })).toBeVisible();
  await page.getByRole("button", { name: "Reset hyperparameters" }).click();
  await expect(page.getByLabel("Learning Rate (α)", { exact: true })).toHaveValue("0.0003");
  await page.getByRole("button", { name: "Next cycle step" }).click();
  await expect(page.getByLabel("Cycle walkthrough")).toContainText("Policy chooses an action");
});

for (const width of [390, 768, 1440]) {
  test(`graph and inspector fit ${width}px`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.setViewportSize({ width, height: 1000 });
    await page.goto("/dashboard?setup=graph");
    await page.getByRole("button", { name: "Configure Environment", exact: true }).click();
    await expect(page.getByLabel("Search environments")).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
    await page.screenshot({ path: `../output/rl-cycle-${width}.png`, fullPage: true });
    await page.getByRole("button", { name: "Classic", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Set up your experiment" })).toBeVisible();
    expect(errors).toEqual([]);
  });
}

test("graph starts the configured run and locks settings while it runs", async ({ page }) => {
  let startRequest: Record<string, unknown> | undefined;
  await page.routeWebSocket("**/ws", (socket) => {
    socket.onMessage((raw) => {
      const request = JSON.parse(String(raw));
      if (request.type === "initialize_session") socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: false } }));
      if (request.type === "start_training") {
        startRequest = request.data;
        socket.send(JSON.stringify({ type: "training_start_success", data: { ...request.data, run_id: "graph-run" } }));
      }
    });
  });
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Configure Hyperparameters", exact: true }).click();
  await page.getByLabel("Learning Rate (α)", { exact: true }).fill("0.002");
  await page.getByLabel("Episode budget", { exact: true }).fill("5");
  await page.getByLabel("Success target (optional)", { exact: true }).fill("0");
  await page.getByRole("button", { name: "Start training", exact: true }).click();
  await expect.poll(() => startRequest).toMatchObject({ environment: "CartPole-v1", algorithm: "DQN", episodes: 5, success_threshold: 0, hyperparameters: { learning_rate: 0.002 } });
  await expect(page.getByLabel("Learning Rate (α)", { exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Classic", exact: true }).click();
  await expect(page.getByRole("button", { name: "Start training", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
});

test("custom environment editor loads into the graph without losing the mode", async ({ page }) => {
  await page.route("**/environments/templates", (route) => route.fulfill({ json: { templates: [{ id: "template_gridworld", name: "GridWorld", category: "Navigation", description: "Grid", action_space: "Discrete(4)", observation_space: "Box(2)", code: "class CustomGridWorldEnv: pass" }] } }));
  await page.route("**/environments/plugin", (route) => route.fulfill({ json: { plugin: { id: "CustomGridWorld-v0", name: "Graph world", class_name: "CustomGridWorldEnv", action_space: "Discrete(4)", observation_space: "Box(2)", action_space_type: "discrete", max_episode_steps: 75, compatible_algorithms: ["DQN"], validation_metrics: { dry_run_steps: 5, latency_ms: 1, render_mode_rgb: true } } } }));
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Configure Environment", exact: true }).click();
  await page.getByRole("button", { name: "Create custom environment", exact: true }).click();
  await page.getByLabel("Max Episode Steps", { exact: true }).fill("75");
  await page.getByRole("button", { name: /Compile & Dry-Run/ }).click();
  await expect(page.getByText("Verified & Registered Dynamically")).toBeVisible();
  await page.getByRole("button", { name: /Load into Training Studio/ }).click();
  await expect(page.getByRole("heading", { name: "Build the learning loop" })).toBeVisible();
  await expect(page.getByLabel("Environment details")).toContainText("custom environment");
  await expect(page.getByLabel("RL loop experiment setup")).toContainText("CustomGridWorld-v0");
  await expect(page.getByLabel("Environment details")).toContainText("75 steps");
  await page.getByRole("button", { name: "Configure Policy", exact: true }).click();
  await expect(page.getByRole("button", { name: "Select SAC", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Classic", exact: true }).click();
  await page.getByRole("button", { name: "RL Loop", exact: true }).click();
  await page.getByRole("button", { name: "Configure Policy", exact: true }).click();
  await expect(page.getByRole("button", { name: "Select SAC", exact: true })).toBeDisabled();
});

test("switching the view preserves an edited budget on a saved session", async ({ page }) => {
  await page.route("**/sessions/graph-saved", (route) => route.fulfill({ json: { session_id: "graph-saved", environment_id: "CartPole-v1", algorithm_name: "DQN", state: "completed", max_episodes: 2, episodes_completed: 2, metrics_snapshot: { episode_rewards: [3, 4] } } }));
  await page.goto("/dashboard?session_id=graph-saved&setup=classic");
  await expect(page.getByRole("heading", { name: "Run results", exact: true })).toBeVisible();
  await page.getByLabel("Episode budget", { exact: true }).fill("9");
  await page.getByRole("button", { name: "RL Loop", exact: true }).click();
  await expect(page).toHaveURL(/session_id=graph-saved/);
  await page.getByRole("button", { name: "Configure Hyperparameters", exact: true }).click();
  await expect(page.getByLabel("Episode budget", { exact: true })).toHaveValue("9");
});

test("graph cards can be dragged, zoomed, and arranged", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/dashboard?setup=graph");
  const node = page.locator('.react-flow__node[data-id="policy"]');
  await expect(node).toBeVisible();
  const original = await node.getAttribute("style");
  const header = await node.locator(".cycle-node__drag").boundingBox();
  await page.mouse.move(header!.x + header!.width / 2, header!.y + header!.height / 2);
  await page.mouse.down();
  await page.mouse.move(header!.x + header!.width / 2 + 40, header!.y + header!.height / 2 + 25, { steps: 10 });
  await page.mouse.up();
  await expect(node).not.toHaveAttribute("style", original!);
  const viewport = page.locator(".cycle-canvas .react-flow__viewport");
  const beforeZoom = await viewport.getAttribute("style");
  await page.getByRole("button", { name: /zoom in/i }).click();
  await expect(viewport).not.toHaveAttribute("style", beforeZoom!);
  await page.getByRole("button", { name: "Arrange", exact: true }).click();
  await expect(node).toHaveAttribute("style", original!);
});
