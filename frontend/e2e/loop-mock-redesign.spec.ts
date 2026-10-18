import { expect, test } from "@playwright/test";

test("compact loop expands into the contextual builder and returns to Classic", async ({ page }) => {
  await page.setViewportSize({ width: 1487, height: 1058 });
  await page.goto("/dashboard?setup=graph");
  await expect(page.getByRole("heading", { name: "Build the learning loop" })).toBeVisible();
  await expect(page.locator(".cycle-canvas .react-flow__node")).toHaveCount(5);
  await expect(page.getByRole("button", { name: "Expand all", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Preview rollout", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Expand all", exact: true }).click();
  await expect(page.locator(".loop-node__visual").first()).toBeVisible();
  await page.getByRole("button", { name: "Configure Environment", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Choose your world" })).toBeVisible();
  await page.getByLabel("Search environments").fill("Bipedal");
  await page.getByRole("button", { name: "Select BipedalWalker-v3", exact: true }).click();
  await page.getByRole("button", { name: "Close inspector", exact: true }).click();
  await page.getByRole("button", { name: "Collapse all", exact: true }).click();
  await expect(page.locator(".loop-node__visual")).toHaveCount(0);
  await page.getByRole("button", { name: "Classic", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Set up your experiment" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Choose environment, current BipedalWalker-v3" })).toBeVisible();
});

test("rollout preview is honest before a model is trained", async ({ page }) => {
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Preview rollout", exact: true }).click();
  await expect(page.getByText("Train a policy to preview its rollout.", { exact: true })).toBeVisible();
});

test("reward draft applies only after server validation and is included in training", async ({ page }) => {
  let saved: { id: string; name: string; environment_id: string; rules: unknown[] } | undefined;
  let training: Record<string, unknown> | undefined;
  await page.routeWebSocket("**/ws", (socket) => socket.onMessage((raw) => {
    const request = JSON.parse(String(raw));
    if (request.type === "initialize_session") socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: false } }));
    if (request.type === "save_reward_policy") { saved = request.data.policy; socket.send(JSON.stringify({ type: "reward_policy_saved", data: { policy_id: saved!.id, policy_name: saved!.name, environment_id: saved!.environment_id } })); }
    if (request.type === "start_training") { training = request.data; socket.send(JSON.stringify({ type: "training_start_success", data: { ...request.data, run_id: "reward-run" } })); }
  }));
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
  await page.getByLabel("Reward value 1", { exact: true }).fill("0.75");
  await page.getByRole("button", { name: "Add component", exact: true }).click();
  await page.getByLabel("Environment signal", { exact: true }).selectOption("Pole Angular Velocity");
  await page.getByRole("button", { name: "Add reward component", exact: true }).click();
  await page.getByRole("button", { name: "Apply reward", exact: true }).click();
  await expect(page.getByRole("status").filter({ hasText: "Reward applied" })).toBeVisible();
  expect(saved!.rules).toHaveLength(4);
  await page.getByRole("button", { name: "Start training", exact: true }).click();
  await expect.poll(() => training?.reward_policy_id).toBe(saved!.id);
});

test("capture the compact and expanded mock states", async ({ page }) => {
  await page.setViewportSize({ width: 1487, height: 1058 });
  await page.addInitScript(() => localStorage.setItem("rl-playground-training-state", JSON.stringify({ selectedEnvironment: "BipedalWalker-v3", selectedAlgorithm: "PPO" })));
  await page.goto("/dashboard?setup=graph");
  await expect(page.locator('.react-flow__node[data-id="environment"]')).toContainText("BipedalWalker-v3");
  await page.getByRole("button", { name: "Fit view", exact: true }).click();
  await page.waitForTimeout(350);
  await page.screenshot({ path: "../output/loop-compact.png" });
  await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Shape the reward" })).toBeVisible();
  await page.getByRole("button", { name: "Preview rollout", exact: true }).click();
  await page.waitForTimeout(350);
  await page.screenshot({ path: "../output/loop-expanded.png" });
});

test("rejected reward stays a draft and can be corrected", async ({ page }) => {
  let attempts = 0;
  await page.routeWebSocket("**/ws", (socket) => socket.onMessage((raw) => {
    const request = JSON.parse(String(raw));
    if (request.type === "initialize_session") socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: false } }));
    if (request.type === "save_reward_policy") {
      attempts += 1;
      const policy = request.data.policy;
      socket.send(JSON.stringify(attempts === 1 ? { type: "reward_policy_validation_error", data: { errors: ["Check the reward condition."] } } : { type: "reward_policy_saved", data: { policy_id: policy.id, policy_name: policy.name, environment_id: policy.environment_id } }));
    }
  }));
  await page.goto("/dashboard?setup=graph");
  await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
  await page.getByLabel("Reward value 1", { exact: true }).fill("0.85");
  await page.getByRole("button", { name: "Apply reward", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: "Check the reward condition." })).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem("selected_reward_policy_id"))).toBeNull();
  await page.getByRole("button", { name: "Close inspector", exact: true }).click();
  await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
  await expect(page.getByLabel("Reward value 1", { exact: true })).toHaveValue("0.85");
  await page.getByRole("button", { name: "Apply reward", exact: true }).click();
  await expect(page.getByRole("status").filter({ hasText: "Reward applied" })).toBeVisible();
});

test("trained rollout opens the existing player from the graph", async ({ page }) => {
  let demo: Record<string, unknown> | undefined;
  await page.route("**/sessions/loop-preview", (route) => route.fulfill({ json: { session_id: "loop-preview", environment_id: "CartPole-v1", algorithm_name: "DQN", state: "completed", max_episodes: 2, episodes_completed: 2, metrics_snapshot: { episode_rewards: [3, 4] } } }));
  await page.routeWebSocket("**/ws", (socket) => socket.onMessage((raw) => {
    const request = JSON.parse(String(raw));
    if (request.type === "initialize_session") socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: true } }));
    if (request.type === "run_demo") demo = request.data;
  }));
  await page.goto("/dashboard?session_id=loop-preview&setup=graph");
  await expect(page.getByRole("heading", { name: "Run results", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Preview rollout", exact: true }).click();
  await page.getByRole("button", { name: "Watch trained policy", exact: true }).click();
  await expect.poll(() => demo).toMatchObject({ session_id: "loop-preview", episodes: 1 });
  await expect(page.locator("#studio-rollout-player")).toBeInViewport();
  await expect(page.locator("#studio-rollout-player canvas")).toHaveCount(1);
});
