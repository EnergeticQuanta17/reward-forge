import { expect, test } from "@playwright/test";

const saved = {
  session_id: "saved-mountaincar", environment_id: "MountainCar-v0", algorithm_name: "DQN",
  state: "completed", max_episodes: 2, duration_seconds: 4, episodes_completed: 2,
  metrics_snapshot: { episode_rewards: [-200, -150], episode_lengths: [200, 150] },
  artifacts: {
    run_id: "run-one", model_available: true, video_status: "saved",
    model_url: "/sessions/saved-mountaincar/runs/run-one/artifacts/model.zip",
    video_url: "/sessions/saved-mountaincar/runs/run-one/artifacts/demo.mp4",
    config_url: "/sessions/saved-mountaincar/runs/run-one/artifacts/config.json",
    metrics_url: "/sessions/saved-mountaincar/runs/run-one/artifacts/metrics.json",
  },
};

test("fresh dashboard session does not request a nonexistent saved run", async ({ page }) => {
  const requests: string[] = [];
  await page.route("**/sessions/*", route => {
    requests.push(route.request().url());
    return route.fulfill({ status: 404, json: { detail: "No training run exists yet" } });
  });
  await page.routeWebSocket("**/ws", ws => {
    ws.onMessage(message => {
      const request = JSON.parse(String(message));
      if (request.type === "initialize_session") ws.send(JSON.stringify({ type: "session_initialized", data: { session_id: request.data.session_id, success: true, session_exists: false, status: "inactive" } }));
    });
  });
  await page.goto("/dashboard");
  await expect(page.getByRole("heading", { name: "Set up your experiment" })).toBeVisible();
  await expect(page.getByText("Connected", { exact: true }).first()).toBeVisible();
  expect(requests).toEqual([]);
});

for (const width of [390, 1440]) {
  test(`saved results and video survive refresh and navigation at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.route("**/sessions/saved-mountaincar", route => route.fulfill({ json: saved }));
    await page.route("**/api/experiment-lineage*", route => route.fulfill({ json: { nodes: [], edges: [] } }));
    await page.goto("/dashboard?session_id=saved-mountaincar");
    await expect(page.getByRole("heading", { name: "Run results", exact: true })).toBeVisible();
    await expect(page.getByText("Trained model saved automatically.")).toBeVisible();
    await expect(page.getByLabel("Episode budget")).toHaveValue("2");
    await expect(page.getByRole("button", { name: "Choose environment, current MountainCar-v0" })).toBeVisible();
    await expect(page.getByRole("link", { name: "Download trained model" })).toHaveAttribute("href", /artifacts\/model.zip$/);
    await page.getByRole("button", { name: "Watch rollout", exact: true }).click();
    await expect(page.getByRole("region", { name: "Rollout viewer" }).locator("video")).toHaveAttribute("src", /artifacts\/demo.mp4$/);
    await page.reload();
    await expect(page.getByRole("heading", { name: "Run results", exact: true })).toBeVisible();
    await page.goto("/past-experiments/saved-mountaincar");
    await expect(page.getByLabel("Saved trained agent video")).toHaveAttribute("src", /artifacts\/demo.mp4$/);
    await page.getByRole("button", { name: "Open training result" }).click();
    await expect(page.getByRole("heading", { name: "Run results", exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Start new run", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Run results", exact: true })).toHaveCount(0);
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  });
}

test("pending recording becomes a saved video without starting another rollout", async ({ page }) => {
  let requests = 0;
  await page.route("**/sessions/saved-mountaincar", route => route.fulfill({ json: requests++ === 0 ? { ...saved, artifacts: { ...saved.artifacts, video_status: "pending", video_url: null } } : saved }));
  await page.goto("/dashboard?session_id=saved-mountaincar");
  await expect(page.getByRole("heading", { name: "Run results", exact: true })).toBeVisible();
  await expect(page.getByText("Demo video saved with this run.")).toBeVisible();
});

test("reconnect restores the saved current run without an explicit session URL", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("rl-playground-session-id", "saved-mountaincar"));
  await page.route("**/sessions/saved-mountaincar", route => route.fulfill({ json: saved }));
  await page.routeWebSocket("**/ws", ws => {
    ws.onMessage(message => {
      const request = JSON.parse(String(message));
      if (request.type === "initialize_session") {
        ws.send(JSON.stringify({ type: "session_initialized", data: { session_id: "saved-mountaincar", success: true, session_exists: true, status: "completed" } }));
      }
    });
  });
  await page.goto("/dashboard");
  await expect(page.getByText("Trained model saved automatically.")).toBeVisible();
  await page.reload();
  await expect(page.getByText("Demo video saved with this run.")).toBeVisible();
});
