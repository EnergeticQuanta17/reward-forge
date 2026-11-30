import { expect, test } from "@playwright/test";

// Uses the live dev backend catalog (mujoco_gpu category). UI-only: never starts GPU training.
const SHOT_DIR = process.env.GPU_ENV_SHOT_DIR;
const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

// Needs the backend env catalog; skip (not fail) when no backend is running, e.g. in CI.
test.beforeAll(async ({ request }) => {
  const up = await request
    .get(`${BACKEND_URL}/environments`, { timeout: 3000 })
    .then((r) => r.ok())
    .catch(() => false);
  test.skip(!up, `backend not reachable at ${BACKEND_URL}; start it (make dev-backend) to run these`);
});

test.describe("GPU (MJX) environments", () => {
  test("env picker shows the GPU group with badge, suites, VRAM and honest wall-clock", async ({ page }) => {
    await page.goto("/environments");
    await page.getByRole("tab", { name: /GPU · MJX/ }).click();
    const picker = page.getByTestId("gpu-env-picker");
    await expect(picker).toBeVisible();
    await expect(picker.getByText("GPU · MJX").first()).toBeVisible();
    await expect(picker.getByRole("button", { name: /Brax classics/ })).toBeVisible();
    await expect(picker.getByRole("button", { name: /Playground locomotion/ })).toBeVisible();
    await expect(picker.getByRole("button", { name: /dm_control/ })).toBeVisible();

    const hopper = page.getByTestId("gpu-env-Brax-Hopper");
    await expect(hopper).toContainText("VRAM");
    await expect(hopper).toContainText("PPO only");

    await picker.getByRole("button", { name: /Playground locomotion/ }).click();
    await expect(page.getByTestId("gpu-env-Brax-Hopper")).toHaveCount(0);
    await expect(picker.locator("text=not benchmarked").first()).toBeVisible();
    if (SHOT_DIR) await page.screenshot({ path: `${SHOT_DIR}/env-picker-gpu.png`, fullPage: true });
  });

  test("selecting a GPU env switches the algorithm to PPO", async ({ page }) => {
    await page.goto("/environments");
    await page.getByRole("tab", { name: /GPU · MJX/ }).click();
    await page.getByTestId("gpu-env-Brax-Hopper").getByRole("button", { name: "Select" }).click();
    await expect(page).toHaveURL(/dashboard/);
    await expect(page.getByTestId("mjx-live-stats")).toContainText("mjx");
    await page.goto("/algorithms");
    await expect(page.getByText("Selected · PPO")).toBeVisible();
  });

  test("forge composer lists GPU envs as forge-ready", async ({ page }) => {
    await page.goto("/forge");
    await page.getByText("GPU environments").first().click();
    const picker = page.getByTestId("gpu-env-picker");
    await expect(picker).toBeVisible();
    // all 60 GPU envs have named-state schemas (64c05f3), so none should be blocked
    await expect(picker.getByText(/Not available for Reward Forge/)).toHaveCount(0);
    await expect(page.getByTestId("gpu-env-Brax-Hopper").getByRole("button", { name: "Select" })).toBeVisible();
    if (SHOT_DIR) await page.screenshot({ path: `${SHOT_DIR}/forge-gpu-envs.png`, fullPage: true });
  });
});
