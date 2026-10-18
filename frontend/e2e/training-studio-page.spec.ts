import { expect, test } from "@playwright/test";
import { initialStudioState, isCurrentRunEvent, reduceStudioEvent, selectRunSummary } from "../src/pages/training-studio/studio-state";

test("studio phase waits for backend acknowledgement and ignores duplicate completion", () => {
  const starting = reduceStudioEvent(initialStudioState, { type: "START_REQUESTED", sessionId: "run-1" });
  expect(starting.phase).toBe("starting");
  const running = reduceStudioEvent(starting, { type: "START_ACCEPTED", sessionId: "run-1" });
  expect(running.phase).toBe("training");
  const completed = reduceStudioEvent(running, { type: "COMPLETED", sessionId: "run-1" });
  expect(reduceStudioEvent(completed, { type: "COMPLETED", sessionId: "run-1" })).toBe(completed);
});

test("run summary uses only recorded rewards and counts episodes meeting the target", () => {
  expect(selectRunSummary([], null)).toMatchObject({ completedEpisodes: 0, latestReward: null, bestReward: null, recentAverage: null, targetMetEpisodes: null });
  expect(selectRunSummary([100, 195, 201, 194], 195)).toMatchObject({ completedEpisodes: 4, latestReward: 194, bestReward: 201, recentAverage: 172.5, targetMetEpisodes: 2 });
});

test("late telemetry and completion events from a prior session or run are rejected", () => {
  expect(isCurrentRunEvent("session-new", "run-new", { session_id: "session-old", run_id: "run-old" })).toBe(false);
  expect(isCurrentRunEvent("session-new", "run-new", { session_id: "session-new", run_id: "run-old" })).toBe(false);
  expect(isCurrentRunEvent("session-new", "run-new", { session_id: "session-new", run_id: "run-new" })).toBe(true);
});

for (const width of [390, 768, 1440]) {
  test(`ready setup fits a ${width}px viewport and does not claim live training video`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/dashboard");
    await expect(page.getByRole("heading", { name: "Set up your experiment" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Start training" })).toBeVisible();
    if (width === 390) {
      await expect.poll(async () => (await page.getByRole("button", { name: "Start training" }).boundingBox())?.y ?? Infinity).toBeLessThan(790);
    }
    await expect(page.getByLabel("Episode budget")).toHaveValue("100");
    await expect(page.getByLabel(/Success target/)).toHaveValue("");
    await expect(page.getByRole("region", { name: "Rollout viewer" })).toHaveCount(0);
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
  });
}

test("setup reports invalid episode budgets inline and accepts an explicit zero reward target", async ({ page }) => {
  await page.goto("/dashboard");
  await page.getByLabel("Episode budget").fill("10001");
  await expect(page.getByText("Enter a whole number from 1 to 10,000 episodes.")).toBeVisible();
  await page.getByLabel("Episode budget").fill("5");
  await page.getByLabel(/Success target/).fill("0");
  await expect(page.getByLabel(/Success target/)).toHaveValue("0");
  await expect(page.getByText("Enter a whole number from 1 to 10,000 episodes.")).toHaveCount(0);
});
