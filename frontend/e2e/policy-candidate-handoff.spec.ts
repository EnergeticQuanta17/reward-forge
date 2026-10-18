import { expect, test } from "@playwright/test";

const candidate = {
  id: "cand_run_42",
  status: "eligible",
  checkpoint_id: "ckpt_run_42",
  checkpoint_digest: "sha256-example",
  run_id: "run_42",
  environment: { id: "CartPole-v1", revision: "gymnasium-1.2.0" },
  algorithm: { id: "DQN", revision: "sb3-2.7.0" },
  evaluation: {
    gate_decision: "passed",
    primary_metric: "mean_episode_return",
    estimate: 205,
    confidence_interval: { lower: 198, upper: 212, level: 0.95 },
    threshold: 195,
    planned_seeds: 5,
    completed_seeds: 5,
    protocol_revision: "cartpole-deterministic-v1",
    evaluated_at: "2026-09-30T10:00:00Z",
    episodes: [
      { seed: 11, return: 210, success: true },
      { seed: 23, return: 200, success: true },
    ],
  },
};

test("Training Studio candidate link opens server evidence and registers that candidate", async ({ page }) => {
  await page.route("**/api/policies?*", (route) => route.fulfill({ json: { policies: [] } }));
  await page.route("**/api/policy-candidates/cand_run_42", (route) => route.fulfill({ json: candidate }));
  await page.route("**/api/policies/promote", async (route) => {
    expect(route.request().postDataJSON()).toMatchObject({ candidate_id: candidate.id });
    await route.fulfill({ status: 201, json: {
      id: "pol_run_42", name: "CartPole run 42", slug: "cartpole-run-42",
      task_summary: "CartPole training run evaluated across five seeds.",
      visibility: "private", verification_status: "verified",
      environment: candidate.environment, algorithm: candidate.algorithm,
      latest_revision: {
        version: 1,
        model: { format: "stable-baselines3-zip" },
        evaluation: candidate.evaluation,
      },
    } });
  });

  await page.goto("/policies?candidate=cand_run_42");
  await expect(page.getByRole("heading", { name: "Review policy candidate" })).toBeVisible();
  await expect.poll(async () => (await page.getByRole("heading", { name: "Review policy candidate" }).boundingBox())?.y ?? Infinity).toBeLessThan(450);
  await expect(page.getByText("run_42", { exact: true })).toBeVisible();
  await expect(page.getByText("5 / 5 seeds")).toBeVisible();
  await page.getByRole("button", { name: "Register policy" }).click();
  await expect(page.getByRole("link", { name: "Open registered policy" })).toHaveAttribute("href", "/policies/pol_run_42");
});

test("failed candidate stays inspectable without a register action", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/policies?*", (route) => route.fulfill({ json: { policies: [] } }));
  await page.route("**/api/policy-candidates/cand_run_42", (route) => route.fulfill({ json: {
    ...candidate, status: "failed", evaluation: { ...candidate.evaluation, gate_decision: "failed", estimate: 45 },
  } }));
  await page.goto("/policies?candidate=cand_run_42");
  await expect(page.getByRole("heading", { name: "Review policy candidate" })).toBeVisible();
  await expect.poll(async () => (await page.getByRole("heading", { name: "Review policy candidate" }).boundingBox())?.y ?? Infinity).toBeLessThan(350);
  await expect(page.getByText(/did not meet the declared gate/i)).toBeVisible();
  await expect(page.getByRole("heading", { name: "Episode evidence" })).toBeVisible();
  await expect(page.getByText("Seed 11")).toBeVisible();
  await expect(page.getByRole("button", { name: "Register policy" })).toHaveCount(0);
});
