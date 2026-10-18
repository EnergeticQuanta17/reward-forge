import { expect, test } from "@playwright/test";

const humanoid = {
  id: "pol_humanoid", name: "First strides", task_summary: "Learn forward motion while keeping a humanoid upright.",
  environment: { id: "Humanoid-v5" }, algorithm: { id: "PPO" }, verification_status: "reference",
  latest_revision: {
    version: 1, evidence_provenance: "local_training_evaluation",
    evaluation: { estimate: 450, threshold: 1250, gate_decision: "failed", completed_seeds: 5, planned_seeds: 5 },
    preview: { replay_url: "/videos/real-humanoid.mp4", thumbnail_url: "/videos/real-humanoid.jpg" },
  },
};

test("humanoid gallery leads with playable rollouts and keeps CartPole in baselines", async ({ page }) => {
  await page.route("**/api/policies?*", route => {
    const family = new URL(route.request().url()).searchParams.get("family");
    return route.fulfill({ json: { policies: family === "humanoid" ? [humanoid] : [{ ...humanoid, id: "pol_cartpole", name: "CartPole baseline", environment: { id: "CartPole-v1" } }], total: 1 } });
  });
  await page.route("**/api/policy-candidates?*", route => route.fulfill({ json: { candidates: [], total: 0 } }));
  await page.goto("/policies");
  await expect(page.getByRole("button", { name: "Humanoid skills", exact: true })).toHaveAttribute("aria-pressed", "true");
  const card = page.locator(".policy-registry-row").first();
  await expect(card.getByRole("heading", { name: "First strides" })).toBeVisible();
  await expect(card.getByText("Early checkpoint", { exact: true })).toBeVisible();
  await expect(card.locator("video")).toHaveAttribute("src", /real-humanoid.mp4$/);
  await expect(card.locator("video")).not.toHaveAttribute("controls");
  await expect(card.locator("video")).toHaveAttribute("autoplay", "");
  await expect(card.locator("video")).toHaveAttribute("loop", "");
  await expect(card.locator("video")).toHaveJSProperty("muted", true);
  await expect(page.getByRole("heading", { name: "CartPole baseline" })).toHaveCount(0);
  const proportions = await card.evaluate(element => {
    const media = element.querySelector(".policy-registry-row__media")!;
    return media.getBoundingClientRect().height / element.getBoundingClientRect().height;
  });
  expect(proportions).toBeGreaterThan(0.7);
  await page.getByRole("button", { name: "Baselines", exact: true }).click();
  await expect(page.getByRole("heading", { name: "CartPole baseline" })).toBeVisible();
});

test("planned humanoid applications expose requirements without pretending to be trained", async ({ page }) => {
  await page.route("**/api/policies?*", route => route.fulfill({ json: { policies: [], total: 0 } }));
  await page.route("**/api/policy-candidates?*", route => route.fulfill({ json: { candidates: [], total: 0 } }));
  await page.goto("/policies");
  await page.getByRole("button", { name: "Planned skills", exact: true }).click();
  await page.getByRole("button", { name: "Explore Carry a box" }).click();
  await expect(page.getByRole("heading", { name: "Carry a box", exact: true })).toBeVisible();
  await expect(page.getByText("No trained checkpoint or rollout is available for this skill.")).toBeVisible();
  await expect(page.getByText("Grasp contacts, object dynamics, and a whole-body humanoid model.")).toBeVisible();
  await expect(page.getByRole("link", { name: "Download bundle" })).toHaveCount(0);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
});
