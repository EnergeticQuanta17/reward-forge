import { expect, test } from "@playwright/test";
import { showcaseFixture } from "./fixtures/forge/fixtures";

test.describe("Showcase Replay Offline Flow", () => {
  test("showcase loads and replays from static fixtures with backend completely unavailable", async ({
    page,
  }) => {
    // Simulate backend being completely unreachable
    await page.route("**/api/**", async (route) => {
      await route.abort("connectionrefused");
    });

    // Intercept showcase report.json so tests use test fixture, not public bundles (I1)
    await page.route("**/showcase/*/report.json", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(showcaseFixture),
      });
    });

    const browserErrors: string[] = [];
    page.on("pageerror", (err) => browserErrors.push(err.message));

    // 1. Visit Landing Page
    await page.goto("/");
    await expect(page.getByRole("heading", { name: /Describe a behavior/i })).toBeVisible();

    // Verify the hero before/after card is rendered from the bundle
    await expect(page.getByText(/Recorded run · Hopper-v4/i)).toBeVisible();
    await expect(page.getByText(/Jump as high as possible/i).first()).toBeVisible();

    // 2. Visit Full Showcase Page
    await page.goto("/showcase/hopper-high-jump");
    await expect(page.getByText(/Jump as high as possible/i).first()).toBeVisible();
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(/Jump as high as possible/i);
    await expect(page.getByText(/Hopper-v4/i).first()).toBeVisible();

    // Verify step controls
    await expect(page.getByRole("button", { name: "Play walkthrough" })).toBeVisible();
    await expect(page.getByText(/Step 1 of/i)).toBeVisible();

    // 3. Jump to the winner step
    await page.getByRole("button", { name: /Winner/ }).click();
    await expect(page.getByRole("heading", { name: /^Winner/ })).toBeVisible();
    await expect(page.getByText(/Scored 1\.42 with the Forge reward and 0\.91 with the built-in reward/i).first()).toBeVisible();
    await expect(page.getByText(/Reward terms/i)).toBeVisible();
    await expect(page.getByText("Show the maths")).toBeVisible();
    // No baseline/winner recording in the fixture bundle: honest empty state
    await expect(page.getByText("No recording").first()).toBeVisible();

    // 4. Rewards tried renders real candidates and markdown (no raw **)
    await page.getByRole("button", { name: /Rewards tried/ }).first().click();
    await expect(page.getByRole("heading", { name: /Rewards tried/ })).toBeVisible();
    await expect(page.getByText("velocity_reward", { exact: true })).toBeVisible();
    await expect(page.getByText("torque_burst").first()).toBeVisible();
    await expect(page.getByText(/force_cheating/)).toBeVisible();
    await expect(page.locator("strong", { hasText: "hacking" })).toBeVisible();
    await expect(page.getByText("**")).toHaveCount(0);

    // Verify no unhandled page crash errors occurred
    expect(browserErrors).toEqual([]);
  });
});
