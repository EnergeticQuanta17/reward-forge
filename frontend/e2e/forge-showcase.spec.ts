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

    // Verify embedded compact showcase player is rendered
    await expect(page.getByText(/Recorded run · Hopper-v4/i)).toBeVisible();
    await expect(page.getByText(/Jump as high as possible/i).first()).toBeVisible();

    // 2. Visit Full Showcase Page
    await page.goto("/showcase/hopper-high-jump");
    await expect(page.getByText(/Recorded Showcase: Jump as high as possible/i)).toBeVisible();
    await expect(page.getByText(/Hopper-v4/i).first()).toBeVisible();

    // Verify playback scrubber controls
    await expect(page.getByRole("button", { name: /Pause|Play/i }).first()).toBeVisible();
    await expect(page.getByText(/Phase:/i)).toBeVisible();

    // 3. Jump to final report phase
    const slider = page.getByRole("slider").first();
    await slider.focus();
    await slider.press("End");
    await expect(page.getByText(/Multi-Seed Statistical Validation/i)).toBeVisible();
    await expect(page.getByText(/Forge reward beat the default reward on max height/i)).toBeVisible();
    await expect(page.getByText(/Discovered Reward Terms/i)).toBeVisible();

    // Verify no unhandled page crash errors occurred
    expect(browserErrors).toEqual([]);
  });
});
