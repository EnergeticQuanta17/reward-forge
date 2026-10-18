import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("rl-studio-theme", "light"));
});

test("graph uses the shared shell and wheel scroll never changes graph zoom", async ({ page }) => {
  await page.setViewportSize({ width: 1487, height: 1058 });
  await page.goto("/dashboard?setup=graph");
  await expect(page.getByRole("heading", { name: "Training Studio", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Classic", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "RL Loop", exact: true })).toBeVisible();
  await expect(page.locator('[data-sidebar="sidebar"]')).toBeVisible();
  await expect(page.locator("html")).toHaveClass(/light/);
  const viewport = page.locator(".cycle-canvas .react-flow__viewport");
  await page.waitForTimeout(500);
  const transform = await viewport.getAttribute("style");
  const canvas = await page.locator(".cycle-canvas").boundingBox();
  await page.mouse.move(canvas!.x + canvas!.width / 2, canvas!.y + canvas!.height / 2);
  const before = await page.evaluate(() => scrollY);
  await page.mouse.wheel(0, 500);
  await expect.poll(() => page.evaluate(() => scrollY)).toBeGreaterThan(before);
  await expect(viewport).toHaveAttribute("style", transform!);
  await page.mouse.wheel(0, -500);
  await expect(viewport).toHaveAttribute("style", transform!);
  await page.getByRole("button", { name: /zoom in/i }).click();
  await expect(viewport).not.toHaveAttribute("style", transform!);
});

for (const width of [390, 768, 1487]) {
  test(`capture integrated light graph at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1058 });
    await page.goto("/dashboard?setup=graph");
    await expect(page.getByRole("heading", { name: "Build the learning loop" })).toBeVisible();
    await page.waitForTimeout(500);
    await page.screenshot({ path: `../output/loop-light-${width}-compact.png`, fullPage: true });
    await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
    await page.waitForTimeout(500);
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
    await page.screenshot({ path: `../output/loop-light-${width}-expanded.png`, fullPage: true });
    await page.getByRole("button", { name: "Classic", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Set up your experiment", exact: true })).toBeVisible();
    await page.screenshot({ path: `../output/loop-light-${width}-classic.png`, fullPage: true });
  });
}

test("capture neighbouring pages in the same light theme", async ({ page }) => {
  await page.setViewportSize({ width: 1487, height: 1058 });
  for (const [route, name] of [["/overview", "overview"], ["/experiment-queue", "runs"], ["/environments", "environments"]]) {
    await page.goto(route);
    await page.waitForTimeout(500);
    await page.screenshot({ path: `../output/loop-light-neighbour-${name}.png`, fullPage: true });
  }
});
