import { expect, test } from "@playwright/test";

const routes = [
  ["/", /Describe a behavior/i, false],
  ["/forge", /Reward Forge/i, false],
  ["/experiments", /^Experiments$/i, false],
  ["/policies", /Policy Library/i, false],
  ["/lab", /^Lab$/i, false],
  ["/dashboard", /Training Studio/i, false],
  ["/environments", /Choose an environment/i, false],
  ["/algorithms", /Choose a learning algorithm/i, false],
  ["/reward-policy", /Reward design/i, false],
  ["/overview", /Projects|Experiments/i, false],
  ["/experiments/lineage", /Experiment Lineage|Lineage/i, false],
  ["/experiment-queue", /Experiment queue|Runs/i, false],
  ["/past-experiments", /Past experiments|Compare/i, false],
  ["/past-experiments/missing-session", /Experiment not found/i, true],
  ["/explainable-rl", /Decision trace|Explainability unavailable/i, false],
  ["/missing-route", /This page does not exist/i, false],
] as const;

for (const [path, heading, allowsMissingResource] of routes) {
  test(`${path} renders the studio surface without browser errors`, async ({ page }) => {
    const browserErrors: string[] = [];
    page.on("console", (message) => {
      if (message.type() === "error") browserErrors.push(message.text());
    });
    page.on("pageerror", (error) => browserErrors.push(error.message));

    await page.goto(path);
    await expect(page.getByRole("heading", { name: heading }).first()).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
    const unexpectedErrors = browserErrors.filter((message) =>
      !(allowsMissingResource && /Failed to load resource.*404 \(Not Found\)/i.test(message)) &&
      !/Failed to load resource.*(ERR_CONNECTION_REFUSED|ERR_CONNECTION_TIMED_OUT|ERR_CONNECTION_RESET)/i.test(message) &&
      !/Failed to load resource: the server responded with a status of (?:500|502|503|504)/i.test(message) &&
      !/WebSocket connection to.*failed/i.test(message) &&
      !/\[WebSocket.*Error occurred/i.test(message)
    );
    expect(unexpectedErrors).toEqual([]);
  });
}

test("mobile navigation exposes the complete workspace", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/forge");

  await page.getByRole("button", { name: "Toggle Sidebar" }).first().click();
  const nav = page.locator('[data-sidebar="menu"]');
  await expect(nav.getByRole("link", { name: /Live Studio/i })).toBeVisible();
  // Internal tools live under a collapsed "Advanced" group.
  await page.getByRole("button", { name: /Advanced/ }).click();
  await expect(nav.getByRole("link", { name: /Experiments/i })).toBeVisible();
  await expect(nav.getByRole("link", { name: /Policies/i })).toBeVisible();
  await expect(nav.getByRole("link", { name: /Lab/i })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
});

test("collapsed desktop sidebar centers its logo and navigation icons", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/forge");
  await page.getByRole("button", { name: "Toggle Sidebar" }).last().click();

  const collapsed = page.locator('[data-state="collapsed"][data-collapsible="icon"]');
  await expect(collapsed).toBeVisible();
  await expect.poll(() => page.evaluate(() => {
    const sidebar = document.querySelector<HTMLElement>('[data-sidebar="sidebar"]');
    const icons = document.querySelectorAll<HTMLElement>('[data-sidebar="header"] a > span:first-child, [data-sidebar="menu-button"] svg');
    if (!sidebar || icons.length === 0) return Infinity;
    const rail = sidebar.getBoundingClientRect();
    const center = rail.left + rail.width / 2;
    return Math.max(...Array.from(icons, (icon) => {
      const rect = icon.getBoundingClientRect();
      return Math.abs(rect.left + rect.width / 2 - center);
    }));
  })).toBeLessThanOrEqual(1);
});

test("theme control supports dark mode and returns to light", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("rl-studio-theme", "light"));
  await page.goto("/forge");

  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);

  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
});
