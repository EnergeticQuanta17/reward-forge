import { expect, test } from "@playwright/test";

const routes = [
  ["/", /RL research, finally in one place/i, false],
  ["/overview", /^Projects$/i, false],
  ["/experiments", /^Experiments$/i, false],
  ["/research-workspace-preview", /CartPole target-network ablation/i, false],
  ["/experiments/lineage", /Experiment Lineage/i, false],
  ["/dashboard", /Training Studio/i, false],
  ["/environments", /Choose an environment/i, false],
  ["/algorithms", /Choose a learning algorithm/i, false],
  ["/reward-policy", /Reward design/i, false],
  ["/environment-customization", /Customize an environment/i, false],
  ["/experiment-queue", /Experiment queue/i, false],
  ["/past-experiments", /Past experiments/i, false],
  ["/past-experiments/missing-session", /Experiment not found/i, true],
  ["/custom-algorithm-upload", /Add a local algorithm/i, false],
  ["/hyperparameter-optimization", /Hyperparameter search|Optimization complete/i, false],
  ["/playground", /Agent playground/i, false],
  ["/playground/sandbox/local-agent", /Robustness sandbox/i, false],
  ["/explainable-rl", /Decision trace|Explainability unavailable/i, false],
  ["/missing-route", /Workspace not found/i, false],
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
      !/WebSocket connection to.*failed/i.test(message) &&
      !/\[WebSocket.*Error occurred/i.test(message)
    );
    expect(unexpectedErrors).toEqual([]);
  });
}

test("mobile navigation exposes the complete workspace", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/overview");

  await page.getByRole("button", { name: "Toggle Sidebar" }).first().click();
  await expect(page.getByRole("link", { name: "Environments" })).toBeVisible();
  await expect(page.getByRole("link", { name: /Experiments.*Define a hypothesis/i })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
});

test("collapsed desktop sidebar centers its logo and navigation icons", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/overview");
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
  await page.goto("/overview");

  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);

  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
});
