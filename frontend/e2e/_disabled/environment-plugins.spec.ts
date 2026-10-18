import { expect, test } from "@playwright/test";

test.describe("Environment Plugin System ('Paste & Play') E2E Tests", () => {
  test.beforeEach(async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
  });

  test("Starter templates load and plugin can be compiled and loaded into Studio", async ({ page }) => {
    const mockTemplates = [
      {
        id: "template_gridworld",
        name: "Custom GridWorld",
        category: "Navigation",
        description: "5x5 discrete navigation arena with obstacles.",
        action_space: "Discrete(4)",
        observation_space: "Box(2,)",
        code: `import gymnasium as gym\nfrom gymnasium import spaces\nimport numpy as np\n\nclass CustomGridWorldEnv(gym.Env):\n    def __init__(self):\n        super().__init__()\n        self.action_space = spaces.Discrete(4)\n        self.observation_space = spaces.Box(0, 4, shape=(2,), dtype=np.float32)\n    def reset(self, seed=None, options=None):\n        return np.array([0.0, 0.0], dtype=np.float32), {}\n    def step(self, action):\n        return np.array([1.0, 1.0], dtype=np.float32), 1.0, False, False, {}\n`,
      },
    ];

    const mockPluginResponse = {
      success: true,
      message: "Successfully validated and registered plugin",
      plugin: {
        id: "CustomGridWorld-v0",
        name: "Custom GridWorld Arena",
        category: "Custom Plugins",
        class_name: "CustomGridWorldEnv",
        description: "Custom plugin environment with Discrete(4) action space and Box(shape=(2,)) observation space.",
        action_space: "Discrete(4)",
        action_space_type: "discrete",
        observation_space: "Box(shape=(2,))",
        observation_space_type: "box",
        max_episode_steps: 100,
        compatible_algorithms: ["DQN", "PPO", "A2C"],
        filename: "CustomGridWorld-v0.py",
        validation_metrics: {
          dry_run_steps: 5,
          latency_ms: 1.45,
          obs_shape: [2],
          render_mode_rgb: true,
        },
      },
    };

    // Intercept template and plugin APIs
    await page.route(/.*\/backend\/environments\/templates.*/, async (route) => {
      await route.fulfill({
        status: 200,
        headers: { "Access-Control-Allow-Origin": "*", "Content-Type": "application/json" },
        body: JSON.stringify({ templates: mockTemplates }),
      });
    });

    await page.route(/.*\/backend\/environments\/plugin.*/, async (route) => {
      await route.fulfill({
        status: 200,
        headers: { "Access-Control-Allow-Origin": "*", "Content-Type": "application/json" },
        body: JSON.stringify(mockPluginResponse),
      });
    });

    // 1. Visit Environment Customization page
    await page.goto("/environment-customization", { waitUntil: "domcontentloaded" });

    // Verify page title and editor
    await expect(page.getByRole("heading", { name: "Customize an environment" })).toBeVisible();
    await expect(page.getByText("Interactive Environment Plugin Editor")).toBeVisible();

    // Verify starter preset button
    await expect(page.getByRole("button", { name: /Custom GridWorld/i }).first()).toBeVisible();

    // Click Compile & Dry-Run
    const compileBtn = page.getByRole("button", { name: /Compile & Dry-Run/i }).first();
    await expect(compileBtn).toBeVisible();
    await compileBtn.click();

    // Verify verification metrics card is displayed
    await expect(page.getByText("Verified & Registered Dynamically")).toBeVisible();
    await expect(page.getByText("Discrete(4)").first()).toBeVisible();
    await expect(page.getByText("Box(shape=(2,))").first()).toBeVisible();

    // Click Load into Training Studio
    const loadBtn = page.getByRole("button", { name: /Load into Training Studio/i }).first();
    await expect(loadBtn).toBeVisible();
    await loadBtn.click();

    // Should navigate to dashboard
    await expect(page).toHaveURL(/\/dashboard$/);
    await expect(page.getByRole("heading", { name: "Training Studio" })).toBeVisible();
  });

  test("Dashboard has one-click Paste Env modal trigger", async ({ page }) => {
    await page.route(/.*\/backend\/environments\/templates.*/, async (route) => {
      await route.fulfill({
        status: 200,
        headers: { "Access-Control-Allow-Origin": "*", "Content-Type": "application/json" },
        body: JSON.stringify({ templates: [] }),
      });
    });

    await page.goto("/dashboard", { waitUntil: "domcontentloaded" });

    // Paste Env stays available among secondary tools.
    await page.locator("summary").filter({ hasText: "Tools and advanced settings" }).click();
    const pasteEnvBtn = page.getByRole("button", { name: /Paste Env/i }).first();
    await expect(pasteEnvBtn).toBeVisible();
    await pasteEnvBtn.click();

    // Dialog should open
    await expect(page.getByRole("heading", { name: "Paste & Play Environment Plugin" })).toBeVisible();
  });
});
