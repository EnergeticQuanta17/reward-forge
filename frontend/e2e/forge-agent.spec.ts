import { expect, test } from "@playwright/test";

test.describe("Reward Forge Agent Bridge E2E (route-mocked)", () => {
  test("engine picker -> setup dialog -> waiting card -> claimed transition", async ({ page }) => {
    // 1. Mock capabilities with agent connected
    await page.route("**/api/forge/capabilities", async (route) => {
      await route.fulfill({
        json: {
          provider: "agent",
          model: "claude-code 2.1.0",
          provider_ready: true,
          supported_envs: { "CartPole-v1": "PPO" },
          supported_environments: ["CartPole-v1"],
          presets: {
            quick: { candidates: 2, generations: 1, eval_episodes: 2, validation_seeds: 1 },
          },
          engines: {
            agent: { connected: true, client: "claude-code 2.1.0" },
            anthropic: { ready: false },
            fake: { ready: true },
          },
        },
      });
    });

    await page.route("**/api/forge", async (route) => {
      if (route.request().method() === "GET") {
        await route.fulfill({ json: [] });
      } else {
        await route.fulfill({ status: 200, json: [] });
      }
    });

    const currentStatus = "drafting";
    let taskStatus = "pending";

    await page.route("**/api/forge/draft", async (route) => {
      await route.fulfill({
        status: 200,
        json: {
          id: "forge_agent_playwright",
          goal: "Keep CartPole balanced in center",
          environment_id: "CartPole-v1",
          preset: "quick",
          status: "drafting",
          engine: "agent",
          llm_provider: "mcp-agent",
          llm_model: "claude-code 2.1.0",
          current_generation: 0,
          total_generations: 1,
          candidates: [],
          reflections: {},
          created_at: new Date().toISOString(),
        },
      });
    });

    await page.route("**/api/agent/tasks*", async (route) => {
      await route.fulfill({
        json: [
          {
            id: "task_playwright_contract",
            forge_id: "forge_agent_playwright",
            kind: "contract",
            status: taskStatus,
            system_prompt: "Design contract",
            user_prompt: "CartPole",
            json_schema: "{}",
            image_paths: [],
            attempts: 0,
            created_at: new Date().toISOString(),
            claimed_by: taskStatus === "claimed" ? "claude-code 2.1.0" : null,
          },
        ],
      });
    });

    await page.route("**/api/forge/forge_agent_playwright", async (route) => {
      await route.fulfill({
        json: {
          id: "forge_agent_playwright",
          goal: "Keep CartPole balanced in center",
          environment_id: "CartPole-v1",
          preset: "quick",
          status: currentStatus,
          engine: "agent",
          llm_provider: "mcp-agent",
          llm_model: "claude-code 2.1.0",
          current_generation: 0,
          total_generations: 1,
          contract:
            currentStatus === "drafting"
              ? null
              : {
                  interpretation: "Keep CartPole balanced",
                  fitness: {
                    description: "Duration",
                    per_step_expression: "1.0",
                    aggregate: "sum",
                    direction: "maximize",
                  },
                  ambiguities: [],
                  candidates: [
                    {
                      label: "Candidate 1",
                      strategy: "Balanced",
                      base_reward_mode: "replace",
                      terms: [{ name: "upright", expression: "1.0 - abs(obs[2])", weight: 1.0 }],
                    },
                  ],
                },
          candidates: [],
          reflections: {},
          created_at: new Date().toISOString(),
        },
      });
    });

    // Navigate to Forge Home
    await page.goto("/forge");

    // Engine picker lives under Advanced options
    await page.getByText("Advanced options").click();
    await expect(page.getByText("Reward Designer Engine")).toBeVisible();
    await expect(page.getByText("Your AI Agent (MCP)")).toBeVisible();
    await expect(page.getByText("Connected · claude-code 2.1.0")).toBeVisible();
    await expect(page.getByText("Anthropic API Key")).toBeVisible();
    // The offline fixture engine is not offered in the UI.
    await expect(page.getByText("Offline Demo")).toHaveCount(0);

    // Verify Topbar agent pill
    await expect(page.getByText("Agent: claude-code 2.1.0")).toBeVisible();

    // Click "Set up" link to open dialog
    await page.getByRole("button", { name: "Set up", exact: true }).click();
    await expect(page.getByText("Connect Your AI Agent via MCP")).toBeVisible();
    await expect(page.getByText("claude mcp add rl-studio")).toBeVisible();

    // Close dialog
    await page.keyboard.press("Escape");

    // Enter goal and draft
    await page.locator("#forge-goal").fill("Keep CartPole balanced in center");
    await page.getByRole("button", { name: /draft reward functions|start forging/i }).click();

    // Verify navigation to contract view in drafting status
    await page.waitForURL("**/forge/forge_agent_playwright");

    // Verify "Waiting for your agent to design reward functions…" card
    await expect(page.getByText(/Waiting for your agent to design reward functions/i)).toBeVisible();
    await expect(page.getByText(/Work on RL Studio forge forge_agent_playwright/i)).toBeVisible();
    await expect(page.getByText(/Elapsed:/i)).toBeVisible();

    // Simulate agent claiming the task
    taskStatus = "claimed";
    // Trigger task refetch
    await page.evaluate(() => window.dispatchEvent(new Event("focus")));
    await expect(page.getByText(/claude-code 2.1.0 is working on it/i)).toBeVisible();
  });
});
