import { expect, test } from "@playwright/test";

test.describe("CartPole RL Studio & Explainability E2E Tests", () => {
  test.beforeEach(async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
  });

  test("Experiments nav link is reachable from all subpages and leads to the experiments hub", async ({ page }) => {
    const subpages = [
      "/dashboard",
      "/environments",
      "/algorithms",
      "/reward-policy",
      "/lab",
    ];

    for (const subpage of subpages) {
      await page.goto(subpage, { waitUntil: "domcontentloaded" });
      const experimentsLink = page.getByRole("link", { name: /^Experiments/ }).first();
      await expect(experimentsLink).toBeVisible();
      await expect(experimentsLink).toHaveAttribute("href", "/experiments");
    }
  });

  test("Past Experiments allows renaming and deleting with confirmation dialog", async ({ page }) => {
    const mockSessions = [
      {
        session_id: "cartpole-test-session-001",
        name: "Initial CartPole Run",
        environment_id: "CartPole-v1",
        algorithm_name: "DQN",
        status: "completed",
        created_at: new Date().toISOString(),
        completed_at: new Date().toISOString(),
        total_episodes: 100,
        best_reward: 195.0,
        average_reward: 140.5,
        total_time: 45.2,
        metrics: {
          episode_rewards: [10, 50, 120, 195],
          losses: [0.5, 0.3, 0.1, 0.05],
        },
      },
    ];

    await page.route("**/sessions**", async (route) => {
      const request = route.request();
      if (request.method() === "GET") {
        await route.fulfill({
          status: 200,
          headers: { "Access-Control-Allow-Origin": "*", "Content-Type": "application/json" },
          body: JSON.stringify({ sessions: mockSessions, total: mockSessions.length }),
        });
      } else if (request.method() === "PATCH" || request.method() === "DELETE") {
        await route.fulfill({
          status: 200,
          headers: { "Access-Control-Allow-Origin": "*", "Content-Type": "application/json" },
          body: JSON.stringify({ success: true }),
        });
      } else {
        await route.continue();
      }
    });

    await page.goto("/past-experiments", { waitUntil: "domcontentloaded" });

    // Verify experiment is listed
    await expect(page.getByText("Initial CartPole Run")).toBeVisible();
    await expect(page.getByText("CartPole-v1").first()).toBeVisible();

    // 1. Rename Test
    const renameBtn = page.getByRole("button", { name: /Rename/i }).first();
    await expect(renameBtn).toBeVisible();
    await renameBtn.click();

    // Dialog should open
    await expect(page.getByRole("heading", { name: "Rename Experiment" })).toBeVisible();
    const nameInput = page.getByPlaceholder("e.g. DQN CartPole Baseline v2");
    await nameInput.fill("Renamed CartPole Champion");
    const saveRenameBtn = page.getByRole("button", { name: "Save Name" });
    await saveRenameBtn.click();
    await expect(page.getByRole("heading", { name: "Rename Experiment" })).toBeHidden();

    // 2. Delete Confirmation Dialog Test
    const deleteBtn = page.getByRole("button", { name: /Delete/i }).first();
    await expect(deleteBtn).toBeVisible();
    await deleteBtn.click();

    // Confirm dialog should open
    await expect(page.getByRole("heading", { name: /Delete Experiment/i })).toBeVisible();
    await expect(page.getByText(/Are you sure you want to permanently delete/i)).toBeVisible();

    // Cancel first
    await page.getByRole("button", { name: "Cancel" }).click();
    await expect(page.getByRole("heading", { name: /Delete Experiment/i })).toBeHidden();

    // Open and Confirm Delete
    await deleteBtn.click();
    const confirmDeleteBtn = page.getByRole("button", { name: "Delete Experiment" }).last();
    await confirmDeleteBtn.click();
    await expect(page.getByRole("heading", { name: /Delete Experiment/i })).toBeHidden();
  });

  test("CartPole Training Studio dashboard buttons & controls operate cleanly", async ({ page }) => {
    await page.route("**/environments**", async (route) => {
      await route.fulfill({
        status: 200,
        headers: { "Access-Control-Allow-Origin": "*", "Content-Type": "application/json" },
        body: JSON.stringify({
          categories: {
            classic_control: {
              name: "Classic Control",
              environments: [{ id: "CartPole-v1", name: "CartPole", difficulty: "Easy" }],
            },
          },
        }),
      });
    });

    await page.goto("/dashboard", { waitUntil: "domcontentloaded" });

    // Verify Title
    await expect(page.getByRole("heading", { name: "Training Studio" })).toBeVisible();

    // Verify Training Control Bar Buttons
    const startTrainingBtn = page.getByRole("button", { name: /Start Training/i }).first();
    await expect(startTrainingBtn).toBeVisible();

    // Verify Settings modal trigger
    const settingsBtn = page.getByRole("button", { name: /Settings/i }).first();
    await expect(settingsBtn).toBeVisible();
    await settingsBtn.click();
    await expect(page.getByRole("heading", { name: "Training Settings" })).toBeVisible();

    // Close settings modal
    await page.keyboard.press("Escape");

    // Verify Training Workspace subpanels
    await expect(page.getByRole("tab", { name: /Recorded metrics/i })).toBeVisible();
    await expect(page.getByRole("tab", { name: /Episode reward chart/i })).toBeVisible();

    // Secondary tools stay reachable after the primary training setup.
    await page.locator("summary").filter({ hasText: "More tools" }).click();
    await expect(page.getByRole("button", { name: /Reset/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Submit as Job/i }).first()).toBeVisible();
  });

  test("Past Experiments links runs into lineage and offers a branch deep link", async ({ page }) => {
    const session = {
      session_id: "session_root",
      name: "CartPole DQN baseline",
      environment_id: "CartPole-v1",
      algorithm_name: "DQN",
      status: "completed",
      created_at: "2026-09-28T09:00:00Z",
      final_reward: 56.8,
    };
    await page.route("**/sessions", (route) => route.fulfill({ json: { sessions: [session] } }));
    await page.route("**/sessions/session_root", (route) => route.fulfill({ json: session }));
    await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [{
      id: "lin_root", parent_id: null, root_id: "lin_root", relation: "root", legacy: false,
      session_id: "session_root", name: session.name, hypothesis: "Baseline control.", environment_id: "CartPole-v1",
      algorithm_id: "DQN", config_snapshot: {}, config_hash: "cfg_root", change_set: [], status: "completed",
      evaluation: null, created_at: session.created_at, updated_at: session.created_at,
    }], studies: [] } }));

    await page.goto("/past-experiments");
    await expect(page.getByRole("link", { name: "Open in lineage" })).toHaveAttribute("href", "/experiments/lineage?node=lin_root");

    await page.goto("/past-experiments/session_root");
    await expect(page.getByRole("link", { name: "Open lineage" })).toHaveAttribute("href", "/experiments/lineage?node=lin_root");
    await expect(page.getByRole("link", { name: "Branch in lineage" })).toHaveAttribute("href", "/experiments/lineage?node=lin_root&action=branch");
  });

  test("Explainable RL page reconstructs CartPole decision trace, feature attributions, and What-If sandbox", async ({ page }) => {
    const mockCartPoleEpisode = {
      episode_id: 42,
      total_steps: 5,
      total_reward: 5.0,
      total_episodes: 50,
      observation_space: {
        type: "Box",
        shape: [4],
        low: [-4.8, -Infinity, -0.418, -Infinity],
        high: [4.8, Infinity, 0.418, Infinity],
        dtype: "float32",
        description: "CartPole-v1 4D continuous state space",
        observations: [
          { index: 0, name: "Cart Position", description: "Position on track", range: "[-4.8, 4.8]", unit: "m", meaning: "Center is 0.0" },
          { index: 1, name: "Cart Velocity", description: "Linear speed", range: "(-inf, inf)", unit: "m/s", meaning: "Positive moves right" },
          { index: 2, name: "Pole Angle", description: "Angle from vertical", range: "[-0.418, 0.418]", unit: "rad", meaning: "0 is vertical" },
          { index: 3, name: "Pole Angular Velocity", description: "Angular velocity", range: "(-inf, inf)", unit: "rad/s", meaning: "Rate of tilt" },
        ],
      },
      action_space: {
        type: "Discrete",
        n: 2,
        description: "Discrete action space",
        actions: [
          { id: 0, name: "Push Cart Left", description: "Apply negative force" },
          { id: 1, name: "Push Cart Right", description: "Apply positive force" },
        ],
        action_names: ["Push Cart Left", "Push Cart Right"],
      },
      steps: [
        {
          step: 1,
          observation: { "Cart Position": 0.02, "Cart Velocity": -0.05, "Pole Angle": 0.01, "Pole Angular Velocity": 0.04 },
          action: 1,
          reward: 1.0,
          explanation: {
            algorithm: "DQN",
            chosen_action: 1,
            chosen_action_name: "Push Cart Right",
            confidence_score: 0.88,
            top_3_actions: [
              { rank: 1, action: 1, action_name: "Push Cart Right", q_value: 48.5, confidence: 0.88, percentage: 88 },
              { rank: 2, action: 0, action_name: "Push Cart Left", q_value: 32.1, confidence: 0.12, percentage: 12 },
            ],
            reasoning: "Agent selected Push Cart Right with 88% confidence to counteract positive pole angle tilt.",
            all_values: [32.1, 48.5],
            confidence_heatmap: [
              [0.2, 0.4, 0.6, 0.8],
              [0.3, 0.5, 0.7, 0.9],
              [0.1, 0.3, 0.6, 0.88],
              [0.2, 0.4, 0.5, 0.75],
            ],
            feature_attributions: [
              { index: 0, name: "Cart Position", value: 0.02, importance_pct: 12, impact: "stabilizing" },
              { index: 1, name: "Cart Velocity", value: -0.05, importance_pct: 18, impact: "neutral" },
              { index: 2, name: "Pole Angle", value: 0.01, importance_pct: 54, impact: "dominant_driver" },
              { index: 3, name: "Pole Angular Velocity", value: 0.04, importance_pct: 16, impact: "accelerating" },
            ],
            is_pivotal: true,
            pivotal_type: "critical_recovery",
            entropy: 0.36,
          },
        },
      ],
    };

    const mockWhatIfResponse = {
      chosen_action: 0,
      chosen_action_name: "Push Cart Left",
      confidence_score: 0.92,
      top_3_actions: [
        { rank: 1, action: 0, action_name: "Push Cart Left", q_value: 52.0, confidence: 0.92, percentage: 92 },
        { rank: 2, action: 1, action_name: "Push Cart Right", q_value: 20.0, confidence: 0.08, percentage: 8 },
      ],
      decision_shifted: true,
      shift_explanation: "Perturbing state shifted the optimal action from 'Push Cart Right' to 'Push Cart Left' with 92% confidence.",
      feature_attributions: [
        { index: 0, name: "Cart Position", value: 0.02, importance_pct: 10, impact: "neutral" },
        { index: 1, name: "Cart Velocity", value: -0.05, importance_pct: 15, impact: "neutral" },
        { index: 2, name: "Pole Angle", value: -0.15, importance_pct: 60, impact: "dominant_driver" },
        { index: 3, name: "Pole Angular Velocity", value: 0.04, importance_pct: 15, impact: "accelerating" },
      ],
    };

    // Route XRL endpoints using robust globbing
    // The page now loads episode data over the WebSocket (get_explainable_episode_data), not REST.
    await page.routeWebSocket("**/ws", (socket) => {
      socket.onMessage((raw) => {
        const request = JSON.parse(String(raw));
        const sessionId = request.data?.session_id;
        if (request.type === "initialize_session") {
          socket.send(JSON.stringify({ type: "session_initialized", data: { session_id: sessionId, success: true, session_exists: true } }));
        } else if (request.type === "get_session_status") {
          socket.send(JSON.stringify({ type: "session_status", data: { session_id: sessionId, status: { algorithm_name: "DQN", environment_id: "CartPole-v1" } } }));
        } else if (request.type === "get_explainable_episode_data") {
          socket.send(JSON.stringify({ type: "explainable_episode_data", data: { session_id: sessionId, episode_data: mockCartPoleEpisode } }));
        }
      });
    });

    await page.route("**/xrl/what-if**", async (route) => {
      await route.fulfill({
        status: 200,
        headers: { "Access-Control-Allow-Origin": "*", "Content-Type": "application/json" },
        body: JSON.stringify(mockWhatIfResponse),
      });
    });

    await page.goto("/explainable-rl?session_id=cartpole-demo-session&readonly=1", { waitUntil: "domcontentloaded" });

    // Verify Page Header
    await expect(page.getByRole("heading", { name: /Decision trace/i })).toBeVisible();

    // Verify Sensor State breakdown
    await expect(page.getByText("State Sensors")).toBeVisible();
    await expect(page.getByText("Cart Position", { exact: false }).first()).toBeVisible();
    await expect(page.getByText("Pole Angle", { exact: false }).first()).toBeVisible();

    // Verify Decision Explanation Card with Pivotal Badge
    await expect(page.getByText(/Action Decision at Step 1/i)).toBeVisible();
    await expect(page.getByText("Push Cart Right").first()).toBeVisible();
    await expect(page.getByText("88%").first()).toBeVisible();
    await expect(page.getByText("Concentrated feature sensitivity")).toBeVisible();
    await expect(page.getByText(/counteract positive pole angle tilt/i)).toBeVisible();

    // Verify Feature Attribution (SHAP sensitivity)
    await expect(page.getByText("Feature sensitivity (finite differences)")).toBeVisible();
    await expect(page.getByText("Primary Driver").first()).toBeVisible();
    await expect(page.getByText("54%").first()).toBeVisible();

    // Verify Counterfactual "What-If" Sandbox
    await expect(page.getByText("Counterfactual \"What-If\" Sandbox")).toBeVisible();
    const evaluateWhatIfBtn = page.getByRole("button", { name: /Evaluate Counterfactual Policy Choice/i });
    await expect(evaluateWhatIfBtn).toBeVisible();
    await evaluateWhatIfBtn.click();

    // Verify What-If result card is rendered
    await expect(page.getByText("Policy Decision Shifted")).toBeVisible();
    await expect(page.getByText("Push Cart Left").first()).toBeVisible();

    // Verify Heatmap
    await expect(page.getByText("Measured action scores")).toBeVisible();
  });
});
