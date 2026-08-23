import { expect, test } from "@playwright/test";

test.describe("CartPole RL Studio & Explainability E2E Tests", () => {

  test.beforeEach(async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
  });

  test("Workspace button is clickable from all subpages and navigates to overview", async ({ page }) => {
    const subpages = [
      "/algorithms",
      "/past-experiments",
      "/reward-policy",
      "/experiment-queue",
      "/explainable-rl",
    ];

    for (const subpage of subpages) {
      await page.goto(subpage, { waitUntil: "domcontentloaded" });
      const workspaceLink = page.locator("header a[href='/overview']");
      await expect(workspaceLink).toBeVisible();
      await workspaceLink.click();
      await expect(page).toHaveURL(/\/overview$/);
    }
  });

  test("Past Experiments allows renaming and deleting with confirmation dialog", async ({ page }) => {
    const mockSessions = [
      {
        session_id: "cartpole-test-session-1",
        name: "CartPole DQN Benchmark",
        environment_id: "CartPole-v1",
        algorithm_name: "DQN",
        status: "completed",
        created_at: new Date().toISOString(),
        duration_seconds: 124,
        episodes_completed: 100,
        final_reward: 195.5,
        final_success_rate: 0.95,
        metrics_snapshot: {
          episode_rewards: [10, 20, 50, 100, 195.5],
          losses: [0.5, 0.4, 0.2, 0.1, 0.05],
          episode_lengths: [10, 20, 50, 100, 200],
        },
      },
    ];

    await page.route(/.*:8000\/.*/, async (route) => {
      const method = route.request().method();
      const url = route.request().url();

      if (method === "GET") {
        const isDetail = url.includes("cartpole-test-session-1");
        await route.fulfill({
          status: 200,
          headers: {
            "Access-Control-Allow-Origin": "*",
            "Content-Type": "application/json",
          },
          body: JSON.stringify(isDetail ? mockSessions[0] : { sessions: mockSessions }),
        });
      } else if (method === "PATCH" || method === "PUT") {
        let name = "CartPole DQN Optimized v2";
        try {
          const data = route.request().postDataJSON();
          if (data?.name) name = data.name;
        } catch (_) {}
        mockSessions[0].name = name;
        await route.fulfill({
          status: 200,
          headers: {
            "Access-Control-Allow-Origin": "*",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ success: true, session: mockSessions[0] }),
        });
      } else if (method === "DELETE") {
        mockSessions.length = 0;
        await route.fulfill({
          status: 200,
          headers: {
            "Access-Control-Allow-Origin": "*",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ success: true, message: "Deleted" }),
        });
      } else {
        await route.fulfill({ status: 200, headers: { "Access-Control-Allow-Origin": "*" }, body: "{}" });
      }
    });

    await page.goto("/past-experiments", { waitUntil: "domcontentloaded" });

    // Check that experiment card is visible
    await expect(page.getByText("CartPole DQN Benchmark")).toBeVisible();

    // Test Rename from list
    const renameBtn = page.getByRole("button", { name: "Rename" }).first();
    await renameBtn.click();

    // Dialog should open
    await expect(page.getByRole("heading", { name: "Rename Experiment" })).toBeVisible();
    const input = page.locator("#experiment-name");
    await input.fill("CartPole DQN Optimized v2");
    await page.getByRole("button", { name: "Save Name" }).click();

    // Wait for dialog to close and updated title should be visible
    await expect(page.getByRole("heading", { name: "Rename Experiment" })).toBeHidden();
    await expect(page.getByText("CartPole DQN Optimized v2").first()).toBeVisible();

    // Test Delete with Confirmation
    const deleteBtn = page.getByRole("button", { name: "Delete" }).first();
    await deleteBtn.click();

    // Alert Dialog must be displayed asking confirmation
    await expect(page.getByRole("heading", { name: "Delete Experiment" })).toBeVisible();
    await expect(page.getByText(/This action cannot be undone/i)).toBeVisible();

    // Test Cancel button inside modal
    await page.getByRole("button", { name: "Cancel" }).click();
    await expect(page.getByText("CartPole DQN Optimized v2").first()).toBeVisible();

    // Reopen Delete and Confirm
    await deleteBtn.click();
    await page.getByRole("button", { name: "Delete Experiment" }).click();

    // Empty state should be visible after deletion
    await expect(page.getByText("No experiments yet")).toBeVisible();
  });

  test("CartPole Training Studio dashboard buttons & controls operate cleanly", async ({ page }) => {
    await page.addInitScript(() => {
      class MockStudioWebSocket {
        static instance: MockStudioWebSocket | null = null;
        url: string;
        readyState = 0;
        onopen: ((e: Event) => void) | null = null;
        onmessage: ((e: MessageEvent<string>) => void) | null = null;
        onclose: ((e: CloseEvent) => void) | null = null;
        onerror: ((e: Event) => void) | null = null;

        constructor(url: string) {
          this.url = url;
          MockStudioWebSocket.instance = this;
          setTimeout(() => {
            this.readyState = 1;
            this.onopen?.(new Event("open"));
          }, 30);
        }

        send(raw: string) {
          const msg = JSON.parse(raw);
          if (msg.type === "initialize_session") {
            setTimeout(() => {
              this.emit({
                type: "session_initialized",
                data: {
                  success: true,
                  session_id: msg.data.session_id,
                  session_exists: false,
                  status: "idle",
                },
              });
            }, 10);
          } else if (msg.type === "start_training") {
            setTimeout(() => {
              this.emit({
                type: "training_started",
                data: { session_id: msg.data.session_id, state: "training" },
              });
            }, 10);
          }
        }

        close() {
          this.readyState = 3;
          this.onclose?.({ code: 1000, reason: "done", wasClean: true } as CloseEvent);
        }

        emit(msg: unknown) {
          this.onmessage?.({ data: JSON.stringify(msg) } as MessageEvent<string>);
        }
      }

      Object.assign(MockStudioWebSocket, { CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3 });
      Object.assign(window, { WebSocket: MockStudioWebSocket });
    });

    await page.goto("/dashboard", { waitUntil: "domcontentloaded" });

    // Verify Dashboard loads
    await expect(page.getByRole("heading", { name: "Training Studio" })).toBeVisible();

    // Verify Start Training button exists and is clickable
    const startButton = page.getByRole("button", { name: /Start Training/i }).first();
    await expect(startButton).toBeVisible();
    await startButton.click();

    // Verify Reset and Submit as Job buttons are also visible and interactive
    await expect(page.getByRole("button", { name: /Reset/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Submit as Job/i }).first()).toBeVisible();
  });

  test("Explainable RL page reconstructs CartPole decision trace and interactive controls", async ({ page }) => {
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
          { index: 3, name: "Pole Velocity At Tip", description: "Angular velocity", range: "(-inf, inf)", unit: "rad/s", meaning: "Rate of tilt" },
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
          observation: { "Cart Position": 0.02, "Cart Velocity": -0.05, "Pole Angle": 0.01, "Pole Velocity At Tip": 0.04 },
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
          },
        },
        {
          step: 2,
          observation: { "Cart Position": 0.03, "Cart Velocity": 0.15, "Pole Angle": 0.005, "Pole Velocity At Tip": -0.02 },
          action: 0,
          reward: 1.0,
          explanation: {
            algorithm: "DQN",
            chosen_action: 0,
            chosen_action_name: "Push Cart Left",
            confidence_score: 0.76,
            top_3_actions: [
              { rank: 1, action: 0, action_name: "Push Cart Left", q_value: 52.0, confidence: 0.76, percentage: 76 },
              { rank: 2, action: 1, action_name: "Push Cart Right", q_value: 38.0, confidence: 0.24, percentage: 24 },
            ],
            reasoning: "Agent selected Push Cart Left with 76% confidence to stabilize center drift.",
            all_values: [52.0, 38.0],
            confidence_heatmap: [
              [0.3, 0.5, 0.7, 0.8],
              [0.4, 0.6, 0.8, 0.76],
              [0.2, 0.4, 0.5, 0.7],
              [0.1, 0.3, 0.4, 0.6],
            ],
          },
        },
      ],
    };

    await page.addInitScript((mockEpisode) => {
      class ExplainabilityMockWebSocket {
        static instance: ExplainabilityMockWebSocket | null = null;
        url: string;
        readyState = 0;
        onopen: ((e: Event) => void) | null = null;
        onmessage: ((e: MessageEvent<string>) => void) | null = null;
        onclose: ((e: CloseEvent) => void) | null = null;
        onerror: ((e: Event) => void) | null = null;

        constructor(url: string) {
          this.url = url;
          ExplainabilityMockWebSocket.instance = this;
          setTimeout(() => {
            this.readyState = 1;
            this.onopen?.(new Event("open"));
          }, 30);
        }

        send(raw: string) {
          const msg = JSON.parse(raw);
          if (msg.type === "get_session_status") {
            setTimeout(() => {
              this.emit({
                type: "session_status",
                data: {
                  status: {
                    session_id: msg.data.session_id,
                    environment_id: "CartPole-v1",
                    algorithm_name: "DQN",
                    status: "completed",
                  },
                },
              });
            }, 10);
          } else if (msg.type === "get_explainable_episode_data") {
            setTimeout(() => {
              this.emit({
                type: "explainable_episode_data",
                data: {
                  episode_data: mockEpisode,
                },
              });
            }, 10);
          }
        }

        close() {
          this.readyState = 3;
          this.onclose?.({ code: 1000, reason: "done", wasClean: true } as CloseEvent);
        }

        emit(msg: unknown) {
          this.onmessage?.({ data: JSON.stringify(msg) } as MessageEvent<string>);
        }
      }

      Object.assign(ExplainabilityMockWebSocket, { CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3 });
      Object.assign(window, { WebSocket: ExplainabilityMockWebSocket });
    }, mockCartPoleEpisode);

    await page.goto("/explainable-rl?session_id=cartpole-demo-session&readonly=1", { waitUntil: "domcontentloaded" });

    // Verify Page Header and Badges
    await expect(page.getByRole("heading", { name: "Decision trace" })).toBeVisible();
    await expect(page.getByText("DQN").first()).toBeVisible();
    await expect(page.getByText("CartPole-v1").first()).toBeVisible();

    // Verify Observations Card
    await expect(page.getByText("What the Agent Sees")).toBeVisible();
    await expect(page.getByText("Cart Position", { exact: true })).toBeVisible();
    await expect(page.getByText("Pole Angle", { exact: true })).toBeVisible();

    // Verify Decision Explanation Card
    await expect(page.getByText("Why the Agent Chose This Action")).toBeVisible();
    await expect(page.getByText("Push Cart Right").first()).toBeVisible();
    await expect(page.getByText("88%").first()).toBeVisible();
    await expect(page.getByText(/counteract positive pole angle tilt/i)).toBeVisible();

    // Verify Heatmap
    await expect(page.getByText("Decision Confidence Heatmap")).toBeVisible();
    const heatmapToggle = page.getByRole("button", { name: /Hide Heatmap|Show Heatmap/i });
    await expect(heatmapToggle).toBeVisible();
    await heatmapToggle.click();
    await expect(page.getByText("Low Confidence")).toBeHidden();
    await heatmapToggle.click();
    await expect(page.getByText("Low Confidence")).toBeVisible();

    // Verify timeline scrubber controls are rendered
    await expect(page.getByText("Step 1 of 5").or(page.getByText("Step 1 / 5")).or(page.getByText(/Step 1/i)).first()).toBeVisible();
  });
});
