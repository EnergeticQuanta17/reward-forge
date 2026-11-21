import { expect, test } from "@playwright/test";

const root = {
  id: "legacy_control", parent_id: null, root_id: "legacy_control", relation: "root", legacy: true,
  session_id: "session_control", source_policy_id: null, ablation_study_id: null,
  name: "CartPole DQN control", hypothesis: "Historical session imported without a recorded hypothesis.",
  environment_id: "CartPole-v1", algorithm_id: "DQN",
  config_snapshot: { environment: { id: "CartPole-v1" }, algorithm: { id: "DQN" }, training: { total_timesteps: 20000, hyperparameters: { learning_rate: 0.001 } } },
  config_hash: "cfg_control", change_set: [], status: "completed",
  evaluation: { primary_metric: "final_reward", estimate: 42, gate_decision: "unverified", seed_count: null },
  created_at: "2026-09-20T10:00:00Z", updated_at: "2026-09-20T10:00:00Z",
};

test("Projects and Experiments show distinct saved work and organize an existing run", async ({ page }) => {
  const projects: Array<{ id: string; name: string; description: string; root_ids: string[]; created_at: string; updated_at: string }> = [];
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [root], studies: [] } }));
  await page.route("**/api/projects", (route) => {
    if (route.request().method() === "POST") {
      const body = route.request().postDataJSON() as { name: string; description: string };
      const project = { id: "prj_cartpole", ...body, root_ids: [], created_at: "2026-09-28T09:00:00Z", updated_at: "2026-09-28T09:00:00Z" };
      projects.push(project);
      return route.fulfill({ status: 201, json: project });
    }
    return route.fulfill({ json: { projects } });
  });
  await page.route("**/api/projects/prj_cartpole/roots/legacy_control", (route) => {
    projects[0].root_ids = [root.id];
    return route.fulfill({ json: projects[0] });
  });

  await page.goto("/overview");
  await expect(page.getByRole("heading", { name: "Projects", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "CartPole target-network ablation" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Unassigned experiment trees" })).toBeVisible();
  await page.getByRole("button", { name: "New project" }).click();
  await page.getByLabel("Project name").fill("CartPole stability");
  await page.getByLabel("Research question or scope").fill("How do control choices affect return?");
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(page.getByRole("heading", { name: "CartPole stability" })).toBeVisible();
  await page.getByLabel("Add CartPole DQN control to project").selectOption("prj_cartpole");
  await expect(page.getByText("1 experiment trees")).toBeVisible();

  await page.getByRole("link", { name: /Open experiments/i }).click();
  await expect(page).toHaveURL(/\/experiments\?project=prj_cartpole/);
  await expect(page.getByRole("heading", { name: "Experiments", exact: true })).toBeVisible();
  await page.getByRole("button", { name: /Show 1 legacy session/ }).click();
  await expect(page.getByText("CartPole DQN control")).toBeVisible();
});

test("an empty project shows project-scoped counts and offers a preassigned new experiment", async ({ page }) => {
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [root], studies: [] } }));
  await page.route("**/api/projects", (route) => route.fulfill({ json: { projects: [{
    id: "prj_humanoid", name: "Humanoid testing", description: "Test humanoid policies",
    root_ids: [], created_at: "2026-09-28T09:00:00Z", updated_at: "2026-09-28T09:00:00Z",
  }] } }));

  await page.goto("/experiments?project=prj_humanoid");
  await expect(page.getByRole("region", { name: "Experiment summary" }).getByText("0")).toHaveCount(4);
  await expect(page.getByRole("heading", { name: "No experiments in Humanoid testing" })).toBeVisible();
  await page.getByRole("button", { name: "Create experiment in Humanoid testing" }).click();
  await expect(page.getByLabel("Project", { exact: true })).toHaveValue("prj_humanoid");
});

test("Experiments creates a durable draft and opens its real detail", async ({ page }) => {
  const created = { ...root, id: "lin_draft", root_id: "lin_draft", legacy: false, session_id: null, name: "Learning rate control", hypothesis: "A lower learning rate should improve stability over five seeds.", status: "draft", evaluation: null };
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [root], studies: [] } }));
  await page.route("**/api/projects", (route) => route.fulfill({ json: { projects: [] } }));
  await page.route("**/api/experiment-lineage/roots", (route) => route.fulfill({ status: 201, json: created }));
  await page.route("**/api/experiment-lineage/lin_draft", (route) => route.fulfill({ json: created }));

  await page.goto("/experiments");
  await expect(page.getByRole("heading", { name: "Experiments", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Show 1 legacy session" })).toBeVisible();
  await page.getByRole("button", { name: "Show 1 legacy session" }).click();
  await expect(page.getByText("CartPole DQN control")).toBeVisible();
  await page.getByRole("button", { name: "New experiment" }).click();
  await page.getByLabel("Experiment name").fill("Learning rate control");
  await page.getByLabel("Hypothesis").fill(created.hypothesis);
  await page.getByRole("button", { name: "Save draft" }).click();
  await expect(page).toHaveURL(/\/experiments\/lin_draft$/);
  await expect(page.getByRole("heading", { name: created.name })).toBeVisible();
  await expect(page.getByText(/This draft is saved\. Training has not started/)).toBeVisible();
});

test("Projects and Experiments fit a mobile viewport", async ({ page }) => {
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [root], studies: [] } }));
  await page.route("**/api/projects", (route) => route.fulfill({ json: { projects: [] } }));
  await page.setViewportSize({ width: 390, height: 844 });
  for (const route of ["/overview", "/experiments"]) {
    await page.goto(route);
    const showLegacy = page.getByRole("button", { name: /Show 1 legacy session/ });
    if (await showLegacy.isVisible().catch(() => false)) await showLegacy.click();
    await expect(page.getByText("CartPole DQN control")).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
  }
});

test("a compiled behavior plan keeps its evaluation contract when saved as a draft", async ({ page }) => {
  const runPlan = {
    schema: "rl-studio-run-plan/v1", config_hash: "cfg_plan", description: "Balance CartPole reliably.",
    environment: { id: "CartPole-v1", revision: "gymnasium-1.2.0" },
    algorithm: { id: "DQN", revision: "sb3-2.7.0" },
    training: { total_timesteps: 80000, hyperparameters: { learning_rate: 0.0002, gamma: 0.98, target_update_interval: 75 } },
    evaluation: { protocol_revision: "balance-v1", metric: "mean_episode_return", threshold: 50, seeds: [11, 23, 37, 41, 59], max_steps: 500, deterministic: true },
    compiler_notices: [],
  };
  let submitted: Record<string, unknown> | null = null;
  await page.addInitScript((plan) => window.sessionStorage.setItem(`rlstudio.runPlan.${plan.config_hash}`, JSON.stringify(plan)), runPlan);
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [], studies: [] } }));
  await page.route("**/api/projects", (route) => route.fulfill({ json: { projects: [] } }));
  await page.route("**/api/experiment-lineage/roots", (route) => {
    submitted = route.request().postDataJSON() as Record<string, unknown>;
    return route.fulfill({ status: 201, json: { ...root, id: "lin_plan", root_id: "lin_plan", name: "Balance plan trial", status: "draft", evaluation: null } });
  });
  await page.route("**/api/experiment-lineage/lin_plan", (route) => route.fulfill({ json: { ...root, id: "lin_plan", root_id: "lin_plan", name: "Balance plan trial", status: "draft", evaluation: null } }));

  await page.goto("/experiments?runPlan=cfg_plan");
  await expect(page.getByText("Compiled plan ready for review")).toBeVisible();
  await page.getByRole("button", { name: "Create from plan" }).click();
  await expect(page.getByLabel("Training budget")).toHaveValue("80000");
  await page.getByLabel("Experiment name").fill("Balance plan trial");
  await page.getByLabel("Hypothesis").fill("This plan should pass across all five fixed seeds.");
  await page.getByRole("button", { name: "Save draft" }).click();
  await expect(page).toHaveURL(/\/experiments\/lin_plan$/);
  expect(submitted).not.toBeNull();
  const config = submitted?.config_snapshot as typeof runPlan & { source_run_plan_hash: string };
  expect(config.evaluation.protocol_revision).toBe("balance-v1");
  expect(config.training.hyperparameters.target_update_interval).toBe(75);
  expect(config.source_run_plan_hash).toBe("cfg_plan");
});

test("a policy follow-up records the real source policy before saving", async ({ page }) => {
  let submitted: Record<string, unknown> | null = null;
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [], studies: [] } }));
  await page.route("**/api/projects", (route) => route.fulfill({ json: { projects: [] } }));
  await page.route("**/api/policies/pol_source", (route) => route.fulfill({ json: {
    id: "pol_source", name: "CartPole verified policy",
    environment: { id: "CartPole-v1", revision: "gymnasium-1.2.0" },
    algorithm: { id: "DQN", revision: "sb3-2.7.0" },
  } }));
  await page.route("**/api/experiment-lineage/roots", (route) => {
    submitted = route.request().postDataJSON() as Record<string, unknown>;
    return route.fulfill({ status: 201, json: { ...root, id: "lin_followup", root_id: "lin_followup", name: "CartPole follow-up", status: "draft", evaluation: null } });
  });
  await page.route("**/api/experiment-lineage/lin_followup", (route) => route.fulfill({ json: { ...root, id: "lin_followup", root_id: "lin_followup", name: "CartPole follow-up", status: "draft", evaluation: null, source_policy_id: "pol_source" } }));

  await page.goto("/experiments?forkPolicy=pol_source");
  await expect(page.getByText("Follow up on CartPole verified policy")).toBeVisible();
  await page.getByRole("button", { name: "Create follow-up" }).click();
  await page.getByLabel("Experiment name").fill("CartPole follow-up");
  await page.getByLabel("Hypothesis").fill("A follow-up experiment should improve the verified policy's mean return.");
  await page.getByRole("button", { name: "Save draft" }).click();
  await expect(page).toHaveURL(/\/experiments\/lin_followup$/);
  expect(submitted?.source_policy_id).toBe("pol_source");
  await expect(page.getByRole("link", { name: "Open source policy" })).toHaveAttribute("href", "/policies/pol_source");
});
