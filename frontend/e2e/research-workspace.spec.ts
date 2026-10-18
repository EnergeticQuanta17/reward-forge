import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.goto("/research-workspace-preview");
});

test("the active experiment keeps intent, provenance, operations, and evidence together", async ({ page }) => {
  await expect(page.getByRole("heading", { name: "CartPole target-network ablation" })).toBeVisible();
  await expect(page.getByText(/Slower target updates improve stability/i)).toBeVisible();
  await expect(page.getByText("Config hash")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Run fleet" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Evidence" })).toBeVisible();
  await expect(page.getByText("Lifecycle status")).toBeVisible();
  await expect(page.getByText("Evaluation outcome")).toBeVisible();
});

test("researcher can select a seed and control its run", async ({ page }) => {
  await page.getByRole("button", { name: /Select seed 1/i }).click();
  await expect(page.getByRole("heading", { name: "Run control · Seed 1" })).toBeVisible();

  await page.getByRole("button", { name: "Pause run" }).first().click();
  await expect(page.getByRole("button", { name: "Resume run" }).first()).toBeVisible();
  await expect(page.getByTestId("selected-run-status")).toHaveText("Paused");

  await page.getByRole("button", { name: "Resume run" }).first().click();
  await expect(page.getByRole("button", { name: "Pause run" }).first()).toBeVisible();
  await expect(page.getByTestId("selected-run-status")).toHaveText("Running");
});

test("run fleet search filters visible seeds by status", async ({ page }) => {
  const search = page.getByRole("textbox", { name: "Search runs" });

  await search.fill("queued");
  await expect(page.getByRole("button", { name: "Select seed 3" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Select seed 4" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Select seed 0" })).toBeHidden();

  await search.fill("1");
  await expect(page.getByRole("button", { name: "Select seed 1" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Select seed 3" })).toBeHidden();

  await search.fill("missing");
  await expect(page.getByText("No runs match this search.")).toBeVisible();
});

test("researcher can safely stop the selected run", async ({ page }) => {
  await page.getByRole("button", { name: "Select seed 1" }).click();
  await page.getByRole("button", { name: "Stop safely" }).click();

  await expect(page.getByTestId("selected-run-status")).toHaveText("Stopped");
  await expect(page.getByRole("button", { name: "Pause run" }).first()).toBeDisabled();
  await expect(page.getByRole("button", { name: "Stop safely" })).toBeDisabled();
  await expect(page.getByText("Seed 1 stopped safely", { exact: true })).toBeVisible();
});

test("anomaly investigation explains the suspected cause and next action", async ({ page }) => {
  await page.getByRole("button", { name: "Investigate anomaly" }).click();
  await expect(page.getByRole("heading", { name: "Diagnostic evidence" })).toBeVisible();
  await expect(page.getByText(/C-value distribution shifted/i)).toBeVisible();
  await expect(page.getByText(/Compare checkpoint 40k against 55k/i)).toBeVisible();
});

test("lifecycle stages explain what each stage is for", async ({ page }) => {
  await page.getByRole("button", { name: /Compare.*Contrast seeds and variants/i }).click();
  await expect(page.getByRole("heading", { name: "Compare seeds and variants" })).toBeVisible();

  await page.getByRole("button", { name: /Validate.*Catch invalid assumptions/i }).click();
  await expect(page.getByRole("heading", { name: "Validate before compute" })).toBeVisible();

  await page.getByRole("button", { name: /Run.*Monitor live learning/i }).click();
  await expect(page.getByRole("heading", { name: "Run fleet" })).toBeVisible();
});

test("mobile workspace avoids document-level horizontal overflow", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();

  await expect(page.getByRole("heading", { name: "CartPole target-network ablation" })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
});

test("navigation names the research object and explains what each option does", async ({ page }) => {
  await expect(page.getByRole("link", { name: /Experiments.*Define a hypothesis/i })).toBeVisible();
  await expect(page.getByRole("link", { name: /Runs.*Monitor execution/i })).toBeVisible();
  await expect(page.getByRole("link", { name: /Compare.*Test variants/i })).toBeVisible();
  await expect(page.getByRole("link", { name: /Local compute/i })).toHaveCount(0);
  await expect(page.getByText("Training status", { exact: true })).toBeVisible();
});

test("inconclusive evidence explains why policy promotion is blocked", async ({ page }) => {
  await page.getByRole("button", { name: /Evaluate.*Test the success gate/i }).click();

  await expect(page.getByRole("heading", { name: "Promotion readiness" })).toBeVisible();
  await expect(page.getByText("Evaluation gate has not passed", { exact: true })).toBeVisible();
  await expect(page.getByText("2 seeds remaining", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Promote to policy" })).toBeDisabled();
  await expect(page.getByRole("link", { name: "Open Policy Library" })).toHaveAttribute("href", "/policies");
});

test("forked experiment keeps its source policy lineage visible", async ({ page }) => {
  await page.goto("/research-workspace-preview?forkPolicy=pol_2e67f9161d87");

  await expect(page.getByRole("heading", { name: "Draft fork from policy" })).toBeVisible();
  await expect(page.getByText("pol_2e67f9161d87", { exact: true })).toBeVisible();
  await expect(page.getByText("Evaluation evidence starts fresh for this fork.")).toBeVisible();
  await expect(page.getByRole("link", { name: "Open source policy" })).toHaveAttribute("href", "/policies/pol_2e67f9161d87");
});

test("lineage draft keeps parent, root, hypothesis, and exact mutation visible", async ({ page }) => {
  await page.route("**/api/experiment-lineage/lin_draft", (route) => route.fulfill({ json: {
    id: "lin_draft",
    parent_id: "lin_parent",
    root_id: "lin_root",
    relation: "fork",
    legacy: false,
    name: "Target update 100",
    hypothesis: "A slower target update interval should reduce value oscillation across the same seeds.",
    environment_id: "CartPole-v1",
    algorithm_id: "DQN",
    config_snapshot: {},
    config_hash: "cfg_branch",
    change_set: [{ path: "training.hyperparameters.target_update_interval", before: 50, after: 100 }],
    status: "draft",
    evaluation: null,
    created_at: "2026-09-28T10:00:00Z",
    updated_at: "2026-09-28T10:00:00Z",
    ancestor_ids: ["lin_root", "lin_parent"],
    child_ids: [],
  } }));

  await page.goto("/research-workspace-preview?lineageDraft=lin_draft");

  await expect(page.getByRole("heading", { name: "Draft branch from lineage" })).toBeVisible();
  await expect(page.getByText("A slower target update interval should reduce value oscillation across the same seeds.")).toBeVisible();
  await expect(page.getByText("Parent lin_parent", { exact: true })).toBeVisible();
  await expect(page.getByText("Root lin_root", { exact: true })).toBeVisible();
  await expect(page.getByText("target update interval", { exact: true })).toBeVisible();
  await expect(page.getByText("50 → 100", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Open in lineage" })).toHaveAttribute("href", "/experiments/lineage?node=lin_draft");
});
