import { expect, test } from "@playwright/test";

const baseConfig = {
  environment: { id: "CartPole-v1", revision: "gymnasium-1.2.0" },
  algorithm: { id: "DQN", revision: "sb3-2.7.0" },
  training: { total_timesteps: 50000, hyperparameters: { learning_rate: 0.0001, gamma: 0.99, target_update_interval: 50 } },
  evaluation: { seeds: [11, 23, 37, 41, 59], threshold: 50 },
};

const rootNode = {
  id: "lin_root",
  parent_id: null,
  root_id: "lin_root",
  relation: "root",
  legacy: false,
  session_id: "session_root",
  source_policy_id: null,
  ablation_study_id: null,
  name: "CartPole DQN baseline",
  hypothesis: "A DQN baseline establishes the control result for later ablations.",
  environment_id: "CartPole-v1",
  algorithm_id: "DQN",
  config_snapshot: baseConfig,
  config_hash: "cfg_root",
  change_set: [],
  status: "completed",
  evaluation: { primary_metric: "mean_episode_return", estimate: 56.8, gate_decision: "passed", seed_count: 5 },
  created_at: "2026-09-28T09:00:00Z",
  updated_at: "2026-09-28T09:00:00Z",
};

const branchNode = {
  ...rootNode,
  id: "lin_branch",
  parent_id: "lin_root",
  relation: "fork",
  session_id: null,
  name: "Slower target updates",
  hypothesis: "A slower target update interval reduces oscillation without changing the seed budget.",
  config_snapshot: { ...baseConfig, training: { ...baseConfig.training, hyperparameters: { ...baseConfig.training.hyperparameters, target_update_interval: 100 } } },
  config_hash: "cfg_branch",
  change_set: [{ path: "training.hyperparameters.target_update_interval", before: 50, after: 100 }],
  status: "draft",
  evaluation: null,
  created_at: "2026-09-28T10:00:00Z",
};

const ablationNode = {
  ...branchNode,
  id: "lin_ablation",
  parent_id: "lin_root",
  relation: "ablation",
  ablation_study_id: "abl_target",
  name: "Target update sweep · target_update_interval=200",
  change_set: [{ path: "training.hyperparameters.target_update_interval", before: 50, after: 200 }],
  config_hash: "cfg_ablation",
};

const lineageResponse = {
  nodes: [rootNode, branchNode, ablationNode],
  studies: [{
    id: "abl_target",
    name: "Target update sweep",
    hypothesis: "Target update cadence changes value stability while every other control remains fixed.",
    baseline_node_id: "lin_root",
    root_id: "lin_root",
    parameter_path: "training.hyperparameters.target_update_interval",
    values: [100, 200],
    fixed_controls: ["environment", "algorithm", "training budget", "reward contract", "evaluation seeds", "success gate"],
    variant_node_ids: ["lin_branch", "lin_ablation"],
    created_at: "2026-09-28T10:00:00Z",
  }],
};

test("lineage tree explains ancestry and inspects exact experiment changes", async ({ page }) => {
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: lineageResponse }));
  await page.goto("/experiments/lineage");

  await expect(page.getByRole("heading", { name: "Experiment Lineage" })).toBeVisible();
  await expect(page.getByText("Trace every result back to the experiment it came from.")).toBeVisible();
  await expect(page.getByRole("button", { name: /Select CartPole DQN baseline.*root experiment/i })).toBeVisible();
  await expect(page.getByRole("button", { name: /Select Slower target updates.*fork/i })).toBeVisible();
  await expect(page.locator('[data-id="lin_root-lin_ablation"]')).toHaveCount(1);

  await page.getByRole("button", { name: /Select Slower target updates.*fork/i }).click();
  await expect(page.getByRole("complementary", { name: "Selected experiment details" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Slower target updates" })).toBeVisible();
  await expect(page.getByRole("complementary", { name: "Selected experiment details" }).getByText("A slower target update interval reduces oscillation without changing the seed budget.")).toBeVisible();
  await expect(page.getByText("target update interval", { exact: true })).toBeVisible();
  await expect(page.getByRole("complementary", { name: "Selected experiment details" }).getByText("50 → 100", { exact: true })).toBeVisible();
  await expect(page.getByText("Draft — no compute started", { exact: true })).toBeVisible();
});

for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
  test(`lineage graph inspects experiments and branches at ${viewport.width}px`, async ({ page }) => {
    await page.setViewportSize(viewport);
    const independent = { ...rootNode, id: "independent", root_id: "independent", name: "Independent control" };
    await page.route("**/api/experiment-lineage", route => route.fulfill({ json: { ...lineageResponse, nodes: [...lineageResponse.nodes, independent] } }));
    await page.goto("/experiments/lineage");
    for (const node of [rootNode, branchNode, ablationNode, independent]) {
      if (node.id === independent.id) await page.getByRole("combobox", { name: "Research family" }).selectOption(independent.id);
      const tile = page.getByRole("button", { name: `Select ${node.name}, ${node.relation === "root" ? "Root experiment" : node.relation === "fork" ? "Fork" : "Ablation variant"}`, exact: true });
      await tile.click();
      const details = viewport.width < 760 ? page.getByRole("dialog", { name: "Experiment details" }) : page.getByRole("complementary", { name: "Selected experiment details" });
      await expect(details.getByRole("heading", { name: node.name, exact: true })).toBeVisible();
      await expect(details.getByText(node.config_hash, { exact: true })).toBeVisible();
      if (node.relation === "ablation") await expect(details.getByRole("heading", { name: "Ablation controls" })).toBeVisible();
      if (viewport.width < 760) {
        await page.keyboard.press("Escape");
        await expect(details).toBeHidden();
        await expect(tile).toBeFocused();
      }
    }
    await page.getByRole("combobox", { name: "Research family" }).selectOption(rootNode.id);
    await page.getByRole("checkbox", { name: "Compare Slower target updates" }).check();
    await expect(page.getByRole("dialog", { name: "Experiment details" })).toBeHidden();
    await page.getByRole("button", { name: /Select Slower target updates.*fork/i }).click();
    const details = viewport.width < 760 ? page.getByRole("dialog", { name: "Experiment details" }) : page.getByRole("complementary", { name: "Selected experiment details" });
    await details.getByRole("button", { name: "Branch experiment" }).click();
    await expect(page.getByRole("dialog", { name: "Branch from Slower target updates" })).toBeVisible();
  });
}

test("research families show actual parent links and keep ancestor context in search", async ({ page }) => {
  const independent = { ...rootNode, id: "lin_independent", root_id: "lin_independent", name: "Independent PPO control", algorithm_id: "PPO" };
  await page.route("**/api/experiment-lineage", route => route.fulfill({ json: { ...lineageResponse, nodes: [independent, rootNode, branchNode, ablationNode] } }));
  await page.goto("/experiments/lineage");
  const graph = page.getByRole("region", { name: "Experiment ancestry tree" });
  await expect(graph.getByRole("button", { name: /Select CartPole DQN baseline/ })).toBeVisible();
  await expect(graph.getByRole("button", { name: /Select Independent PPO control/ })).toHaveCount(0);
  const summary = page.locator('[aria-label="Lineage summary"]');
  await expect(summary.getByText("Branches").locator("..").locator("strong")).toHaveText("1");
  await page.getByRole("combobox", { name: "Research family" }).selectOption("lin_independent");
  await expect(graph.getByRole("button", { name: /Select Independent PPO control/ })).toBeVisible();
  await expect(graph.getByRole("button", { name: /Select Slower target updates/ })).toHaveCount(0);
  await page.getByRole("textbox", { name: "Search lineage" }).fill("Slower target updates");
  await expect(graph.getByRole("button", { name: /Select CartPole DQN baseline/ })).toBeVisible();
  await expect(graph.getByRole("button", { name: /Select Slower target updates/ })).toBeVisible();
  await expect(graph.getByRole("button", { name: /Select Independent PPO control/ })).toHaveCount(0);
});

test("researcher can compare nodes without losing tree context", async ({ page }) => {
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: lineageResponse }));
  await page.goto("/experiments/lineage");

  await page.getByRole("checkbox", { name: "Compare CartPole DQN baseline" }).check();
  await page.getByRole("checkbox", { name: "Compare Slower target updates" }).check();

  await expect(page.getByRole("heading", { name: "Compare 2 experiments" })).toBeVisible();
  const comparison = page.getByRole("region", { name: "Compare 2 experiments" });
  await expect(comparison.getByText("56.8", { exact: true })).toBeVisible();
  await expect(comparison.getByText("Not evaluated", { exact: true })).toBeVisible();
  await expect(comparison.getByText("target_update_interval", { exact: true })).toBeVisible();
});

test("lineage page is honest when empty or offline", async ({ page }) => {
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { nodes: [], studies: [] } }));
  await page.goto("/experiments/lineage");
  await expect(page.getByText("No lineage recorded yet")).toBeVisible();
  await expect(page.getByRole("link", { name: "Open Training Studio" })).toHaveAttribute("href", "/dashboard");

  await page.unroute("**/api/experiment-lineage");
  await page.route("**/api/experiment-lineage", (route) => route.abort("failed"));
  await page.reload();
  await expect(page.getByText("Lineage service unavailable")).toBeVisible();
  await expect(page.getByText(/No branch or ablation will be stored only in this page/i)).toBeVisible();
});

test("lineage tree avoids document-level overflow on mobile", async ({ page }) => {
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: lineageResponse }));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/experiments/lineage");

  await expect(page.getByRole("heading", { name: "Experiment Lineage" })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
});

test("navigation explains what lineage is for", async ({ page }) => {
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: lineageResponse }));
  await page.goto("/experiments/lineage");
  await expect(page.getByRole("link", { name: /Lineage.*Branch experiments and run ablations/i })).toBeVisible();
});

test("branch workflow explains mutations and creates a draft without starting compute", async ({ page }) => {
  let nodes = [...lineageResponse.nodes];
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: { ...lineageResponse, nodes } }));
  await page.route("**/api/experiment-lineage/lin_root/branches", async (route) => {
    const request = route.request().postDataJSON();
    expect(request.name).toBe("Target update 100");
    expect(request.config_snapshot.training.hyperparameters.target_update_interval).toBe(100);
    expect(request.config_snapshot.training.hyperparameters.gamma).toBe(0.99);
    const created = { ...branchNode, id: "lin_created", name: request.name, hypothesis: request.hypothesis, config_snapshot: request.config_snapshot };
    nodes = [...nodes, created];
    await route.fulfill({ status: 201, json: created });
  });
  await page.goto("/experiments/lineage");

  await page.getByRole("button", { name: "Branch experiment" }).click();
  await expect(page.getByRole("heading", { name: "Branch from CartPole DQN baseline" })).toBeVisible();
  await expect(page.getByText("Creates a draft. Training will not start.", { exact: true })).toBeVisible();
  await expect(page.getByText("Inherited and fixed", { exact: true })).toBeVisible();
  await page.getByLabel("Branch name").fill("Target update 100");
  await page.getByLabel("Branch hypothesis").fill("A slower target update interval should reduce value oscillation across the same seeds.");
  await page.getByLabel("Target update frequency").fill("100");
  await expect(page.getByRole("dialog", { name: "Branch from CartPole DQN baseline" }).getByText("50 → 100", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Create draft branch" }).click();

  await expect(page.getByRole("heading", { name: "Target update 100" })).toBeVisible();
  await expect(page.getByText("Draft — no compute started", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Open draft" })).toHaveAttribute("href", "/experiments/lin_created");
});

test("ablation workflow locks controls and groups generated variants", async ({ page }) => {
  let response = lineageResponse;
  await page.route("**/api/experiment-lineage", (route) => route.fulfill({ json: response }));
  await page.route("**/api/ablation-studies", async (route) => {
    const request = route.request().postDataJSON();
    expect(request.parameter_path).toBe("training.hyperparameters.target_update_interval");
    expect(request.values).toEqual([10, 100, 200]);
    const study = { ...lineageResponse.studies[0], id: "abl_created", name: request.name, values: request.values, variant_node_ids: ["lin_v10", "lin_v100", "lin_v200"] };
    const variants = request.values.map((value: number, index: number) => ({
      ...ablationNode,
      id: study.variant_node_ids[index],
      ablation_study_id: study.id,
      name: `${request.name} · target_update_interval=${value}`,
      change_set: [{ path: request.parameter_path, before: 50, after: value }],
    }));
    response = { nodes: [rootNode, ...variants], studies: [study] };
    await route.fulfill({ status: 201, json: study });
  });
  await page.goto("/experiments/lineage");

  await page.getByRole("button", { name: "Create ablation" }).click();
  await expect(page.getByRole("heading", { name: "Controlled ablation study" })).toBeVisible();
  await expect(page.getByText("Exactly one parameter changes across variants.", { exact: true })).toBeVisible();
  await expect(page.getByText("Environment, algorithm, training budget, reward contract, evaluation seeds, and success gate stay fixed.")).toBeVisible();
  await page.getByLabel("Study name").fill("Target cadence ablation");
  await page.getByLabel("Ablation hypothesis").fill("Target cadence changes stability while all evaluation controls remain fixed.");
  await page.getByLabel("Variant values").fill("10, 100, 200");
  await page.getByRole("button", { name: "Create 3 variant drafts" }).click();

  await expect(page.locator(".react-flow__edge")).toHaveCount(3);
  await expect(page.getByRole("button", { name: /Select Target cadence ablation.*target_update_interval=200.*ablation variant/i })).toBeVisible();
});

test("interactive graph follows generations, collapses branches, and keeps ancestry during search", async ({ page }) => {
  const grandchild = { ...branchNode, id: "lin_grandchild", parent_id: "lin_branch", name: "Third generation stability", config_hash: "cfg_grandchild" };
  await page.route("**/api/experiment-lineage", route => route.fulfill({ json: { ...lineageResponse, nodes: [...lineageResponse.nodes, grandchild] } }));
  await page.goto("/experiments/lineage");
  const graph = page.getByRole("region", { name: "Experiment ancestry tree" });
  await expect(graph.locator('.react-flow')).toBeVisible();
  await expect(graph.locator('[data-id="lin_branch-lin_grandchild"]')).toHaveCount(1);
  await graph.getByRole("button", { name: "Collapse descendants of Slower target updates" }).click();
  await expect(graph.getByRole("button", { name: /Select Third generation stability/ })).toHaveCount(0);
  await graph.getByRole("button", { name: "Expand descendants of Slower target updates" }).click();
  await expect(graph.getByRole("button", { name: /Select Third generation stability/ })).toBeVisible();
  await page.getByRole("textbox", { name: "Search lineage" }).fill("Third generation");
  await expect(graph.getByRole("button", { name: /Select CartPole DQN baseline/ })).toBeVisible();
  await expect(graph.getByRole("button", { name: /Select Slower target updates/ })).toBeVisible();
  await expect(graph.getByRole("button", { name: /Select Target update sweep/ })).toHaveCount(0);
  await graph.getByRole("button", { name: /Select Third generation stability/ }).click();
  const inspector = page.getByRole("complementary", { name: "Selected experiment details" });
  await expect(inspector.getByRole("heading", { name: "Third generation stability", exact: true })).toBeVisible();
  await inspector.getByRole("button", { name: "Branch experiment" }).click();
  await expect(page.getByRole("dialog", { name: "Branch from Third generation stability" })).toBeVisible();
});

test("graph controls change layout, spotlight ancestry, export provenance, and expand the canvas", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.route("**/api/experiment-lineage", route => route.fulfill({ json: lineageResponse }));
  await page.goto("/experiments/lineage");
  const graph = page.getByRole("region", { name: "Experiment ancestry tree" });
  await expect(graph.locator('.react-flow__node')).toHaveCount(3);
  await graph.getByRole("button", { name: /Select Slower target updates/ }).click();
  await graph.getByRole("button", { name: "Ancestry", exact: true }).click();
  await expect(graph.locator('[data-id="lin_ablation"] .is-muted')).toHaveCount(1);
  await expect(graph.locator('[data-id="lin_root"] .is-muted')).toHaveCount(0);
  await graph.getByRole("button", { name: "Ancestry", exact: true }).click();
  await graph.getByRole("button", { name: "Switch tree orientation" }).click();
  await expect(graph.getByRole("button", { name: "Switch tree orientation" })).toHaveText("Left → right");
  await expect.poll(async () => {
    const root = await graph.locator('[data-id="lin_root"].react-flow__node').boundingBox();
    const child = await graph.locator('[data-id="lin_branch"].react-flow__node').boundingBox();
    return Boolean(root && child && child.x > root.x);
  }).toBe(true);
  await graph.getByRole("button", { name: "Switch tree orientation" }).click();
  await graph.getByRole("button", { name: "Focus selected experiment" }).click();
  await graph.getByRole("button", { name: "Reset tree layout", exact: true }).click();
  let previousTransform = "";
  let stableFrames = 0;
  await expect.poll(async () => {
    const transform = await graph.locator('.react-flow__viewport').getAttribute('style') ?? "";
    stableFrames = transform === previousTransform ? stableFrames + 1 : 0;
    previousTransform = transform;
    return stableFrames >= 3;
  }).toBe(true);
  const branchElement = graph.locator('[data-id="lin_branch"].react-flow__node');
  const beforeDrag = await branchElement.boundingBox();
  const grip = await branchElement.locator(".lineage-node-drag").boundingBox();
  await page.mouse.move(grip!.x + grip!.width / 2, grip!.y + grip!.height / 2);
  await page.mouse.down();
  await page.mouse.move(grip!.x + grip!.width / 2 + 60, grip!.y + grip!.height / 2 + 30, { steps: 10 });
  await page.mouse.up();
  await expect.poll(async () => Math.abs((await branchElement.boundingBox())!.x - beforeDrag!.x)).toBeGreaterThan(20);
  await graph.getByRole("button", { name: "Reset tree layout", exact: true }).click();
  const downloadPromise = page.waitForEvent("download");
  await graph.getByRole("button", { name: "Export lineage JSON" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("experiment-lineage.json");
  const stream = await download.createReadStream();
  const chunks = [];
  for await (const chunk of stream!) chunks.push(chunk);
  const exported = JSON.parse(Buffer.concat(chunks).toString());
  expect(exported.nodes.map((node: { id: string }) => node.id).sort()).toEqual(["lin_ablation", "lin_branch", "lin_root"]);
  expect(exported.nodes.find((node: { id: string }) => node.id === "lin_branch").parent_id).toBe("lin_root");
  await graph.getByRole("button", { name: "Expand canvas", exact: true }).click();
  await expect(graph).toHaveClass(/is-expanded/);
  await page.keyboard.press("Escape");
  await expect(graph).not.toHaveClass(/is-expanded/);
  await page.screenshot({ path: "../output/playwright/lineage-tree-desktop.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  await expect.poll(async () => {
    const viewport = await graph.locator(".lineage-graph-viewport").boundingBox();
    const child = await branchElement.boundingBox();
    return Boolean(viewport && child && child.x >= viewport.x && child.x + child.width <= viewport.x + viewport.width);
  }).toBe(true);
  await page.screenshot({ path: "../output/playwright/lineage-tree-mobile.png", fullPage: true });
  expect(errors).toEqual([]);
});

test("bounded tree defaults to top down and cannot be dragged or panned off canvas", async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.route("**/api/experiment-lineage", route => route.fulfill({ json: lineageResponse }));
  await page.goto("/experiments/lineage");
  const graph = page.getByRole("region", { name: "Experiment ancestry tree" });
  await expect(graph.getByRole("button", { name: "Switch tree orientation" })).toHaveText("Top → down");
  const pane = graph.locator('.lineage-graph-viewport');
  const root = graph.locator('[data-id="lin_root"].react-flow__node');
  const grip = await root.locator('.lineage-node-drag').boundingBox();
  const bounds = await pane.boundingBox();
  await page.mouse.move(grip!.x + 15, grip!.y + 8);
  await page.mouse.down();
  await page.mouse.move(bounds!.x - 300, bounds!.y - 300, { steps: 15 });
  await page.mouse.up();
  await expect.poll(async () => {
    const card = await root.boundingBox();
    return Boolean(card && card.x >= bounds!.x && card.y >= bounds!.y);
  }).toBe(true);
  await graph.getByRole("button", { name: "Reset tree layout" }).click();
  await page.mouse.move(bounds!.x + 15, bounds!.y + bounds!.height / 2);
  await page.mouse.down();
  await page.mouse.move(bounds!.x + bounds!.width + 500, bounds!.y + bounds!.height / 2, { steps: 15 });
  await page.mouse.up();
  await expect.poll(async () => {
    const cards = await graph.locator('.react-flow__node').all();
    for (const node of cards) {
      const card = await node.boundingBox();
      if (!card || card.x < bounds!.x - 1 || card.x + card.width > bounds!.x + bounds!.width + 1) return false;
    }
    return true;
  }).toBe(true);
  const before = await graph.locator('.react-flow__viewport').getAttribute('style');
  await graph.getByRole('button', { name: 'Zoom In' }).click();
  await expect(graph.locator('.react-flow__viewport')).not.toHaveAttribute('style', before!);
});

test("minimap is synchronized with the main canvas at desktop and mobile sizes", async ({ page }) => {
  await page.route("**/api/experiment-lineage", route => route.fulfill({ json: lineageResponse }));
  await page.goto("/experiments/lineage");
  const graph = page.getByRole("region", { name: "Experiment ancestry tree" });
  for (const width of [1600, 390]) {
    await page.setViewportSize({ width, height: 1000 });
    const map = graph.locator('.react-flow__minimap');
    const svg = map.locator('svg');
    await expect.poll(async () => {
      const outer = await map.boundingBox();
      const inner = await svg.boundingBox();
      return Boolean(outer && inner && Math.abs(outer.width - inner.width) < 4 && Math.abs(outer.height - inner.height) < 4);
    }).toBe(true);
    await expect(map.locator('.react-flow__minimap-node')).toHaveCount(3);
    const oldMask = await map.locator('.react-flow__minimap-mask').getAttribute('d');
    await graph.getByRole('button', { name: 'Zoom In' }).click();
    await expect(map.locator('.react-flow__minimap-mask')).not.toHaveAttribute('d', oldMask!);
  }
});

test("comparison tray explains workspace roots and preserves four explicit selections", async ({ page }) => {
  const extraNodes = Array.from({ length: 2 }, (_, index) => ({ ...branchNode, id: `extra_${index}`, name: `Extra branch ${index}` }));
  const independent = { ...rootNode, id: 'independent', root_id: 'independent', name: 'Independent root' };
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.route("**/api/experiment-lineage", route => route.fulfill({ json: { ...lineageResponse, nodes: [...lineageResponse.nodes, ...extraNodes, independent] } }));
  await page.goto("/experiments/lineage");
  await expect(page.getByText('Workspace roots', { exact: true })).toBeVisible();
  await expect(page.getByText('Showing 1 of 2 workspace roots', { exact: true })).toBeVisible();
  const button = page.getByRole('button', { name: /Compare selected/ });
  await expect(button).toBeDisabled();
  await page.getByRole('checkbox', { name: 'Compare CartPole DQN baseline', exact: true }).check();
  await page.getByRole('checkbox', { name: 'Compare Slower target updates', exact: true }).check();
  await expect(button).toBeEnabled();
  await button.click();
  const dialog = page.getByRole('dialog', { name: 'Compare 2 experiments' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText('56.8', { exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  for (const node of [ablationNode, extraNodes[0]]) await page.getByRole('checkbox', { name: `Compare ${node.name}`, exact: true }).check();
  await expect(page.getByRole('checkbox', { name: 'Compare Extra branch 1', exact: true })).toBeDisabled();
  await expect(page.getByRole('checkbox', { name: 'Compare CartPole DQN baseline', exact: true })).toBeChecked();
  await page.getByRole('button', { name: 'Remove Slower target updates from comparison', exact: true }).click();
  await expect(page.getByRole('checkbox', { name: 'Compare Extra branch 1', exact: true })).toBeEnabled();
});

for (const width of [1600, 390]) {
  test(`edge inspection shows every parent-to-child change with full parameter names at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1000 });
    const child = { ...branchNode, name: 'Learning-rate and discount experiment', change_set: [
      { path: 'training.hyperparameters.learning_rate', before: 0.001, after: 0.0005 },
      { path: 'training.hyperparameters.gamma', before: 0.99, after: 0.95 },
    ] };
    await page.route('**/api/experiment-lineage', route => route.fulfill({ json: { nodes: [rootNode, child], studies: [] } }));
    await page.goto('/experiments/lineage');
    const trigger = page.getByRole('button', { name: 'Inspect changes from CartPole DQN baseline to Learning-rate and discount experiment', exact: true });
    await expect(trigger).toBeVisible();
    await trigger.click();
    const dialog = page.getByRole('dialog', { name: 'Experiment transition' });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByText(rootNode.name, { exact: true })).toBeVisible();
    await expect(dialog.getByText(child.name, { exact: true })).toBeVisible();
    await expect(dialog.getByRole('heading', { name: 'Learning rate', exact: true })).toBeVisible();
    await expect(dialog.getByText('training.hyperparameters.learning_rate', { exact: true })).toBeVisible();
    await expect(dialog.getByText('0.001', { exact: true })).toBeVisible();
    await expect(dialog.getByText('0.0005', { exact: true })).toBeVisible();
    await expect(dialog.getByRole('heading', { name: 'Discount factor (gamma)', exact: true })).toBeVisible();
    await expect(dialog.getByText('training.hyperparameters.gamma', { exact: true })).toBeVisible();
    await expect(dialog.getByText(child.hypothesis, { exact: true })).toBeVisible();
    await page.screenshot({ path: `../output/playwright/lineage-edge-${width}.png`, animations: 'disabled' });
    await dialog.getByRole('button', { name: 'Inspect child experiment', exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect(page.getByRole('complementary', { name: 'Selected experiment details' }).getByRole('heading', { name: child.name, exact: true })).toBeVisible();
    await trigger.focus();
    await page.keyboard.press('Enter');
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole('button', { name: 'Back to tree' })).toBeFocused();
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
    await expect(trigger).toBeFocused();
  });
}

test('clicking an edge line inspects the exact child transition and handles unrecorded changes honestly', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1200 });
  const grandchild = { ...branchNode, id: 'lin_grandchild', parent_id: branchNode.id, name: 'Unrecorded transition', change_set: [] };
  await page.route('**/api/experiment-lineage', route => route.fulfill({ json: { nodes: [rootNode, branchNode, grandchild], studies: [] } }));
  await page.goto('/experiments/lineage');
  const line = page.locator('[data-id="lin_branch-lin_grandchild"] .react-flow__edge-interaction');
  await expect(line).toBeAttached();
  await line.scrollIntoViewIfNeeded();
  // Click a point on the SVG curve, away from its HTML parameter label.
  await expect.poll(async () => line.evaluate((element: SVGPathElement) => {
    const matrix = element.getScreenCTM();
    const point = element.getPointAtLength(element.getTotalLength() * .2);
    const screen = new DOMPoint(point.x, point.y).matrixTransform(matrix!);
    return screen.y;
  })).toBeGreaterThan(0);
  await page.waitForTimeout(400);
  const point = await line.evaluate((element: SVGPathElement) => {
    const p = element.getPointAtLength(element.getTotalLength() * .2);
    const screen = new DOMPoint(p.x, p.y).matrixTransform(element.getScreenCTM()!);
    return { x: screen.x, y: screen.y };
  });
  await page.mouse.click(point.x, point.y);
  const dialog = page.getByRole('dialog', { name: 'Experiment transition' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText('Slower target updates', { exact: true })).toBeVisible();
  await expect(dialog.getByText('Unrecorded transition', { exact: true })).toBeVisible();
  await expect(dialog.getByText('No configuration changes were recorded for this transition.', { exact: true })).toBeVisible();
});

test('edge inspection works above the expanded canvas and includes recorded ablation controls', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.route('**/api/experiment-lineage', route => route.fulfill({ json: lineageResponse }));
  await page.goto('/experiments/lineage');
  const graph = page.getByRole('region', { name: 'Experiment ancestry tree' });
  await graph.getByRole('button', { name: 'Expand canvas', exact: true }).click();
  await graph.getByRole('button', { name: `Inspect changes from ${rootNode.name} to ${ablationNode.name}`, exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Experiment transition' });
  await expect(dialog.getByRole('heading', { name: 'Target network update interval', exact: true })).toBeVisible();
  await expect(dialog.getByText('Recorded fixed controls:', { exact: false })).toBeVisible();
  await expect(dialog.getByText('training.hyperparameters.target_update_interval', { exact: true })).toHaveCount(2);
  await expect(dialog.getByRole('button', { name: 'Back to tree' })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(graph.getByRole('button', { name: 'Exit expanded canvas', exact: true })).toBeVisible();
  await graph.getByRole('button', { name: `Inspect changes from ${rootNode.name} to ${ablationNode.name}`, exact: true }).click();
  await dialog.getByRole('button', { name: 'Back to tree' }).click();
  await expect(dialog).toBeHidden();
});

for (const width of [1600, 390]) {
  test(`selected experiment shows its saved performance, reward curve and rollout at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1000 });
    await page.route('**/api/experiment-lineage', route => route.fulfill({ json: lineageResponse }));
    await page.route('**/sessions/session_root/runs/run_1/artifacts/demo.mp4', route => route.fulfill({ path: 'e2e/fixtures/lineage-rollout.mp4', contentType: 'video/mp4' }));
    await page.route('**/sessions/session_root', route => route.fulfill({ json: {
      session_id: 'session_root', status: 'completed', final_reward: 75, episodes_completed: 4,
      current_timestep: 1200, total_timesteps: 50000, duration_seconds: 125,
      metrics_snapshot: { episode_rewards: [10, 20, 40, 75] },
      artifacts: { video_url: '/sessions/session_root/runs/run_1/artifacts/demo.mp4', model_url: '/sessions/session_root/runs/run_1/artifacts/model.zip', run_id: 'run_1' },
    } }));
    await page.goto('/experiments/lineage');
    await page.getByRole('button', { name: 'Select CartPole DQN baseline, Root experiment', exact: true }).click();
    const details = width < 760 ? page.getByRole('dialog', { name: 'Experiment details' }) : page.getByRole('complementary', { name: 'Selected experiment details' });
    await expect(details.getByRole('heading', { name: 'Training performance', exact: true })).toBeVisible();
    await expect(details.getByText('75.0', { exact: true })).toBeVisible();
    await expect(details.getByRole('region', { name: 'Training reward curve' })).toBeVisible();
    await expect(details.locator('video[aria-label="Recorded experiment rollout"]')).toHaveAttribute('src', '/backend/sessions/session_root/runs/run_1/artifacts/demo.mp4');
    const video = details.locator('video');
    await expect.poll(() => video.evaluate((element: HTMLVideoElement) => element.readyState)).toBeGreaterThanOrEqual(2);
    await video.evaluate((element: HTMLVideoElement) => element.play());
    await expect.poll(() => video.evaluate((element: HTMLVideoElement) => element.currentTime)).toBeGreaterThan(0);
    await video.evaluate((element: HTMLVideoElement) => element.pause());
    await expect(details.getByRole('link', { name: 'Download trained model' })).toBeVisible();
    await page.screenshot({ path: `../output/playwright/lineage-results-${width}.png`, animations: 'disabled' });
  });
}

test('selection cannot retain a previous experiment video and drafts have truthful empty states', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.route('**/api/experiment-lineage', route => route.fulfill({ json: lineageResponse }));
  await page.route('**/sessions/session_root', async route => {
    await new Promise(resolve => setTimeout(resolve, 700));
    await route.fulfill({ json: { session_id: 'session_root', final_reward: 75, artifacts: { video_url: '/sessions/session_root/runs/run_1/artifacts/demo.mp4' } } });
  });
  await page.goto('/experiments/lineage');
  await page.getByRole('button', { name: 'Select Slower target updates, Fork', exact: true }).click();
  const details = page.getByRole('complementary', { name: 'Selected experiment details' });
  await expect(details.getByText('No training results yet', { exact: true })).toBeVisible();
  await page.waitForTimeout(900);
  await expect(details.locator('video')).toHaveCount(0);
  await expect(details.getByText('75.0', { exact: true })).toHaveCount(0);
});

test('run evidence failures are recoverable and recorded zero rewards stay visible', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.route('**/api/experiment-lineage', route => route.fulfill({ json: lineageResponse }));
  let recovered = false;
  await page.route('**/sessions/session_root', route => route.fulfill(recovered ? { json: { session_id: 'session_root', final_reward: 0, episodes_completed: 0, current_timestep: 0 } } : { status: 404, json: { detail: 'missing' } }));
  await page.goto('/experiments/lineage');
  const details = page.getByRole('complementary', { name: 'Selected experiment details' });
  await expect(details.getByText('The linked run could not be loaded.', { exact: false })).toBeVisible();
  recovered = true;
  await details.getByRole('button', { name: 'Retry evidence' }).click();
  await expect(details.getByText('0.0', { exact: true })).toBeVisible();
  await expect(details.getByText('No recorded rollout', { exact: true })).toBeVisible();
});

test('policy evidence shows the newest evaluation for the matching revision, not the historical promotion', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  const node = { ...rootNode, session_id: null, source_policy_id: 'policy_1' };
  await page.route('**/api/experiment-lineage', route => route.fulfill({ json: { nodes: [node], studies: [] } }));
  await page.route('**/api/policies/policy_1', route => route.fulfill({ json: {
    id: 'policy_1', latest_revision: { id: 'revision_1', source: { experiment_id: rootNode.id, config_hash: rootNode.config_hash }, preview: {}, evaluation: { estimate: 200, gate_decision: 'passed', completed_seeds: 5 } },
  } }));
  await page.route('**/api/policies/policy_1/evaluations', route => route.fulfill({ json: { evaluations: [
    { revision_id: 'revision_1', mean_return: 9.8, success_rate: 0, threshold: 195, episodes: [{ seed: 11, return: 9.8 }], evaluated_at: '2026-10-02T00:00:00Z' },
    { revision_id: 'revision_2', mean_return: 300, episodes: [], evaluated_at: '2026-10-03T00:00:00Z' },
  ] } }));
  await page.goto('/experiments/lineage');
  const details = page.getByRole('complementary', { name: 'Selected experiment details' });
  await expect(details.getByRole('heading', { name: 'Latest policy evaluation' })).toBeVisible();
  await expect(details.getByText('9.8', { exact: true })).toBeVisible();
  await expect(details.getByText('200.0', { exact: true })).toHaveCount(0);
  await expect(details.getByText('300.0', { exact: true })).toHaveCount(0);
});
