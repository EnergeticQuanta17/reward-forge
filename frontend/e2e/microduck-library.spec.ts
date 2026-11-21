import { expect, test } from "@playwright/test";

const duck = {
  id: "pol_duck", slug: "duck-kick", name: "Kick a ball", task_summary: "Kick a simulated ball with the left foot.",
  environment: { id: "Microduck-kick", revision: "pinned" }, algorithm: { id: "PPO", revision: "upstream" }, visibility: "private", verification_status: "reference",
  latest_revision: {
    id: "rev_duck", version: 1, evidence_provenance: "microduck_local_rehearsal",
    upstream: { repo: "pollen-robotics/microduck-policies", revision: "pinned-hub-sha", file: "ball_kick_left.onnx", url: "https://huggingface.co/pollen-robotics/microduck-policies", license: "Apache-2.0" },
    preview: { replay_url: "/videos/duck.mp4", thumbnail_url: "/videos/duck.jpg" },
    evaluation: { estimate: 1, primary_metric: "upright_fraction", threshold: .9, gate_decision: "inconclusive", completed_seeds: 5, planned_seeds: 5, protocol_revision: "microduck-bam-rehearsal-v1", confidence_interval: { lower: .98, upper: 1, level: 0 } },
    run_plan: { evaluation: { max_steps: 400 } }, seed_set: [11, 23, 37, 41, 59],
    source: { experiment_id: "duck", run_id: "duck", checkpoint_path: "duck.zip", config_hash: "cfg_duck", git_revision: "pinned", reward_revision: "posture-diagnostic-v1" },
    model: { format: "microduck-onnx-package", framework: "ONNX Runtime", framework_version: "1.30.0" },
    spaces: { observation: "Box(61,)", action: "Box(14,)", action_meanings: ["servo targets"] },
    normalization: { observations: "baked in", rewards: "none", actions: "position offsets" },
    compatibility: { runtimes: ["MuJoCo + BAM"], onnx_status: "exported" }, known_limitations: ["Simulation only"], bundle: { contents: ["policies", "LICENSE"] },
  },
};

test("Microduck is a separate collection with silent looping imported previews", async ({ page }) => {
  // Collection pills only appear when more than one collection has items, so give Humanoid a policy too.
  const humanoid = { ...duck, id: "pol_humanoid", name: "Stand up", environment: { id: "Humanoid-v5", revision: "1.2.0" } };
  await page.route("**/api/policies?*", route => {
    const family = new URL(route.request().url()).searchParams.get("family");
    const items = family === "microduck" ? [duck] : family === "humanoid" ? [humanoid] : [];
    return route.fulfill({ json: { policies: items, total: items.length, facets: { environments: ["Humanoid-v5", "Microduck-kick", "CartPole-v1"] } } });
  });
  await page.route("**/api/policy-candidates?*", route => route.fulfill({ json: { candidates: [], total: 0 } }));
  await page.goto("/policies", { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Microduck", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Kick a ball" })).toBeVisible();
  await expect(page.getByText("Imported · simulated", { exact: true })).toBeVisible();
  const video = page.locator(".policy-registry-row video");
  await expect(video).not.toHaveAttribute("controls");
  await expect(video).toHaveAttribute("autoplay", "");
  await expect(video).toHaveAttribute("loop", "");
  // A one-item collection needs no search or filters.
  await expect(page.locator(".policy-registry__filter-field")).toHaveCount(0);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
});

test("Microduck detail credits upstream and describes posture as a diagnostic", async ({ page }) => {
  await page.route("**/api/policies/pol_duck", route => route.fulfill({ json: duck }));
  await page.route("**/api/policies/pol_duck/evaluations", route => route.fulfill({ json: { evaluations: [] } }));
  await page.goto("/policies/pol_duck", { waitUntil: "domcontentloaded" });
  await expect(page.getByRole("heading", { name: "Kick a ball", exact: true })).toBeVisible();
  await expect(page.getByText("Imported · simulated", { exact: true })).toBeVisible();
  // Evidence sections are collapsed disclosures; open them to read their contents.
  await page.locator("details").evaluateAll((els) => els.forEach((el) => ((el as HTMLDetailsElement).open = true)));
  await expect(page.getByText("Observed seed range", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Original policies" })).toHaveAttribute("href", duck.latest_revision.upstream.url);
  await expect(page.getByRole("link", { name: "Fork experiment" })).toHaveCount(0);
  await expect(page.getByText("Microduck ONNX package", { exact: true })).toBeVisible();
  await expect(page.getByText("Exploratory", { exact: true })).toBeVisible();
});

test('local residual detail exposes the budget and missing improvement evidence', async ({ page }) => {
  const residual = { ...duck, name: 'Steady stance · local remix', latest_revision: {
    ...duck.latest_revision,
    model: { ...duck.latest_revision.model, format: 'microduck-residual-package' },
    run_plan: { ...duck.latest_revision.run_plan, training: { total_timesteps: 8192 } },
  } };
  await page.route('**/api/policies/pol_duck', route => route.fulfill({ json: residual }));
  await page.route('**/api/policies/pol_duck/evaluations', route => route.fulfill({ json: { evaluations: [] } }));
  await page.goto('/policies/pol_duck', { waitUntil: "domcontentloaded" });
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  await page.locator('details').evaluateAll((els) => els.forEach((el) => ((el as HTMLDetailsElement).open = true)));
  await expect(page.getByText('Local residual PPO · 8,192 steps', { exact: true })).toBeVisible();
  await expect(page.getByText(/no demonstrated improvement over the base policy/)).toBeVisible();
});
