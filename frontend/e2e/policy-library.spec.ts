import { expect, test } from "@playwright/test";

const promotedPolicy = {
  id: "pol_60a89c18b19e",
  slug: "cartpole-balance-reference",
  name: "CartPole balance reference",
  task_summary: "Balance the pole for at least 195 steps across five held-out seeds.",
  environment: { id: "CartPole-v1", revision: "gymnasium-1.2.0" },
  algorithm: { id: "DQN", revision: "sb3-2.7.0" },
  visibility: "private",
  verification_status: "verified",
  created_at: "2026-09-28T09:30:00Z",
  updated_at: "2026-09-28T09:30:00Z",
  latest_revision: {
    id: "rev_38f17e65139f",
    version: 1,
    promoted_at: "2026-09-28T09:30:00Z",
    source: {
      experiment_id: "exp_cartpole_control",
      run_id: "run_five_seed_reference",
      checkpoint_path: "DQN_CartPole-v1_2026-07-18_DQN_sessioni.zip",
      config_hash: "cfg_71d94ce",
      git_revision: "c9fd2a2",
      reward_revision: "balance-v0.1.0",
    },
    model: { format: "stable-baselines3-zip", framework: "Stable-Baselines3", framework_version: "2.7.0" },
    spaces: {
      observation: "Box([-4.8, -inf, -0.418, -inf], [4.8, inf, 0.418, inf], (4,), float32)",
      action: "Discrete(2)",
      action_meanings: ["push left", "push right"],
    },
    normalization: { observations: "none", rewards: "none", actions: "native discrete" },
    seed_set: [11, 23, 37, 41, 59],
    evaluation: {
      gate_decision: "passed",
      primary_metric: "mean_episode_return",
      estimate: 212.7,
      confidence_interval: { lower: 203.1, upper: 222.3, level: 0.95 },
      threshold: 195,
      planned_seeds: 5,
      completed_seeds: 5,
      protocol_revision: "cartpole-balance-gate-v1",
      evaluated_at: "2026-09-28T09:30:00Z",
    },
    compatibility: {
      runtimes: ["Python 3.10", "Stable-Baselines3 2.7", "Gymnasium 1.2"],
      onnx_status: "not_exported",
    },
    known_limitations: [
      "Evaluated only on CartPole-v1 state observations.",
      "ONNX export is not available for this revision.",
    ],
    bundle: {
      format: "rl-studio-reproducibility-zip-v1",
      contents: ["manifest.json", "evaluation.json", "README.md", "native checkpoint when available"],
    },
  },
};

const compiledPlan = {
  schema: "rl-studio-run-plan/v1",
  description: "Balance CartPole for at least 195 steps across five evaluation seeds.",
  environment: { id: "CartPole-v1", revision: "gymnasium-1.2.0" },
  algorithm: { id: "DQN", revision: "sb3-2.7.0" },
  training: { total_timesteps: 50000, hyperparameters: { learning_rate: 0.0001, buffer_size: 50000, batch_size: 32, gamma: 0.99, exploration_fraction: 0.1 } },
  evaluation: { protocol_revision: "cartpole-deterministic-v1", metric: "mean_episode_return", threshold: 195, seeds: [11, 23, 37, 41, 59], max_steps: 500, deterministic: true },
  compiler_notices: ["Environment fixed to CartPole-v1 for this release.", "DQN selected as the supported discrete-action baseline."],
  config_hash: "cfg_4c62edbb7510",
};

const reproducedEvaluation = {
  id: "eval_43f1c3991d42",
  artifact_id: promotedPolicy.id,
  revision_id: promotedPolicy.latest_revision.id,
  protocol_revision: "cartpole-deterministic-v1",
  environment_id: "CartPole-v1",
  algorithm_id: "DQN",
  threshold: 195,
  max_steps: 500,
  seeds: [11, 23],
  episodes: [
    { seed: 11, return: 210, length: 210, success: true, termination: "terminated", failure_label: null, replay_url: "/videos/eval-seed-11.mp4" },
    { seed: 23, return: 74, length: 74, success: false, termination: "terminated", failure_label: "pole_angle_limit" },
  ],
  mean_return: 142,
  success_rate: 0.5,
  failure_histogram: { pole_angle_limit: 1 },
  replay_url: "/videos/eval-seed-11.mp4",
  evaluated_at: "2026-09-28T12:00:00Z",
};

test("local humanoid detail shows its failed gate, recording and correct reproduction protocol", async ({ page }) => {
  const robot = { ...promotedPolicy, id: "pol_local_robot", name: "Finding balance", verification_status: "reference",
    environment: { id: "Humanoid-v5", revision: "1.2.0" }, algorithm: { id: "PPO", revision: "2.7.0" },
    latest_revision: { ...promotedPolicy.latest_revision, evidence_provenance: "local_training_evaluation",
      evaluation: { ...promotedPolicy.latest_revision.evaluation, gate_decision: "failed", threshold: 1000, protocol_revision: "humanoid-deterministic-v1" },
      preview: { replay_url: "/videos/robot.mp4", thumbnail_url: "/videos/robot.jpg" },
    },
  };
  await page.route("**/api/policies/pol_local_robot", route => route.fulfill({ json: robot }));
  await page.route("**/api/policies/pol_local_robot/evaluations", route => route.fulfill({ json: { evaluations: [] } }));
  await page.goto("/policies/pol_local_robot", { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Expand all" }).click();
  await expect(page.getByText("Early checkpoint", { exact: true })).toBeVisible();
  await expect(page.locator(".policy-detail-metrics").getByText("Did not pass", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Recorded policy evaluation")).toHaveAttribute("src", /robot.mp4$/);
  await expect(page.locator(".policy-protocol-strip")).toContainText("humanoid-deterministic-v1");
  await expect(page.getByRole("link", { name: "Fork experiment" })).toHaveCount(0);
});

test("policy library waits for a server-evaluated checkpoint rather than promoting a fixed reference", async ({ page }) => {
  await page.route("**/api/policies**", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ json: { policies: [], total: 0, facets: { environments: [] } } });
      return;
    }
    await route.fallback();
  });
  await page.route("**/api/policy-candidates**", (route) => route.fulfill({ json: { candidates: [], total: 0 } }));

  await page.goto("/policies", { waitUntil: "domcontentloaded" });

  await expect(page.getByRole("heading", { name: "Policy Library" })).toBeVisible();
  await expect(page.getByText("Watch a skill. Inspect the evidence. Take the policy.")).toBeVisible();
  await expect(page.getByRole("heading", { name: /Saved policies/ })).toBeVisible();
  await expect(page.getByText("No registered policies yet")).toBeVisible();
  await expect(page.getByRole("heading", { name: /Evaluated checkpoints/ })).toBeVisible();
  await expect(page.getByText("No evaluated checkpoints yet")).toBeVisible();
  await expect(page.getByRole("link", { name: "Open Reward Forge" })).toHaveAttribute("href", "/forge");
  await expect(page.getByRole("button", { name: "Promote checkpoint" })).toHaveCount(0);
});

test("policy library is honest and safe when persistence is unavailable", async ({ page }) => {
  await page.route("**/api/policies?*", (route) => route.abort("failed"));

  await page.goto("/policies", { waitUntil: "domcontentloaded" });

  await expect(page.getByText("Policy service unavailable")).toBeVisible();
  await expect(page.getByText(/Promotion is disabled until the local backend reconnects/i)).toBeVisible();
  await expect(page.getByRole("button", { name: "Register policy" })).toHaveCount(0);
});

test("describe behavior explains every inferred option before continuing", async ({ page }) => {
  await page.route("**/api/policies?*", (route) => route.fulfill({ json: { policies: [] } }));
  await page.route("**/api/run-plans/compile", async (route) => {
    expect(route.request().postDataJSON()).toMatchObject({ seeds: [11, 23, 37, 41, 59] });
    await route.fulfill({ json: compiledPlan });
  });

  await page.goto("/policies", { waitUntil: "domcontentloaded" });
  await page.locator(".policy-advanced > summary").click();
  await page.getByLabel("Behavior description").fill("Balance CartPole for at least 195 steps across five evaluation seeds.");
  await page.getByRole("button", { name: "Compile run plan" }).click();

  await expect(page.getByRole("heading", { name: "Review the canonical plan" })).toBeVisible();
  await expect(page.locator(".policy-compiler__result").getByText("CartPole-v1", { exact: true })).toBeVisible();
  await expect(page.getByText("DQN", { exact: true })).toBeVisible();
  await expect(page.getByText("50,000 steps", { exact: true })).toBeVisible();
  await expect(page.getByText("Pass at 195 return", { exact: true })).toBeVisible();
  await expect(page.getByText("Seeds 11, 23, 37, 41, 59", { exact: true })).toBeVisible();
  await expect(page.getByText("Environment fixed to CartPole-v1 for this release.")).toBeVisible();
  await expect(page.getByRole("link", { name: "Open experiment with this plan" })).toHaveAttribute("href", "/experiments?runPlan=cfg_4c62edbb7510");
});

test("policy library has no document-level overflow on mobile", async ({ page }) => {
  // Filters only appear for longer lists, so mock enough policies to need them.
  const many = Array.from({ length: 8 }, (_, index) => ({ ...promotedPolicy, id: `pol_m${index}`, name: `Balance policy ${index}`, slug: `balance-policy-m${index}` }));
  await page.route("**/api/policies?*", (route) => route.fulfill({ json: { policies: many, total: many.length } }));
  await page.route("**/api/policy-checkpoints?*", (route) => route.fulfill({ json: { checkpoints: [], total: 0, limit: 12, offset: 0 } }));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/policies", { waitUntil: "domcontentloaded" });

  await expect(page.getByRole("heading", { name: "Policy Library" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Filters" })).toBeVisible();
  await expect(page.getByLabel("Evidence")).toBeHidden();
  await page.getByRole("button", { name: "Filters" }).click();
  await expect(page.getByLabel("Evidence")).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
});

test("saved policy registry searches and pages a larger collection", async ({ page }) => {
  const collection = Array.from({ length: 15 }, (_, index) => ({
    ...promotedPolicy,
    id: `pol_${index + 1}`,
    name: `Balance policy ${index + 1}`,
    slug: `balance-policy-${index + 1}`,
    verification_status: index % 2 === 0 ? "verified" : "reference",
  }));
  await page.route("**/api/policies?*", (route) => {
    const params = new URL(route.request().url()).searchParams;
    const query = (params.get("query") ?? "").toLowerCase();
    const verification = params.get("verification") ?? "";
    const matched = collection.filter((policy) => policy.name.toLowerCase().includes(query) && (!verification || policy.verification_status === verification));
    const offset = Number(params.get("offset") ?? 0);
    const limit = Number(params.get("limit") ?? 12);
    return route.fulfill({ json: { policies: matched.slice(offset, offset + limit), total: matched.length, limit, offset, facets: { environments: ["CartPole-v1"] } } });
  });
  await page.route("**/api/policy-checkpoints?*", (route) => route.fulfill({ json: { checkpoints: [], total: 0, limit: 12, offset: 0 } }));
  await page.route("**/api/policy-candidates?*", (route) => route.fulfill({ json: { candidates: [], total: 0 } }));
  await page.goto("/policies", { waitUntil: "domcontentloaded" });

  await page.getByRole("button", { name: "All policies", exact: true }).click();
  await expect(page.getByRole("heading", { name: /Saved policies/ })).toBeVisible();
  await expect(page.locator(".policy-registry-row")).toHaveCount(12);
  await page.getByRole("button", { name: "Next" }).click();
  await expect(page.locator(".policy-registry-row")).toHaveCount(3);
  await page.getByRole("textbox", { name: "Search saved policies" }).fill("policy 14");
  await expect(page.locator(".policy-registry-row")).toHaveCount(1);
  await expect(page.getByRole("link", { name: "Open Balance policy 14" })).toHaveAttribute("href", "/policies/pol_14");
  await page.getByRole("textbox", { name: "Search saved policies" }).fill("");
  await page.getByLabel("Evidence").selectOption("verified");
  await expect(page.locator(".policy-registry-row")).toHaveCount(8);
});

test("saved policy cards show real rollout media and an honest unavailable state", async ({ page }) => {
  const recorded = {
    ...promotedPolicy,
    latest_revision: {
      ...promotedPolicy.latest_revision,
      preview: {
        replay_url: "/videos/recorded-policy-rollout.mp4",
        thumbnail_url: "/videos/recorded-policy-rollout.jpg",
        evaluation: { mean_return: 9.8, threshold: 195, completed_seeds: 5, planned_seeds: 5, gate_decision: "failed" },
      },
    },
  };
  const withoutRecording = { ...promotedPolicy, id: "pol_without_recording", name: "Policy without recording" };
  await page.route("**/api/policies?*", (route) => route.fulfill({ json: {
    policies: [recorded, withoutRecording], total: 2, limit: 12, offset: 0,
    facets: { environments: ["CartPole-v1"] },
  } }));
  await page.route("**/api/policy-candidates?*", (route) => route.fulfill({ json: { candidates: [], total: 0 } }));
  await page.goto("/policies", { waitUntil: "domcontentloaded" });

  const recordedCard = page.locator(".policy-registry-row").filter({ hasText: "CartPole balance reference" });
  await expect(recordedCard.getByLabel("Rollout preview for CartPole balance reference")).toBeVisible();
  await expect(recordedCard.locator("video")).toHaveAttribute("src", "/backend/videos/recorded-policy-rollout.mp4");
  await expect(recordedCard.locator("video")).toHaveAttribute("poster", "/backend/videos/recorded-policy-rollout.jpg");
  await expect(recordedCard.getByText("Did not pass", { exact: true })).toBeVisible();
  await expect(recordedCard.getByRole("link", { name: "Open CartPole balance reference" })).toBeVisible();
  await expect(recordedCard.getByText("212.7", { exact: true })).toHaveCount(0);

  const unavailableCard = page.locator(".policy-registry-row").filter({ hasText: "Policy without recording" });
  await expect(unavailableCard.getByText("Preview unavailable")).toBeVisible();
  await expect(unavailableCard.locator("video")).toHaveCount(0);
});

test("evaluated checkpoint inbox exposes failed and eligible runs", async ({ page }) => {
  await page.route("**/api/policies?*", (route) => route.fulfill({ json: { policies: [], total: 0, facets: { environments: [] } } }));
  await page.route("**/api/policy-candidates?*", (route) => {
    const status = new URL(route.request().url()).searchParams.get("status") ?? "";
    const all = [
      { id: "cand_failed", status: "failed", run_id: "run_failed", checkpoint_id: "ckpt_failed", checkpoint_digest: "abc", source: { environment_id: "CartPole-v1", algorithm_name: "DQN" }, evaluation: { estimate: 9.8, completed_seeds: 5, planned_seeds: 5 } },
      { id: "cand_eligible", status: "eligible", run_id: "run_eligible", checkpoint_id: "ckpt_eligible", checkpoint_digest: "def", source: { environment_id: "CartPole-v1", algorithm_name: "DQN" }, evaluation: { estimate: 205, completed_seeds: 5, planned_seeds: 5 } },
    ];
    // Result filters only appear for longer lists, so pad the inbox with still-running evaluations.
    const running = Array.from({ length: 5 }, (_, index) => ({ id: `cand_running_${index}`, status: "running", run_id: `run_running_${index}`, checkpoint_id: `ckpt_running_${index}`, checkpoint_digest: "000", source: { environment_id: "CartPole-v1", algorithm_name: "DQN" }, evaluation: null }));
    const everything = [...all, ...running];
    const candidates = status ? everything.filter((item) => item.status === status) : everything;
    return route.fulfill({ json: { candidates, total: candidates.length } });
  });
  await page.goto("/policies", { waitUntil: "domcontentloaded" });

  await expect(page.locator(".policy-candidate-row")).toHaveCount(7);
  await expect(page.getByRole("link", { name: "Review candidate from run_failed" })).toHaveAttribute("href", "/policies?candidate=cand_failed");
  await page.getByLabel("Result").selectOption("eligible");
  await expect(page.locator(".policy-candidate-row")).toHaveCount(1);
  await expect(page.getByText("run_eligible", { exact: false })).toBeVisible();
});

test("stored checkpoint archive distinguishes legacy files and opens a server evaluation", async ({ page }) => {
  await page.route("**/api/policies?*", (route) => route.fulfill({ json: { policies: [], total: 0, facets: { environments: [] } } }));
  await page.route("**/api/policy-candidates?*", (route) => route.fulfill({ json: { candidates: [], total: 0 } }));
  await page.route("**/api/policy-checkpoints?*", (route) => route.fulfill({ json: { total: 2, limit: 12, offset: 0, checkpoints: [
    { filename: "old-model.zip", size_bytes: 2048, modified_at: "2026-09-30T00:00:00Z", evidence_status: "legacy_without_run_evidence", checkpoint_id: null, run_id: null, environment_id: null, algorithm_id: null, registered_policy_id: null },
    { filename: "saved-dqn.zip", size_bytes: 4096, modified_at: "2026-10-01T00:00:00Z", evidence_status: "saved_with_run_identity", checkpoint_id: "ckpt_valid", run_id: "run_valid", environment_id: "CartPole-v1", algorithm_id: "DQN", registered_policy_id: null },
  ] } }));
  await page.route("**/api/policy-candidates", async (route) => {
    expect(route.request().postDataJSON()).toEqual({ checkpoint_id: "ckpt_valid" });
    await route.fulfill({ status: 201, json: { id: "cand_valid", status: "failed" } });
  });
  await page.route("**/api/policy-candidates/cand_valid", (route) => route.fulfill({ json: {
    id: "cand_valid", status: "failed", checkpoint_id: "ckpt_valid", checkpoint_digest: "digest", run_id: "run_valid",
    source: { environment_id: "CartPole-v1", algorithm_name: "DQN" },
    evaluation: { estimate: 10, threshold: 195, completed_seeds: 5, planned_seeds: 5, gate_decision: "failed", protocol_revision: "cartpole-deterministic-v1", episodes: [] },
  } }));
  await page.goto("/policies", { waitUntil: "domcontentloaded" });

  await page.locator(".policy-advanced > summary").click();
  await expect(page.getByRole("heading", { name: /Stored model files/ })).toBeVisible();
  await expect(page.getByText("old-model.zip")).toBeVisible();
  await expect(page.getByText("No verified run identity")).toBeVisible();
  await expect(page.getByRole("link", { name: "Download old-model.zip" })).toHaveAttribute("href", "/backend/api/policy-checkpoints/old-model.zip/download");
  await page.getByRole("button", { name: "Evaluate 5 seeds" }).click();
  await expect(page).toHaveURL(/\/policies\?candidate=cand_valid$/);
  await expect(page.getByRole("heading", { name: "Review policy candidate" })).toBeVisible();
});

test("policy detail keeps evidence, lineage, compatibility, download, and fork together", async ({ page }) => {
  await page.route(`**/api/policies/${promotedPolicy.id}`, (route) => route.fulfill({ json: promotedPolicy }));
  await page.route(`**/api/policies/${promotedPolicy.id}/evaluations`, (route) => route.fulfill({ json: { evaluations: [] } }));

  await page.goto(`/policies/${promotedPolicy.id}`, { waitUntil: "domcontentloaded" });

  await expect(page.getByRole("heading", { name: "CartPole balance reference" })).toBeVisible();
  await expect(page.getByText("Evidence verified", { exact: true })).toBeVisible();
  // Headline number is in the hero; the full evidence grid sits in a collapsed section.
  await expect(page.locator(".policy-hero").getByText("212.7", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Expand all" }).click();
  const metrics = page.locator(".policy-detail-metrics");
  await expect(metrics.getByText("212.7", { exact: true })).toBeVisible();
  await expect(metrics.getByText("203.1 – 222.3", { exact: true })).toBeVisible();
  await expect(metrics.getByText("5 / 5", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Lineage" })).toBeVisible();
  await expect(page.getByText("cfg_71d94ce", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Runtime compatibility" })).toBeVisible();
  await expect(page.getByText("ONNX not exported", { exact: true })).toBeVisible();
  await expect(page.getByText("Stable-Baselines3 ZIP remains the native format.")).toBeVisible();
  await expect(page.locator('img[src*="environment-previews"]')).toHaveCount(0);
  await expect(page.getByText("No recorded policy rollout attached")).toBeVisible();

  await expect(page.getByRole("link", { name: "Download bundle" })).toHaveAttribute(
    "href",
    `/backend/api/policies/${promotedPolicy.id}/bundle`,
  );
  await expect(page.getByRole("link", { name: "Fork experiment" })).toHaveAttribute(
    "href",
    `/experiments?forkPolicy=${promotedPolicy.id}`,
  );
});

test("policy detail reproduces and explains episode-level evidence", async ({ page }) => {
  await page.route(`**/api/policies/${promotedPolicy.id}`, (route) => route.fulfill({ json: promotedPolicy }));
  await page.route(`**/api/policies/${promotedPolicy.id}/evaluations`, async (route) => {
    if (route.request().method() === "POST") {
      await route.fulfill({ status: 201, json: reproducedEvaluation });
      return;
    }
    await route.fulfill({ json: { evaluations: [] } });
  });

  await page.goto(`/policies/${promotedPolicy.id}`, { waitUntil: "domcontentloaded" });
  await expect(page.getByRole("heading", { name: "Re-evaluate checkpoint" })).toBeVisible();
  await page.getByRole("button", { name: "Expand all" }).click();
  await expect(page.getByText("Runs the native checkpoint once per fixed seed with deterministic actions.")).toBeVisible();
  await page.getByRole("button", { name: `Run ${promotedPolicy.latest_revision.seed_set.length}-seed evaluation` }).click();

  await expect(page.getByText("142.0", { exact: true })).toBeVisible();
  await expect(page.getByText("50%", { exact: true })).toBeVisible();
  await expect(page.getByText("Seed 11", { exact: true })).toBeVisible();
  await expect(page.getByText("Seed 23", { exact: true })).toBeVisible();
  await expect(page.getByText("Passed", { exact: true })).toBeVisible();
  await expect(page.getByText("Pole angle limit", { exact: true })).toBeVisible();
  await expect(page.getByText("python -m scripts.rl_studio reevaluate", { exact: false })).toBeVisible();
});

test("policy detail flags a failed latest replay beside an older passed claim", async ({ page }) => {
  await page.route(`**/api/policies/${promotedPolicy.id}`, (route) => route.fulfill({ json: promotedPolicy }));
  await page.route(`**/api/policies/${promotedPolicy.id}/evaluations`, (route) => route.fulfill({ json: { evaluations: [reproducedEvaluation] } }));
  await page.goto(`/policies/${promotedPolicy.id}`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Expand all" }).click();

  await expect(page.getByText("Latest check failed")).toBeVisible();
  await expect(page.getByText("Failed recorded evaluation")).toBeVisible();
  await expect(page.getByText(/historical promotion result conflicts with the latest checkpoint check/i)).toBeVisible();
  await expect(page.locator('video[aria-label="Recorded policy evaluation"]')).toHaveAttribute("src", "/backend/videos/eval-seed-11.mp4");
});

test("missing policy detail offers a clear route back to the library", async ({ page }) => {
  await page.route("**/api/policies/missing", (route) => route.fulfill({ status: 404, json: { detail: "Policy missing not found" } }));

  await page.goto("/policies/missing", { waitUntil: "domcontentloaded" });

  await expect(page.getByRole("heading", { name: "Policy not found" })).toBeVisible();
  await expect(page.getByText("Policy missing not found")).toBeVisible();
  await expect(page.getByRole("link", { name: "Back to Policy Library" })).toHaveAttribute("href", "/policies");
});

// Test fixture: the shape of a Reward Forge promotion that recorded no checkpoint, model
// package, spaces, compatibility, or bundle contents. Values are fixtures, not run results.
const forgePromotedFixture = {
  id: "pol_forge_fixture",
  slug: "forge-fixture",
  name: "Forge fixture policy",
  task_summary: "Fixture: forge-promoted policy without packaging metadata.",
  environment: { id: "HalfCheetah-v5", revision: "gymnasium-1.2.0" },
  algorithm: { id: "PPO", revision: "sb3-2.7.0" },
  visibility: "private",
  verification_status: "exploratory",
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  latest_revision: {
    id: "rev_fixture",
    version: 1,
    promoted_at: "2026-01-01T00:00:00Z",
    seed_set: [42, 43],
    source: { checkpoint_digest: null, study_id: null, notes: "Fixture" },
    reward_terms: [{ name: "fixture_term", expression: "info[\"x_velocity\"]", weight: 1, intent: "Fixture" }],
    base_reward_mode: "replace",
    evaluation: { estimate: 1.25, primary_metric: "fixture fitness", threshold: 1, gate_decision: null, completed_seeds: 1, planned_seeds: 1, evaluation_episodes: 2, protocol_revision: "forge-search-v1", confidence_interval: null },
    provenance: { forge_id: "forge_fixture", candidate_id: "forge_fixture_c0" },
  },
};

test("forge-promoted policy without packaging metadata renders honest empty states", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.route(`**/api/policies/${forgePromotedFixture.id}`, (route) => route.fulfill({ json: forgePromotedFixture }));
  await page.route(`**/api/policies/${forgePromotedFixture.id}/evaluations`, (route) => route.fulfill({ json: { evaluations: [] } }));

  await page.goto(`/policies/${forgePromotedFixture.id}`, { waitUntil: "domcontentloaded" });

  await expect(page.getByRole("heading", { name: "Forge fixture policy" })).toBeVisible();
  await expect(page.getByText("Something went wrong")).toHaveCount(0);
  await page.getByRole("button", { name: "Expand all" }).click();
  await expect(page.locator(".policy-detail-metrics").getByText("1.25", { exact: true })).toBeVisible();
  await expect(page.getByText("Exploratory", { exact: true })).toBeVisible();
  await expect(page.getByText("This revision records no model package.")).toBeVisible();
  await expect(page.getByText("This revision records no checkpoint file, so it cannot be re-evaluated here.")).toBeVisible();
  await expect(page.getByRole("button", { name: /Run 2-seed evaluation/ })).toBeDisabled();
  await expect(page.getByText("None recorded for this revision.")).toBeVisible();
  await expect(page.locator(".policy-contract-list").getByText("forge_fixture", { exact: true })).toBeVisible();
  expect(errors).toEqual([]);
});
