import { API_BASE } from "@/lib/backend";
import type { ForgeValidation } from "./forge/forge-data";

export type RevisionRef = { id: string; revision: string };

export type PolicyEvaluation = {
  gate_decision: "passed" | "failed" | "inconclusive";
  primary_metric: string;
  estimate: number;
  confidence_interval: { lower: number; upper: number; level: number };
  threshold: number;
  planned_seeds: number;
  completed_seeds: number;
  protocol_revision: string;
  evaluated_at: string;
};

export type PolicyRevision = {
  // Present on revisions promoted from a Reward Forge candidate.
  reward_terms?: { name: string; expression: string; weight: number; intent?: string | null }[];
  base_reward_mode?: "add" | "replace";
  provenance?: { forge_id?: string; candidate_id?: string; prompt_version?: string; llm_model?: string; study_id?: string | null };
  execution_start?: { source?: { git_revision?: string; dirty?: boolean; identity_sha256?: string }; runtime?: { dependencies?: Record<string, string> } };
  execution_identity?: { actual_timesteps?: number; effective_parameters?: Record<string, unknown> };
  evidence_provenance?: string;
  upstream?: { repo: string; revision: string; file: string; url: string; license: string };
  run_plan?: RunPlan & { environment_kwargs?: Record<string, unknown> };
  id: string;
  version: number;
  promoted_at: string;
  preview?: {
    replay_url?: string | null;
    thumbnail_url?: string | null;
    evaluation?: {
      mean_return: number;
      threshold: number;
      completed_seeds: number;
      planned_seeds: number;
      gate_decision: "passed" | "failed" | "inconclusive";
    } | null;
  };
  // Every lineage field is optional: Reward Forge promotions record only what the search run
  // actually produced (no experiment, config hash, or git revision of their own).
  source?: {
    study_id?: string | null;
    run_key?: string;
    checkpoint_digest?: string | null;
    experiment_id?: string;
    run_id?: string;
    checkpoint_path?: string;
    config_hash?: string;
    git_revision?: string;
    reward_revision?: string;
    notes?: string;
  };
  model?: { format: PolicyModelFormat; framework: string; framework_version: string | null };
  spaces?: { observation: string; action: string; action_meanings?: string[] };
  normalization?: { observations: string; rewards: string; actions: string };
  seed_set?: number[];
  evaluation?: Partial<Omit<PolicyEvaluation, "confidence_interval">> & {
    confidence_interval?: PolicyEvaluation["confidence_interval"] | null;
    evaluation_episodes?: number | null;
  } | null;
  compatibility?: { runtimes?: string[]; onnx_status?: "not_exported" | "exported" };
  known_limitations?: string[];
  bundle?: { format: string; contents: string[] };
  fitness?: { description?: string; direction?: string; aggregate?: string; per_step_expression?: string; success_threshold?: number | null } | null;
  score?: number | null;
  /** Reward Forge promotions: the run's multi-seed validation block (winner vs default reward). */
  validation_summary?: ForgeValidation | null;
};

export type PolicyModelFormat = "stable-baselines3-zip" | "rl-studio-sb3-package" | "microduck-onnx-package" | "microduck-residual-package";

export type PolicyArtifact = {
  id: string;
  slug: string;
  name: string;
  task_summary: string;
  environment: RevisionRef;
  algorithm: RevisionRef;
  visibility: "private";
  verification_status: "verified" | "reference" | "exploratory";
  created_at: string;
  updated_at: string;
  latest_revision: PolicyRevision;
};

export type PolicyCandidate = {
  id: string;
  status: "eligible" | "failed" | "inconclusive" | "running" | "not_evaluated";
  checkpoint_id: string;
  checkpoint_digest: string;
  run_id: string;
  source?: { environment_id?: string; algorithm_name?: string; [key: string]: unknown };
  environment?: RevisionRef;
  algorithm?: RevisionRef;
  evaluation?: Partial<PolicyEvaluation> & { episodes?: PolicyEpisode[] };
  gate?: { decision: "eligible" | "failed" | "inconclusive" | "running"; reason?: string };
};

export type SavedCheckpoint = {
  filename: string;
  size_bytes: number;
  modified_at: string;
  evidence_status: "saved_with_run_identity" | "legacy_without_run_evidence";
  checkpoint_id: string | null;
  run_id: string | null;
  environment_id: string | null;
  algorithm_id: string | null;
  registered_policy_id: string | null;
};

export type RunPlan = {
  schema: "rl-studio-run-plan/v1";
  description: string;
  environment: RevisionRef;
  algorithm: RevisionRef;
  training: {
    seed?: number;
    actual_timesteps?: number;
    total_timesteps: number;
    hyperparameters: Record<string, number>;
  };
  evaluation: {
    protocol_revision: string;
    metric: string;
    threshold: number;
    seeds: number[];
    max_steps: number;
    deterministic: boolean;
  };
  compiler_notices: string[];
  config_hash: string;
};

export function saveRunPlanForHandoff(plan: RunPlan): void {
  window.sessionStorage.setItem(`rlstudio.runPlan.${plan.config_hash}`, JSON.stringify(plan));
}

export function readRunPlanHandoff(configHash: string): RunPlan | null {
  try {
    const raw = window.sessionStorage.getItem(`rlstudio.runPlan.${configHash}`);
    if (!raw) return null;
    const plan = JSON.parse(raw) as RunPlan;
    return plan.schema === "rl-studio-run-plan/v1" && plan.config_hash === configHash ? plan : null;
  } catch {
    return null;
  }
}

export type PolicyEpisode = {
  trajectory_url?: string;
  trajectory_file?: string;
  trajectory_sha256?: string;
  seed: number;
  return: number;
  length: number;
  success: boolean;
  termination: "terminated" | "truncated" | "step_limit";
  failure_label: string | null;
  replay_url?: string;
};

export type ReproducedEvaluation = {
  id: string;
  artifact_id: string;
  revision_id: string;
  protocol_revision: string;
  environment_id: string;
  algorithm_id: string;
  threshold: number;
  max_steps: number;
  seeds: number[];
  episodes: PolicyEpisode[];
  mean_return: number;
  success_rate: number;
  failure_histogram: Record<string, number>;
  replay_url?: string | null;
  evaluated_at: string;
};

export type PolicyPromotionRequest = {
  slug: string;
  name: string;
  task_summary: string;
  environment: RevisionRef;
  algorithm: RevisionRef;
  source: NonNullable<PolicyRevision["source"]>;
  model: NonNullable<PolicyRevision["model"]>;
  spaces: NonNullable<PolicyRevision["spaces"]>;
  normalization: NonNullable<PolicyRevision["normalization"]>;
  seed_set: number[];
  evaluation: PolicyEvaluation;
  compatibility: NonNullable<PolicyRevision["compatibility"]>;
  known_limitations: string[];
};

export const referencePromotionCandidate: PolicyPromotionRequest = {
  slug: "cartpole-dqn-local-baseline",
  name: "CartPole DQN local baseline",
  task_summary: "Balance the pole for a mean return of at least 50 across five held-out seeds.",
  environment: { id: "CartPole-v1", revision: "gymnasium-1.2.0" },
  algorithm: { id: "DQN", revision: "sb3-2.7.0" },
  source: {
    experiment_id: "exp_cartpole_control",
    run_id: "run_five_seed_local_recheck",
    checkpoint_path: "DQN_CartPole-v1_2025-09-14_DQN_15df399b.zip",
    config_hash: "cfg_c22033203152",
    git_revision: "c9fd2a2",
    reward_revision: "balance-v0.1.0",
  },
  model: { format: "rl-studio-sb3-package", framework: "Stable-Baselines3", framework_version: "2.7.0" },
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
    estimate: 56.8,
    confidence_interval: { lower: 41.3, upper: 72.3, level: 0.95 },
    threshold: 50,
    planned_seeds: 5,
    completed_seeds: 5,
    protocol_revision: "cartpole-balance-gate-v1",
    evaluated_at: "2026-09-28T03:55:53Z",
  },
  compatibility: {
    runtimes: ["Python 3.10", "Stable-Baselines3 2.7", "Gymnasium 1.2"],
    onnx_status: "not_exported",
  },
  known_limitations: [
    "Evaluated only on CartPole-v1 state observations.",
    "One of five fixed-seed episodes finished below the 50-return target.",
    "ONNX export is not available for this revision.",
  ],
};

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: string } | null;
    throw new Error(body?.detail ?? `Policy service returned ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export type PolicyPage<T> = { items: T[]; total: number; limit: number; offset: number; facets?: { environments: string[] } };

export type PolicySearch = {
  family?: "" | "humanoid" | "microduck" | "baseline";
  latest_per_skill?: boolean;
  query?: string;
  environment?: string;
  verification?: "" | "verified" | "reference";
  sort?: "recent" | "name" | "performance";
  limit?: number;
  offset?: number;
};

export async function listPolicies(options: PolicySearch = {}, signal?: AbortSignal): Promise<PolicyPage<PolicyArtifact>> {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined && value !== "") params.set(key, String(value));
  }
  const response = await fetch(`${API_BASE}/api/policies${params.size ? `?${params}` : ""}`, { signal });
  const body = await readJson<{ policies: PolicyArtifact[]; total?: number; limit?: number; offset?: number; facets?: { environments: string[] } }>(response);
  return { items: body.policies, total: body.total ?? body.policies.length, limit: body.limit ?? options.limit ?? 24, offset: body.offset ?? options.offset ?? 0, facets: body.facets };
}

export async function listPolicyCandidates(options: { query?: string; status?: string; limit?: number; offset?: number } = {}, signal?: AbortSignal): Promise<PolicyPage<PolicyCandidate>> {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined && value !== "") params.set(key, String(value));
  }
  const response = await fetch(`${API_BASE}/api/policy-candidates${params.size ? `?${params}` : ""}`, { signal });
  const body = await readJson<{ candidates: PolicyCandidate[]; total?: number; limit?: number; offset?: number }>(response);
  return { items: body.candidates, total: body.total ?? body.candidates.length, limit: body.limit ?? options.limit ?? 24, offset: body.offset ?? options.offset ?? 0 };
}

export async function listPolicyCheckpoints(options: { query?: string; limit?: number; offset?: number } = {}, signal?: AbortSignal): Promise<PolicyPage<SavedCheckpoint>> {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined && value !== "") params.set(key, String(value));
  }
  const response = await fetch(`${API_BASE}/api/policy-checkpoints${params.size ? `?${params}` : ""}`, { signal });
  const body = await readJson<{ checkpoints: SavedCheckpoint[]; total: number; limit: number; offset: number }>(response);
  return { items: body.checkpoints, total: body.total, limit: body.limit, offset: body.offset };
}

export function checkpointDownloadUrl(filename: string): string {
  return `${API_BASE}/api/policy-checkpoints/${encodeURIComponent(filename)}/download`;
}

export async function getPolicyCandidate(candidateId: string, signal?: AbortSignal): Promise<PolicyCandidate> {
  const response = await fetch(`${API_BASE}/api/policy-candidates/${encodeURIComponent(candidateId)}`, { signal });
  return readJson<PolicyCandidate>(response);
}

export async function evaluateSavedCheckpoint(checkpointId: string): Promise<PolicyCandidate> {
  const response = await fetch(`${API_BASE}/api/policy-candidates`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ checkpoint_id: checkpointId }),
  });
  return readJson<PolicyCandidate>(response);
}

export async function promoteEvaluatedCandidate(input: {
  candidate_id: string;
  slug: string;
  name: string;
  task_summary: string;
}): Promise<PolicyArtifact> {
  const response = await fetch(`${API_BASE}/api/policies/promote`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  return readJson<PolicyArtifact>(response);
}

export async function promotePolicy(candidate: PolicyPromotionRequest): Promise<PolicyArtifact> {
  const response = await fetch(`${API_BASE}/api/policies/promote`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(candidate),
  });
  return readJson<PolicyArtifact>(response);
}

export async function getPolicy(policyId: string, signal?: AbortSignal): Promise<PolicyArtifact> {
  const response = await fetch(`${API_BASE}/api/policies/${policyId}`, { signal });
  return readJson<PolicyArtifact>(response);
}

export function policyBundleUrl(policyId: string): string {
  return `${API_BASE}/api/policies/${policyId}/bundle`;
}

export async function compileRunPlan(description: string): Promise<RunPlan> {
  const response = await fetch(`${API_BASE}/api/run-plans/compile`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ description, seeds: [11, 23, 37, 41, 59] }),
  });
  return readJson<RunPlan>(response);
}

export async function listPolicyEvaluations(policyId: string, signal?: AbortSignal): Promise<ReproducedEvaluation[]> {
  const response = await fetch(`${API_BASE}/api/policies/${policyId}/evaluations`, { signal });
  const body = await readJson<{ evaluations: ReproducedEvaluation[] }>(response);
  return body.evaluations;
}

export async function runPolicyEvaluation(policyId: string, seeds: number[], threshold: number, maxSteps = 500): Promise<ReproducedEvaluation> {
  const response = await fetch(`${API_BASE}/api/policies/${policyId}/evaluations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ seeds, threshold, max_steps: maxSteps }),
  });
  return readJson<ReproducedEvaluation>(response);
}

export function formatConfidence(evaluation: PolicyEvaluation): string {
  const radius = (evaluation.confidence_interval.upper - evaluation.confidence_interval.lower) / 2;
  return `${evaluation.estimate.toFixed(1)} ± ${radius.toFixed(1)}`;
}
