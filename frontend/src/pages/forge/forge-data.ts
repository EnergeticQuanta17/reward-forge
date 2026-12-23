import { useEffect } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { API_BASE } from "@/lib/backend";
import { useWebSocket } from "@/context/WebSocketContext";

// Types mirror backend/forge/models.py — keep them in sync when the Pydantic models change.

export type FitnessSpec = {
  description: string;
  per_step_expression: string;
  aggregate: "mean" | "max" | "min" | "sum" | "final";
  direction: "maximize" | "minimize";
  success_threshold?: number | null;
};

export type RewardTerm = {
  name: string;
  expression: string;
  weight: number;
  intent?: string;
};

export type RewardCandidateDraft = {
  label: string;
  strategy: string;
  base_reward_mode: "add" | "replace";
  terms: RewardTerm[];
  parent_candidate_id?: string | null;
};

export type GoalContractDraft = {
  interpretation: string;
  fitness: FitnessSpec;
  ambiguities: string[];
  candidates: RewardCandidateDraft[];
  training_timesteps?: number | null;
};

export type HackingFlag = {
  code: string;
  severity: "warn" | "high";
  evidence: string;
  values?: Record<string, unknown>;
};

export type TrainCurvePoint = {
  episode: number;
  shaped_return: number;
  fitness: number | null;
  length: number;
};

export type Diagnostics = {
  fitness_mean: number;
  fitness_std: number;
  success_rate?: number | null;
  env_return_mean: number;
  shaped_return_mean: number;
  episode_length_mean: number;
  termination_rate: number;
  term_share: Record<string, number>;
  train_curve: TrainCurvePoint[];
  flags: HackingFlag[];
};

export type JudgeVerdict = {
  alignment: number; // 0–10
  behavior_summary: string;
  matches_goal: boolean;
  concerns: string[];
  skipped?: string | null;
};

export type EvaluationEpisode = {
  seed?: number;
  return_env?: number;
  return_shaped?: number;
  fitness?: number;
  length?: number;
  terminated?: boolean;
  truncated?: boolean;
  action_stats?: Record<string, number>;
  term_sums?: Record<string, number>;
};

export type CandidateEvaluation = {
  seeds?: number[];
  episodes?: EvaluationEpisode[];
  fitness_mean?: number;
  fitness_std?: number;
  env_return_mean?: number;
  shaped_return_mean?: number;
  episode_length_mean?: number;
  termination_rate?: number;
  video_url?: string | null;
  replay_url?: string | null;
  keyframe_urls?: string[];
  keyframe_paths?: string[];
  [key: string]: unknown;
};

export type CandidateStatus = "draft" | "validating" | "queued" | "training" | "evaluated" | "invalid" | "failed";

export type RewardCandidate = {
  id: string;
  forge_id: string;
  generation: number;
  parent_id?: string | null;
  lineage_node_id?: string | null;
  label: string;
  strategy: string;
  base_reward_mode: "add" | "replace";
  terms: RewardTerm[];
  status: CandidateStatus;
  failure_reason?: string | null;
  policy_id?: string | null;
  job_ids: string[];
  session_ids: string[];
  evaluation?: CandidateEvaluation | null;
  diagnostics?: Diagnostics | null;
  flags: HackingFlag[];
  judge?: JudgeVerdict | null;
  score?: number | null;
  validation_errors: string[];
  created_at?: string;
  updated_at?: string;
};

export type CandidateVerdict = {
  candidate_id: string;
  verdict: "promising" | "hacking" | "weak" | "broken";
  reason: string;
};

export type ReflectionDraft = {
  analysis: string;
  per_candidate: CandidateVerdict[];
  next_candidates: RewardCandidateDraft[];
};

/** Stored reflections come back as a list with the generation attached. */
export type ReflectionRecord = ReflectionDraft & { generation: number; created_at?: string };

/** Accept the API list shape and the legacy `{ "<gen>": reflection }` map. */
export function normalizeReflections(
  value: ReflectionRecord[] | Record<string, ReflectionDraft> | null | undefined
): ReflectionRecord[] {
  if (!value) return [];
  if (Array.isArray(value)) return value;
  return Object.entries(value).map(([gen, r]) => ({ ...r, generation: Number(gen) }));
}

export type ConfidenceInterval = { lower: number; upper: number; level?: number; method?: string; unit?: string };

export type ConditionSummary = {
  /** Treatment only: the candidate the validation picked (from up to 2 finalists). */
  candidate_id?: string;
  finalists?: { candidate_id: string; label: string; search_score: number | null; validation_estimate: number | null }[];
  metric?: string;
  estimate: number | null;
  confidence_interval: ConfidenceInterval | null;
  independent_training_runs?: number;
  planned_training_runs?: number;
  evaluation_episodes?: number;
  per_training_seed?: { training_seed: number; estimate: number }[];
  failed_training_seeds?: number[];
  missing_training_seeds?: number[];
  issues?: string[];
  claim_ready?: boolean;
  limitations?: string[];
  video_url?: string | null;
};

export type ConditionComparison = {
  comparable: boolean;
  estimate: number | null;
  confidence_interval: ConfidenceInterval | null;
  paired_training_seeds: number;
  claim_ready: boolean;
  reason?: string;
  /** Which arm `validation.baseline` holds. Missing on early runs, where it is the default reward. */
  primary_arm?: string;
};

export type ForgeValidation = {
  baseline: ConditionSummary | null;
  treatment: ConditionSummary | null;
  comparison: ConditionComparison | null;
  created_at?: string;
};

export type ForgeStatus =
  | "drafting"
  | "draft"
  | "awaiting_approval"
  | "running"
  | "paused"
  | "validating"
  | "completed"
  | "failed"
  | "cancelled";

export type ForgeRecord = {
  id: string;
  goal: string;
  environment_id: string;
  algorithm_id: string;
  preset: "quick" | "standard" | "thorough";
  engine?: "agent" | "anthropic" | "fake";
  model_self_reported?: boolean;
  status: ForgeStatus;
  settings?: { candidate_count?: number; random_baseline_fitness?: number | null; [key: string]: unknown };
  current_generation: number;
  total_generations: number;
  llm_provider?: string;
  llm_model?: string;
  prompt_version?: string;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    cost_usd?: number | null;
  };
  error?: string | null;
  contract?: GoalContractDraft | null;
  candidates: RewardCandidate[];
  reflections: ReflectionRecord[];
  validation?: ForgeValidation | null;
  report?: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
};

/** Row returned by GET /api/forge (list view). */
export type ForgeSummary = {
  id: string;
  goal: string;
  environment_id: string;
  algorithm_id: string;
  preset: string;
  status: ForgeStatus;
  error?: string | null;
  engine?: string;
  llm_provider?: string;
  llm_model?: string;
  total_generations: number;
  current_generation: number;
  candidate_count: number;
  best_score: number | null;
  /** Multi-seed validation estimate for the winner; null until validation has run. */
  validated_score?: number | null;
  baseline_score?: number | null;
  validation_seeds?: number | null;
  claim_ready?: boolean | null;
  created_at: string;
  updated_at: string;
};

export type ForgeCapabilities = {
  provider: string;
  model: string;
  provider_ready: boolean;
  supported_envs?: Record<string, string>;
  supported_environments: string[];
  presets: Record<string, { candidates: number; generations: number; eval_episodes: number; validation_seeds: number }>;
  engines?: {
    agent: { connected: boolean; client: string | null };
    anthropic: { ready: boolean };
    fake: { ready: boolean };
  };
  anthropic_model?: string;
  search_timesteps?: Record<string, number>;
  validation_timesteps?: Record<string, number>;
  /** Live RQ worker count; null/absent when Redis is unreachable. */
  workers?: number | null;
  mcp_server_dir?: string;
};

export type DraftForgeRequest = {
  goal: string;
  environment_id: string;
  algorithm_id?: string;
  preset?: string;
  engine?: "agent" | "anthropic" | "fake";
  auto_start?: boolean;
};

export type AgentTask = {
  id: string;
  forge_id: string;
  kind: "contract" | "reflection" | "repair" | "judge";
  status: "pending" | "claimed" | "completed" | "expired" | "cancelled";
  system_prompt: string;
  user_prompt: string;
  json_schema: string;
  image_paths: string[];
  result?: string | null;
  error?: string | null;
  attempts: number;
  created_at: string;
  claimed_at?: string | null;
  completed_at?: string | null;
  claimed_by?: string | null;
  instructions?: string;
};

export type PatchContractRequest = {
  interpretation?: string;
  fitness?: FitnessSpec;
  candidates?: RewardCandidateDraft[];
};

type FastApiErrorItem = { loc?: (string | number)[]; msg?: string };

/** Turn a FastAPI error `detail` (string, object or 422 array) into readable text. */
export function formatApiDetail(detail: unknown): string | null {
  if (detail == null) return null;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((item: FastApiErrorItem | string) => {
      if (typeof item === "string") return item;
      const loc = (item.loc ?? []).filter((p) => p !== "body").join(".");
      return loc ? `${loc}: ${item.msg ?? "invalid"}` : item.msg ?? "invalid";
    });
    return parts.join("; ");
  }
  if (typeof detail === "object") {
    const obj = detail as Record<string, unknown>;
    if (typeof obj.message === "string") {
      const errs = Array.isArray(obj.errors) ? `: ${formatApiDetail(obj.errors)}` : "";
      return `${obj.message}${errs}`;
    }
    if (Array.isArray(obj.errors)) return formatApiDetail(obj.errors);
    return JSON.stringify(detail);
  }
  return String(detail);
}

export class ForgeApiError extends Error {
  status: number;
  detail: unknown;
  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    const message = formatApiDetail(body?.detail) ?? `Forge service returned ${response.status}`;
    throw new ForgeApiError(message, response.status, body?.detail);
  }
  return response.json() as Promise<T>;
}

const FETCH_TIMEOUT_MS = 10_000;

/** fetch with a timeout so a hung backend surfaces as an error instead of an endless spinner. */
async function fetch(input: string, init?: RequestInit): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    return await window.fetch(input, { ...init, signal: controller.signal });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") {
      throw new Error("Backend unreachable: the request timed out after 10 s.");
    }
    throw new Error("Backend unreachable. Is the server running on :8000?");
  } finally {
    clearTimeout(timer);
  }
}

export const ACTIVE_FORGE_STATUSES: ForgeRecord["status"][] = ["drafting", "running", "validating"];

export async function fetchForgeCapabilities(): Promise<ForgeCapabilities> {
  return readJson<ForgeCapabilities>(await fetch(`${API_BASE}/api/forge/capabilities`));
}

export async function fetchForges(): Promise<ForgeSummary[]> {
  return readJson<ForgeSummary[]>(await fetch(`${API_BASE}/api/forge`));
}

export async function fetchForge(id: string): Promise<ForgeRecord> {
  return readJson<ForgeRecord>(await fetch(`${API_BASE}/api/forge/${id}`));
}

export async function draftForge(payload: DraftForgeRequest): Promise<ForgeRecord> {
  return readJson<ForgeRecord>(
    await fetch(`${API_BASE}/api/forge/draft`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function patchContract(id: string, patch: PatchContractRequest): Promise<ForgeRecord> {
  return readJson<ForgeRecord>(
    await fetch(`${API_BASE}/api/forge/${id}/contract`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    })
  );
}

export async function startForge(id: string): Promise<{ status: string }> {
  return readJson<{ status: string }>(
    await fetch(`${API_BASE}/api/forge/${id}/start`, { method: "POST" })
  );
}

export async function pauseForge(id: string): Promise<{ status: string }> {
  return readJson<{ status: string }>(
    await fetch(`${API_BASE}/api/forge/${id}/pause`, { method: "POST" })
  );
}

export async function resumeForge(id: string): Promise<{ status: string }> {
  return readJson<{ status: string }>(
    await fetch(`${API_BASE}/api/forge/${id}/resume`, { method: "POST" })
  );
}

export async function cancelForge(id: string): Promise<{ status: string }> {
  return readJson<{ status: string }>(
    await fetch(`${API_BASE}/api/forge/${id}/cancel`, { method: "POST" })
  );
}

export async function deleteForge(id: string): Promise<{ status: string }> {
  return readJson<{ status: string }>(
    await fetch(`${API_BASE}/api/forge/${id}`, { method: "DELETE" })
  );
}

export async function promoteCandidate(
  forgeId: string,
  candidateId: string
): Promise<{ status: string; policy_id: string }> {
  return readJson<{ status: string; policy_id: string }>(
    await fetch(`${API_BASE}/api/forge/${forgeId}/candidates/${candidateId}/promote`, {
      method: "POST",
    })
  );
}

export async function fetchReportMarkdown(id: string): Promise<string> {
  const res = await fetch(`${API_BASE}/api/forge/${id}/report.md`);
  if (!res.ok) throw new Error("Could not fetch markdown report");
  return res.text();
}

export async function fetchShowcase(id: string): Promise<Record<string, unknown>> {
  return readJson<Record<string, unknown>>(await fetch(`${API_BASE}/api/forge/${id}/showcase`));
}

// React Query Hooks

export function useForgeCapabilities() {
  return useQuery({
    queryKey: ["forge-capabilities"],
    queryFn: fetchForgeCapabilities,
    staleTime: 60_000,
  });
}

export function useForges() {
  return useQuery({
    queryKey: ["forges"],
    queryFn: fetchForges,
    refetchInterval: 10_000,
  });
}

export function useDeleteForge() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => deleteForge(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["forges"] });
    },
  });
}

export function useForge(id: string | undefined) {
  const queryClient = useQueryClient();
  const { onMessage, offMessage, connectionState } = useWebSocket();

  useEffect(() => {
    if (!id) return;

    const handleMessage = (msg: { type: string; data: unknown }) => {
      if (msg.type === "forge_updated") {
        const updated = msg.data as ForgeRecord;
        if (updated && updated.id === id) {
          queryClient.setQueryData(["forge", id], (prev: ForgeRecord | undefined) => {
            if (!prev) return updated;
            return {
              ...prev,
              ...updated,
              candidates: updated.candidates || prev.candidates,
              reflections: updated.reflections || prev.reflections,
            };
          });
          queryClient.invalidateQueries({ queryKey: ["forges"] });
        }
      } else if (msg.type === "forge_candidate_updated") {
        const payload = (msg.data || {}) as { candidate?: RewardCandidate } & Partial<RewardCandidate>;
        const cand = (payload.candidate ?? payload) as RewardCandidate;
        if (cand && cand.id && cand.forge_id === id) {
          queryClient.setQueryData(["forge", id], (prev: ForgeRecord | undefined) => {
            if (!prev) return prev;
            const candidates = prev.candidates || [];
            const idx = candidates.findIndex((c) => c.id === cand.id);
            const nextList =
              idx >= 0
                ? [...candidates.slice(0, idx), cand, ...candidates.slice(idx + 1)]
                : [...candidates, cand];
            return { ...prev, candidates: nextList };
          });
        }
      } else if (msg.type === "forge_reflection") {
        const { forge_id, generation, reflection } = (msg.data || {}) as {
          forge_id?: string;
          generation?: number;
          reflection?: ReflectionDraft;
        };
        if (forge_id === id && generation != null && reflection) {
          queryClient.setQueryData(["forge", id], (prev: ForgeRecord | undefined) => {
            if (!prev) return prev;
            const others = normalizeReflections(prev.reflections).filter((r) => r.generation !== generation);
            const next = [...others, { ...reflection, generation }].sort((x, y) => x.generation - y.generation);
            return { ...prev, reflections: next };
          });
        }
      } else if (msg.type.startsWith("forge_task_")) {
        const data = (msg.data || {}) as { forge_id?: string };
        if (!data.forge_id || data.forge_id === id) {
          queryClient.invalidateQueries({ queryKey: ["forge", id] });
          queryClient.invalidateQueries({ queryKey: ["agent-tasks", id] });
        }
      }
    };

    onMessage(handleMessage);
    return () => {
      offMessage(handleMessage);
    };
  }, [id, onMessage, offMessage, queryClient]);

  return useQuery({
    queryKey: ["forge", id],
    queryFn: () => (id ? fetchForge(id) : Promise.reject(new Error("No ID"))),
    enabled: Boolean(id),
    // Fail fast: show the error state with a Retry button rather than a long spinner.
    retry: (count, err) => !(err instanceof ForgeApiError && err.status === 404) && count < 1,
    retryDelay: 1000,
    // WS pushes live updates; still poll while the forge is active so a dropped
    // event (or a dead socket that still looks connected) can never freeze the page.
    refetchInterval: (query) => {
      const status = (query.state.data as ForgeRecord | undefined)?.status;
      const active = !status || ACTIVE_FORGE_STATUSES.includes(status);
      if (active) return 2_500;
      return connectionState.isConnected ? false : 15_000;
    },
  });
}

export function useDraftForge() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (req: DraftForgeRequest) => draftForge(req),
    onSuccess: (data) => {
      queryClient.setQueryData(["forge", data.id], data);
      queryClient.invalidateQueries({ queryKey: ["forges"] });
    },
  });
}

export function usePatchContract(forgeId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (patch: PatchContractRequest) => patchContract(forgeId, patch),
    onSuccess: (data) => {
      queryClient.setQueryData(["forge", forgeId], data);
    },
  });
}

export function useStartForge(forgeId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => startForge(forgeId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["forge", forgeId] });
      queryClient.invalidateQueries({ queryKey: ["forges"] });
    },
  });
}

export function usePauseForge(forgeId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => pauseForge(forgeId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["forge", forgeId] });
    },
  });
}

export function useResumeForge(forgeId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => resumeForge(forgeId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["forge", forgeId] });
    },
  });
}

export function useCancelForge(forgeId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => cancelForge(forgeId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["forge", forgeId] });
      queryClient.invalidateQueries({ queryKey: ["forges"] });
    },
  });
}

export function usePromoteCandidate(forgeId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (candidateId: string) => promoteCandidate(forgeId, candidateId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["forge", forgeId] });
    },
  });
}

export async function fetchAgentTasks(forgeId?: string, status?: string): Promise<AgentTask[]> {
  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost";
  const url = new URL(`${API_BASE}/api/agent/tasks`, origin);
  if (forgeId) url.searchParams.set("forge_id", forgeId);
  if (status) url.searchParams.set("status", status);
  return readJson<AgentTask[]>(await fetch(url.toString()));
}

export function useAgentTasks(forgeId?: string, status?: string, enabled = true) {
  return useQuery({
    queryKey: ["agent-tasks", forgeId, status ?? "all"],
    queryFn: () => fetchAgentTasks(forgeId, status),
    enabled,
    // Poll only while some task is still open; WS forge_task_* events cover the rest.
    refetchInterval: (query) => {
      const tasks = query.state.data as AgentTask[] | undefined;
      if (!tasks) return 1500;
      return tasks.some((t) => t.status === "pending" || t.status === "claimed") ? 1500 : 10_000;
    },
    refetchIntervalInBackground: true,
  });
}
