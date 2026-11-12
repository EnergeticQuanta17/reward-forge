import { useEffect } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { API_BASE } from "@/lib/backend";
import { useWebSocket } from "@/context/WebSocketContext";

export type FitnessSpec = {
  description: string;
  per_step_expression: string;
  aggregate: "mean" | "max" | "min" | "sum" | "final";
  direction: "maximize" | "minimize";
  baseline_random_estimate?: number | null;
};

export type RewardTerm = {
  name: string;
  expression: string;
  weight: number;
  intent?: string | null;
  bounds?: [number, number] | null;
};

export type RewardCandidateDraft = {
  id?: string;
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
};

export type HackingFlag = {
  type?: string;
  code?: string;
  severity: "low" | "medium" | "high";
  description?: string;
  evidence?: string | Record<string, unknown>;
};

export type Diagnostics = {
  flags: HackingFlag[];
  per_term_sums?: Record<string, number>;
  per_term_contributions?: Record<string, number>;
  mean_abs_action?: number;
  sign_flip_rate?: number;
  reward_fitness_correlation?: number;
  episode_lengths?: number[];
  episode_length_mean?: number;
  fitness_mean?: number;
  fitness_std?: number;
  env_return_mean?: number;
  shaped_return_mean?: number;
  train_curve?: Array<Record<string, unknown>>;
  term_share?: Record<string, number>;
};

export type JudgeVerdict = {
  verdict: "aligned" | "ambiguous" | "misaligned";
  reasoning: string;
  behavior_summary: string;
  keyframe_observations: string[];
};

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
  policy_id?: string | null;
  status: "draft" | "queued" | "training" | "evaluated" | "failed" | "rejected";
  score?: number | null;
  env_return?: number | null;
  flags: HackingFlag[];
  diagnostics?: Diagnostics | null;
  judge_verdict?: JudgeVerdict | null;
  job_ids: string[];
  video_url?: string | null;
  keyframe_urls: string[];
  error?: string | null;
  failure_reason?: string | null;
};

export type CandidateVerdict = {
  candidate_id: string;
  verdict: "promising" | "flawed" | "hacking" | "stagnant";
  reason: string;
};

export type ReflectionDraft = {
  analysis: string;
  per_candidate: CandidateVerdict[];
  next_candidates: RewardCandidateDraft[];
};

export type ForgeRecord = {
  id: string;
  goal: string;
  environment_id: string;
  algorithm_id: string;
  preset: "quick" | "standard" | "thorough";
  engine?: "agent" | "anthropic" | "fake";
  model_self_reported?: boolean;
  status:
    | "drafting"
    | "awaiting_approval"
    | "running"
    | "paused"
    | "validating"
    | "completed"
    | "failed"
    | "cancelled";
  current_generation: number;
  total_generations: number;
  llm_provider?: string;
  llm_model?: string;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    cost_usd?: number | null;
  };
  error?: string | null;
  contract?: GoalContractDraft | null;
  candidates: RewardCandidate[];
  reflections: Record<string, ReflectionDraft>;
  validation?: {
    baseline_summary?: Record<string, unknown>;
    treatment_summary?: Record<string, unknown>;
    comparison?: Record<string, unknown>;
    verified_at?: string;
  } | null;
  report?: {
    headline?: string;
    executive_summary?: string;
    metrics_comparison?: Record<string, unknown>;
    ranked_candidates?: Record<string, unknown>[];
    diagnostics_summary?: Record<string, unknown>;
    winner?: Record<string, unknown>;
  } | null;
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
};

export type DraftForgeRequest = {
  goal: string;
  environment_id: string;
  algorithm_id?: string;
  preset?: string;
  engine?: "agent" | "anthropic" | "fake";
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

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail ?? `Forge service returned ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function fetchForgeCapabilities(): Promise<ForgeCapabilities> {
  return readJson<ForgeCapabilities>(await fetch(`${API_BASE}/api/forge/capabilities`));
}

export async function fetchForges(): Promise<ForgeRecord[]> {
  return readJson<ForgeRecord[]>(await fetch(`${API_BASE}/api/forge`));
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
        const cand = msg.data as RewardCandidate;
        if (cand && cand.forge_id === id) {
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
        const { forge_id, generation, reflection } = msg.data || {};
        if (forge_id === id && generation != null && reflection) {
          queryClient.setQueryData(["forge", id], (prev: ForgeRecord | undefined) => {
            if (!prev) return prev;
            return {
              ...prev,
              reflections: {
                ...(prev.reflections || {}),
                [String(generation)]: reflection,
              },
            };
          });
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
    // Fall back to polling every 15s if WS disconnected, otherwise rely on live WS updates
    refetchInterval: connectionState.isConnected ? false : 15_000,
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
  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8000";
  const url = new URL(`${API_BASE}/api/agent/tasks`, origin);
  if (forgeId) url.searchParams.set("forge_id", forgeId);
  if (status) url.searchParams.set("status", status);
  return readJson<AgentTask[]>(await fetch(url.toString()));
}

export function useAgentTasks(forgeId?: string, status?: string) {
  return useQuery({
    queryKey: ["agent-tasks", forgeId, status ?? "all"],
    queryFn: () => fetchAgentTasks(forgeId, status),
    refetchInterval: 1500,
    refetchIntervalInBackground: true,
  });
}
