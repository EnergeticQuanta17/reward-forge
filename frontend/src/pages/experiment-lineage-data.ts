import { API_BASE } from "@/lib/backend";

export type LineageStatus = "draft" | "queued" | "running" | "completed" | "failed" | "stopped" | "missing";
export type LineageRelation = "root" | "fork" | "ablation";

export type ConfigChange = { path: string; before: unknown; after: unknown };

export type LineageNode = {
  id: string;
  parent_id: string | null;
  root_id: string;
  relation: LineageRelation;
  legacy: boolean;
  session_id?: string | null;
  source_policy_id?: string | null;
  ablation_study_id?: string | null;
  name: string;
  hypothesis: string;
  environment_id: string;
  algorithm_id: string;
  config_snapshot: Record<string, unknown>;
  config_hash: string;
  change_set: ConfigChange[];
  status: LineageStatus;
  evaluation?: {
    primary_metric: string;
    estimate: number | null;
    gate_decision: string;
    seed_count: number | null;
  } | null;
  created_at: string;
  updated_at: string;
};

export type AblationStudy = {
  id: string;
  name: string;
  hypothesis: string;
  baseline_node_id: string;
  root_id: string;
  parameter_path: string;
  values: Array<string | number | boolean | null>;
  fixed_controls: string[];
  variant_node_ids: string[];
  created_at: string;
};

export type LineageTree = { nodes: LineageNode[]; studies: AblationStudy[] };

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: string } | null;
    throw new Error(body?.detail ?? `Lineage service returned ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function getLineageTree(signal?: AbortSignal): Promise<LineageTree> {
  return readJson<LineageTree>(await fetch(`${API_BASE}/api/experiment-lineage`, { signal }));
}

export async function createLineageRoot(payload: {
  name: string;
  hypothesis: string;
  environment_id: string;
  algorithm_id: string;
  config_snapshot: Record<string, unknown>;
  source_policy_id?: string | null;
}): Promise<LineageNode> {
  return readJson<LineageNode>(await fetch(`${API_BASE}/api/experiment-lineage/roots`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }));
}

export async function getLineageNode(nodeId: string, signal?: AbortSignal): Promise<LineageNode & { ancestor_ids?: string[]; child_ids?: string[] }> {
  return readJson<LineageNode & { ancestor_ids?: string[]; child_ids?: string[] }>(await fetch(`${API_BASE}/api/experiment-lineage/${nodeId}`, { signal }));
}

export async function createLineageBranch(nodeId: string, payload: { name: string; hypothesis: string; config_snapshot: Record<string, unknown> }): Promise<LineageNode> {
  return readJson<LineageNode>(await fetch(`${API_BASE}/api/experiment-lineage/${nodeId}/branches`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }));
}

export async function createAblationStudy(payload: {
  name: string;
  hypothesis: string;
  baseline_node_id: string;
  parameter_path: string;
  values: Array<string | number | boolean>;
}): Promise<AblationStudy> {
  return readJson<AblationStudy>(await fetch(`${API_BASE}/api/ablation-studies`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }));
}

export function nodeDepth(node: LineageNode, byId: Map<string, LineageNode>): number {
  let depth = 0;
  let parentId = node.parent_id;
  const seen = new Set<string>();
  while (parentId && byId.has(parentId) && !seen.has(parentId)) {
    seen.add(parentId);
    depth += 1;
    parentId = byId.get(parentId)?.parent_id ?? null;
  }
  return depth;
}

export function formatChangePath(path: string): string {
  return path.split(".").at(-1)?.replaceAll("_", " ") ?? path;
}

export function formatValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}
