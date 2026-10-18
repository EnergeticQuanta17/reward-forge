import { API_BASE } from "@/lib/backend";

export type ResearchProject = {
  id: string;
  name: string;
  description: string;
  root_ids: string[];
  created_at: string;
  updated_at: string;
};

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: string } | null;
    throw new Error(body?.detail ?? `Project service returned ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function listProjects(signal?: AbortSignal): Promise<ResearchProject[]> {
  const body = await readJson<{ projects: ResearchProject[] }>(await fetch(`${API_BASE}/api/projects`, { signal }));
  return body.projects;
}

export async function createProject(name: string, description: string): Promise<ResearchProject> {
  return readJson<ResearchProject>(await fetch(`${API_BASE}/api/projects`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, description }),
  }));
}

export async function assignProjectRoot(projectId: string, rootId: string): Promise<ResearchProject> {
  return readJson<ResearchProject>(await fetch(`${API_BASE}/api/projects/${projectId}/roots/${rootId}`, { method: "PUT" }));
}
