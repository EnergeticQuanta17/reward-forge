import { useQuery } from "@tanstack/react-query";
import { API_BASE } from "@/lib/backend";

// Mirrors the `mujoco_gpu` environment configs served by GET /environments
// (backend/configs/environments/Brax-*.json, Playground-*.json).

export const GPU_CATEGORY_ID = "mujoco_gpu";
export const GPU_BADGE_LABEL = "GPU · MJX";
/** The mjx trainer backend implements PPO only. */
export const GPU_ALGORITHM = "PPO";

export type GpuSuiteId = "brax" | "locomotion" | "manipulation" | "dm_control_suite";

export const GPU_SUITES: { id: GpuSuiteId; label: string }[] = [
  { id: "brax", label: "Brax classics" },
  { id: "locomotion", label: "Playground locomotion" },
  { id: "manipulation", label: "Manipulation" },
  { id: "dm_control_suite", label: "dm_control" },
];

export interface GpuBackendInfo {
  suite: "brax" | "playground";
  name: string;
  group: GpuSuiteId | string;
  default_num_envs: number;
  default_num_timesteps: number;
  policy_obs_key?: string | null;
  control_dt?: number | null;
  benchmarked?: boolean;
  benchmark?: {
    num_envs?: number;
    env_steps_per_s?: number;
    peak_vram_mb?: number;
    source?: string;
    min_wall_clock_s_per_10M_steps?: number;
  };
  vram_estimate_mb?: number | null;
  vram_basis?: string;
  expected_wall_clock?: string | null;
  gymnasium_twin?: string | null;
}

export interface GpuEnvConfig {
  id: string;
  name: string;
  category: string;
  description: string;
  difficulty?: string;
  tags?: string[];
  max_episode_steps?: number | null;
  backend: "mjx";
  gpu: true;
  gpu_backend: GpuBackendInfo;
  observation_space?: { type?: string; shape?: number[]; dict_shapes?: Record<string, number[]> };
  action_space?: { type?: string; shape?: number[] };
  compatible_algorithms?: Record<string, { compatible: boolean; recommended: boolean; reason: string }>;
  forge: { supported: boolean; reason?: string; stateSchema?: string; defaultFitnessHint?: string };
}

/** Provenance of a finished mjx run (result["provenance"] / training_compute). */
export interface MjxProvenance {
  backend?: string;
  num_envs?: number;
  versions?: Record<string, string>;
  gpu?: { device?: string; platform?: string };
}

export function isGpuEnvId(id: string | null | undefined): boolean {
  return !!id && (id.startsWith("Brax-") || id.startsWith("Playground-"));
}

export function gpuSuiteOf(env: Pick<GpuEnvConfig, "gpu_backend">): GpuSuiteId {
  const g = env.gpu_backend?.group;
  return (GPU_SUITES.some((s) => s.id === g) ? g : "locomotion") as GpuSuiteId;
}

export function formatVram(mb: number | null | undefined): string {
  if (mb == null) return "VRAM not estimated";
  return mb >= 1024 ? `~${(mb / 1024).toFixed(1)} GB VRAM` : `~${Math.round(mb)} MB VRAM`;
}

/** Expected wall-clock exactly as the backend states it; "not benchmarked" when absent or unmeasured. */
export function formatWallClock(info: GpuBackendInfo | undefined): { text: string; measured: boolean } {
  const text = info?.expected_wall_clock?.trim();
  if (!text || !info?.benchmarked) return { text: "not benchmarked", measured: false };
  return { text, measured: true };
}

export function formatInt(n: number | null | undefined): string {
  return n == null ? "n/a" : Math.round(n).toLocaleString("en-US");
}

async function fetchGpuEnvs(): Promise<GpuEnvConfig[]> {
  const res = await fetch(`${API_BASE}/environments`);
  if (!res.ok) throw new Error(`GET /environments failed: HTTP ${res.status}`);
  const body = await res.json();
  const envs: GpuEnvConfig[] = body?.categories?.[GPU_CATEGORY_ID]?.environments ?? [];
  return envs.filter((e) => e.gpu && e.gpu_backend);
}

/** Catalog of GPU envs from the backend (empty when the backend is unreachable). */
export function useGpuEnvCatalog() {
  return useQuery({ queryKey: ["gpu-env-catalog"], queryFn: fetchGpuEnvs, staleTime: 5 * 60_000, retry: 1 });
}

export function useGpuEnv(id: string | null | undefined): GpuEnvConfig | undefined {
  const { data } = useGpuEnvCatalog();
  return id ? data?.find((e) => e.id === id) : undefined;
}

/** Run info for the mjx backend, read from provenance / progress values only. */
export interface MjxRunInfo {
  numEnvs?: number;
  stepsPerS?: number;
  device?: string;
}

/** Extract mjx run info from a candidate evaluation (forge_evaluation.json shape). Undefined if not an mjx run. */
export function mjxInfoFromEvaluation(ev: Record<string, unknown> | null | undefined): MjxRunInfo | undefined {
  if (!ev) return undefined;
  const tc = ev.training_compute as { trainer_backend?: string; n_envs?: number; steps_per_s?: number; device?: string } | undefined;
  const prov = ev.provenance as MjxProvenance | undefined;
  const isMjx = ev.trainer_backend === "mjx" || tc?.trainer_backend === "mjx" || prov?.backend === "brax_mjx";
  if (!isMjx) return undefined;
  return {
    numEnvs: tc?.n_envs ?? prov?.num_envs,
    stepsPerS: tc?.steps_per_s,
    device: tc?.device ?? prov?.gpu?.device,
  };
}

export function describeMjxRun(info: MjxRunInfo): string {
  const parts = ["Trained with mjx"];
  if (info.numEnvs != null) parts.push(`${formatInt(info.numEnvs)} envs`);
  if (info.stepsPerS != null) parts.push(`${formatInt(info.stepsPerS)} steps/s`);
  return parts.join(" · ");
}
