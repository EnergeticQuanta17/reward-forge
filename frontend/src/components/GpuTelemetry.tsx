import { useQuery } from "@tanstack/react-query";
import { API_BASE } from "@/lib/backend";

export interface GpuTelemetry {
  available: boolean;
  reason?: string;
  name?: string;
  utilization_pct?: number;
  memory_used_mb?: number;
  memory_total_mb?: number;
  memory_pct?: number | null;
  owner?: "training" | "judge" | "idle" | "unknown";
}

const OWNER_LABEL: Record<string, string> = {
  training: "training",
  judge: "local judge model",
  idle: "idle",
  unknown: "unknown",
};

/** Polls GET /api/gpu/telemetry every `intervalMs` while `active`; stops otherwise. */
export function useGpuTelemetry(active: boolean, intervalMs = 3000) {
  return useQuery<GpuTelemetry>({
    queryKey: ["gpu-telemetry"],
    enabled: active,
    refetchInterval: active ? intervalMs : false,
    retry: false,
    queryFn: async () => {
      const res = await fetch(`${API_BASE}/api/gpu/telemetry`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    },
  });
}

/** Compact live GPU readout: utilisation, VRAM and lock owner. Renders "unavailable" gracefully. */
export function GpuTelemetryWidget({ active }: { active: boolean }) {
  const { data, isError } = useGpuTelemetry(active);
  if (!active) return null;
  const unavailable = isError || (data && !data.available);
  return (
    <span className="font-mono text-[0.6875rem] text-muted-foreground" data-testid="gpu-telemetry" title={data?.name}>
      {!data && !isError
        ? "GPU …"
        : unavailable
          ? "GPU telemetry unavailable"
          : `GPU ${Math.round(data!.utilization_pct ?? 0)}% · VRAM ${((data!.memory_used_mb ?? 0) / 1024).toFixed(1)}/${((data!.memory_total_mb ?? 0) / 1024).toFixed(1)} GB · ${OWNER_LABEL[data!.owner ?? "unknown"]}`}
    </span>
  );
}
