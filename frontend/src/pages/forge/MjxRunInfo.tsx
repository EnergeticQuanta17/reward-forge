import { useEffect, useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { GpuTelemetryWidget } from "@/components/GpuTelemetry";
import { GpuEnvBadge } from "@/components/GpuEnvBadge";
import { useWebSocket } from "@/context/WebSocketContext";
import { MjxRunInfo, describeMjxRun, formatInt, isGpuEnvId, mjxInfoFromEvaluation } from "@/lib/gpuEnvs";
import type { ForgeRecord } from "./forge-data";

/** mjx run info from candidate evaluations (provenance only). Undefined when no candidate was trained with mjx. */
export function useMjxRunInfo(forge: ForgeRecord): MjxRunInfo | undefined {
  return useMemo(() => {
    for (const c of forge.candidates ?? []) {
      const info = mjxInfoFromEvaluation(c.evaluation as Record<string, unknown> | null | undefined);
      if (info) return info;
    }
    return undefined;
  }, [forge.candidates]);
}

/** Latest steps/s from live mjx `training_update` messages for this forge's training sessions. */
function useLiveMjxSps(forge: ForgeRecord, enabled: boolean): number | undefined {
  const { onMessage, offMessage } = useWebSocket();
  const [sps, setSps] = useState<number>();
  const sessionIds = useMemo(() => new Set((forge.candidates ?? []).flatMap((c) => c.session_ids ?? [])), [forge.candidates]);
  useEffect(() => {
    if (!enabled) return;
    const handler = (m: { type?: string; data?: Record<string, unknown> }) => {
      const d = m.data;
      if (m.type !== "training_update" || !d || d.backend !== "mjx") return;
      if (sessionIds.size && !sessionIds.has(String(d.session_id))) return;
      if (typeof d.steps_per_second === "number") setSps(d.steps_per_second);
    };
    onMessage(handler as never);
    return () => offMessage(handler as never);
  }, [enabled, sessionIds, onMessage, offMessage]);
  return sps;
}

/** Header chips for ForgeRun: backend badge, num_envs and steps/s (progress messages or provenance). */
export function MjxRunChips({ forge }: { forge: ForgeRecord }) {
  const info = useMjxRunInfo(forge);
  const isGpu = !!info || isGpuEnvId(forge.environment_id);
  const liveSps = useLiveMjxSps(forge, isGpu && forge.status === "running");
  if (!isGpu) return null;
  const sps = liveSps ?? info?.stepsPerS;
  return (
    <>
      <GpuEnvBadge />
      <Badge variant="outline" className="font-mono text-xs" data-testid="mjx-run-chip">
        mjx
        {info?.numEnvs != null && ` · ${formatInt(info.numEnvs)} envs`}
        {sps != null && ` · ${formatInt(sps)} steps/s`}
      </Badge>
      <GpuTelemetryWidget active={forge.status === "running"} />
    </>
  );
}

/** Report line: "Trained with mjx · N envs · X steps/s", provenance values only. */
export function MjxProvenanceLine({ forge }: { forge: ForgeRecord }) {
  const info = useMjxRunInfo(forge);
  if (!info) return null;
  return (
    <p className="px-1 text-xs text-muted-foreground" data-testid="mjx-provenance-line">
      {describeMjxRun(info)}
      {info.device ? ` · ${info.device}` : ""}
    </p>
  );
}
