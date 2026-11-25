import { useMemo, useState } from "react";
import { CheckCircle, Clock, MemoryStick, Ban } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { GpuEnvBadge } from "@/components/GpuEnvBadge";
import {
  GPU_SUITES,
  GpuEnvConfig,
  GpuSuiteId,
  formatInt,
  formatVram,
  formatWallClock,
  gpuSuiteOf,
  useGpuEnvCatalog,
} from "@/lib/gpuEnvs";
import { cn } from "@/lib/utils";

interface Props {
  query?: string;
  selectedId?: string | null;
  onSelect: (env: GpuEnvConfig) => void;
  /** Forge mode: envs with forge.supported=false are not selectable and show why. */
  forgeMode?: boolean;
  /** Compact layout for embedding inside other forms. */
  compact?: boolean;
  onCountChange?: (n: number) => void;
}

export function GpuEnvPicker({ query = "", selectedId, onSelect, forgeMode = false, compact = false }: Props) {
  const { data, isLoading, error } = useGpuEnvCatalog();
  const [suite, setSuite] = useState<GpuSuiteId | "all">("all");

  const q = query.trim().toLowerCase();
  const searched = useMemo(
    () => (data ?? []).filter((e) => !q || e.name.toLowerCase().includes(q) || e.id.toLowerCase().includes(q) || e.description.toLowerCase().includes(q)),
    [data, q]
  );
  const shown = searched.filter((e) => suite === "all" || gpuSuiteOf(e) === suite);

  if (isLoading) return <p className="text-sm text-muted-foreground">Loading GPU environments…</p>;
  if (error || !data) return <p className="text-sm text-muted-foreground">GPU environments unavailable: the backend catalog could not be loaded.</p>;

  return (
    <div className="space-y-3" data-testid="gpu-env-picker">
      <div className="flex flex-wrap items-center gap-2" role="group" aria-label="GPU environment suite">
        {[{ id: "all" as const, label: "All suites" }, ...GPU_SUITES].map((s) => {
          const n = s.id === "all" ? searched.length : searched.filter((e) => gpuSuiteOf(e) === s.id).length;
          return (
            <Button
              key={s.id}
              type="button"
              size="sm"
              variant={suite === s.id ? "default" : "outline"}
              className="h-7 text-xs"
              aria-pressed={suite === s.id}
              onClick={() => setSuite(s.id)}
            >
              {s.label} <span className="ml-1 opacity-70">{n}</span>
            </Button>
          );
        })}
      </div>

      <div className={cn("grid gap-3", compact ? "sm:grid-cols-2 lg:grid-cols-3" : "md:grid-cols-2 2xl:grid-cols-3")}>
        {shown.map((env) => {
          const wall = formatWallClock(env.gpu_backend);
          const blocked = forgeMode && !env.forge?.supported;
          const selected = selectedId === env.id;
          return (
            <div
              key={env.id}
              data-testid={`gpu-env-${env.id}`}
              className={cn(
                "flex flex-col gap-2 rounded-xl border bg-card p-4",
                selected ? "border-primary bg-primary/5 ring-1 ring-primary" : "border-border/80",
                blocked && "opacity-75"
              )}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold">{env.name}</p>
                  <p className="truncate font-mono text-[0.6875rem] text-muted-foreground">{env.id}</p>
                </div>
                <GpuEnvBadge />
              </div>
              <div className="flex flex-wrap gap-1.5">
                <Badge variant="secondary" className="text-xs">{GPU_SUITES.find((s) => s.id === gpuSuiteOf(env))?.label}</Badge>
                {env.difficulty && <Badge variant="outline" className="text-xs">{env.difficulty}</Badge>}
                <Badge variant="outline" className="text-xs">PPO only</Badge>
              </div>
              {!compact && <p className="line-clamp-3 text-xs leading-relaxed text-muted-foreground">{env.description}</p>}
              <dl className="space-y-1 text-xs">
                <div className="flex items-center gap-1.5 text-muted-foreground">
                  <Clock className="h-3 w-3 shrink-0" />
                  <dd className={wall.measured ? "text-foreground" : "italic"}>{wall.text}</dd>
                </div>
                <div className="flex items-center gap-1.5 text-muted-foreground" title={env.gpu_backend.vram_basis}>
                  <MemoryStick className="h-3 w-3 shrink-0" />
                  <dd>{formatVram(env.gpu_backend.vram_estimate_mb)}{env.gpu_backend.benchmarked ? " (measured)" : " (estimate)"}</dd>
                </div>
                <div className="text-muted-foreground">
                  Default {formatInt(env.gpu_backend.default_num_envs)} envs · {formatInt(env.gpu_backend.default_num_timesteps)} steps
                </div>
              </dl>
              {blocked ? (
                <div className="flex items-start gap-1.5 rounded-md border border-warning/30 bg-warning/10 p-2 text-xs text-muted-foreground">
                  <Ban className="mt-0.5 h-3 w-3 shrink-0 text-warning" />
                  <span>Not available for Reward Forge: {env.forge?.reason ?? "no forge support declared"}</span>
                </div>
              ) : (
                <Button type="button" size="sm" className="mt-auto" onClick={() => onSelect(env)}>
                  <CheckCircle className="mr-1 h-3 w-3" />
                  {selected ? "Selected" : "Select"}
                </Button>
              )}
            </div>
          );
        })}
      </div>
      {shown.length === 0 && <p className="text-sm text-muted-foreground">No GPU environments match.</p>}
    </div>
  );
}
