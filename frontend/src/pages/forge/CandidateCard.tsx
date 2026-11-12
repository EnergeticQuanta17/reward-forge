import { useState } from "react";
import { Crown, AlertTriangle, AlertOctagon, CornerDownRight, Film, Loader2, XCircle, Ban } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { StatusBadge, type StudioStatus } from "@/components/studio";
import { cn } from "@/lib/utils";
import { RewardCandidate } from "./forge-data";
import { backendAsset } from "@/lib/backend";
import { ResponsiveContainer, LineChart, Line, YAxis } from "recharts";

function toStudioStatus(status: string): StudioStatus {
  switch (status) {
    case "evaluated":
      return "completed";
    case "training":
    case "validating":
      return "running";
    case "queued":
      return "queued";
    case "failed":
    case "invalid":
      return "failed";
    default:
      return "draft";
  }
}

export function flagLabel(code: string) {
  return code.replace(/_/g, " ");
}

export function CandidateCard({
  candidate,
  isWinner,
  parentLabel,
  onClick,
}: {
  candidate: RewardCandidate;
  isWinner?: boolean;
  parentLabel?: string;
  onClick?: () => void;
}) {
  const [hovered, setHovered] = useState(false);

  const curve = candidate.diagnostics?.train_curve ?? [];
  const hasFitnessCurve = curve.some((p) => p.fitness != null);
  const sparklineData = curve.map((p) => ({ episode: p.episode, shaped: p.shaped_return, fitness: p.fitness }));

  const flags = candidate.flags ?? [];
  const hasHighSeverityFlag = flags.some((f) => f.severity === "high");
  const envReturn = candidate.evaluation?.env_return_mean ?? candidate.diagnostics?.env_return_mean;
  const fitnessStd = candidate.diagnostics?.fitness_std;
  const episodes = candidate.evaluation?.episodes?.length ?? 0;
  const keyframes = candidate.evaluation?.keyframe_urls ?? [];
  const videoUrl = candidate.evaluation?.video_url;
  const warnings = candidate.status !== "invalid" ? candidate.validation_errors ?? [] : [];

  return (
    <div
      role="button"
      tabIndex={0}
      onClick={onClick}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && onClick) {
          e.preventDefault();
          onClick();
        }
      }}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className={cn(
        "group relative flex flex-col justify-between rounded-xl border p-4 cursor-pointer transition-all hover:-translate-y-0.5 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary",
        isWinner
          ? "border-amber-400/60 bg-amber-400/[0.03] ring-1 ring-amber-400/40"
          : hasHighSeverityFlag || candidate.status === "invalid"
          ? "border-destructive/40 bg-destructive/[0.02]"
          : "border-border bg-card hover:border-primary/40"
      )}
    >
      {/* Top: label, parent, status */}
      <div className="space-y-2">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 space-y-1">
            <span className="block font-heading text-sm font-semibold leading-snug break-words">{candidate.label}</span>
            {isWinner && (
              <Badge
                variant="outline"
                className="gap-1 border-amber-500/50 bg-amber-400/10 text-amber-700 dark:text-amber-300 text-[0.65rem] font-mono"
              >
                <Crown className="size-3 fill-amber-400 text-amber-500" /> Best so far
              </Badge>
            )}
            {candidate.parent_id && (
              <span className="flex items-center gap-1 font-mono text-[0.65rem] text-muted-foreground" title={candidate.parent_id}>
                <CornerDownRight className="size-3" /> from {parentLabel ?? "unknown parent"}
              </span>
            )}
          </div>
          <StatusBadge status={toStudioStatus(candidate.status)} label={candidate.status} />
        </div>
        <p className="line-clamp-2 text-xs text-muted-foreground leading-relaxed">{candidate.strategy}</p>
      </div>

      {/* Center: score + state */}
      <div className="my-3 space-y-2">
        <div className="flex items-baseline justify-between">
          <div>
            <span className="font-mono text-xl font-bold tracking-tight">
              {candidate.score != null ? candidate.score.toFixed(1) : "—"}
            </span>
            {candidate.score != null && fitnessStd != null && episodes > 1 && (
              <span className="ml-1 font-mono text-xs text-muted-foreground">± {fitnessStd.toFixed(1)}</span>
            )}
            <span className="ml-1.5 text-[0.65rem] text-muted-foreground uppercase font-mono">Fitness</span>
          </div>
          {envReturn != null && candidate.status === "evaluated" && (
            <div className="text-right font-mono text-xs text-muted-foreground">
              Env: <span className="font-medium text-foreground">{envReturn.toFixed(1)}</span>
            </div>
          )}
        </div>

        {candidate.status === "training" ? (
          <div className="flex items-center gap-2 rounded bg-primary/10 px-3 py-2 text-xs font-mono text-primary">
            <Loader2 className="size-3.5 animate-spin shrink-0" />
            <span className="truncate">Training…</span>
          </div>
        ) : candidate.status === "queued" ? (
          <div className="flex items-center gap-2 rounded bg-muted/40 px-3 py-2 text-xs font-mono text-muted-foreground">
            <span className="size-2 rounded-full bg-amber-400 animate-pulse" />
            <span>Queued for a worker</span>
          </div>
        ) : candidate.status === "invalid" ? (
          <div className="rounded bg-destructive/10 p-2 text-[0.7rem] font-mono text-destructive space-y-0.5">
            <div className="flex items-center gap-1 font-semibold">
              <Ban className="size-3 shrink-0" /> Rejected by validator
            </div>
            <p className="line-clamp-3 text-muted-foreground">
              {(candidate.validation_errors ?? []).join("; ") || candidate.failure_reason || "Reward terms failed validation."}
            </p>
          </div>
        ) : candidate.status === "failed" ? (
          <div className="rounded bg-destructive/10 p-2 text-[0.7rem] font-mono text-destructive space-y-0.5">
            <div className="flex items-center gap-1 font-semibold">
              <XCircle className="size-3 shrink-0" /> {candidate.failure_reason === "Cancelled by user" ? "Cancelled" : "Training failed"}
            </div>
            <p className="line-clamp-2 text-muted-foreground">
              {candidate.failure_reason || "Training process exited with an error."}
            </p>
          </div>
        ) : sparklineData.length > 1 ? (
          <div className="h-10 w-full overflow-hidden rounded bg-muted/20" title="Training curve: shaped return (solid) and fitness (dashed) per episode">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sparklineData}>
                <YAxis yAxisId="shaped" domain={["auto", "auto"]} hide />
                <YAxis yAxisId="fitness" domain={["auto", "auto"]} hide orientation="right" />
                <Line
                  yAxisId="shaped"
                  type="monotone"
                  dataKey="shaped"
                  stroke={hasHighSeverityFlag ? "#ef4444" : isWinner ? "#f59e0b" : "#3b82f6"}
                  strokeWidth={1.5}
                  dot={false}
                  isAnimationActive={false}
                />
                {hasFitnessCurve && (
                  <Line
                    yAxisId="fitness"
                    type="monotone"
                    dataKey="fitness"
                    stroke="#10b981"
                    strokeDasharray="3 2"
                    strokeWidth={1.25}
                    dot={false}
                    isAnimationActive={false}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : candidate.status === "evaluated" ? (
          <div className="h-10 flex items-center justify-center rounded bg-muted/20 text-[0.68rem] text-muted-foreground font-mono">
            No training curve recorded
          </div>
        ) : (
          <div className="h-10 flex items-center justify-center rounded bg-muted/20 text-[0.68rem] text-muted-foreground font-mono">
            {candidate.status === "validating" ? "Dry-running reward terms…" : "Waiting to start…"}
          </div>
        )}
      </div>

      {/* Bottom: filmstrip / video, flags, warnings */}
      <div className="space-y-2 pt-2 border-t border-border/50">
        {keyframes.length > 0 ? (
          <div className="relative overflow-hidden rounded-md bg-black/40">
            {hovered && videoUrl ? (
              <div className="relative aspect-video w-full overflow-hidden">
                <video src={backendAsset(videoUrl)} autoPlay loop muted playsInline className="h-full w-full object-cover" />
              </div>
            ) : (
              <div className="grid grid-cols-6 gap-0.5 p-0.5">
                {keyframes.slice(0, 6).map((kf, i) => (
                  <img key={i} src={backendAsset(kf)} alt={`Keyframe ${i + 1}`} className="aspect-square w-full object-cover rounded-sm" />
                ))}
              </div>
            )}
          </div>
        ) : (
          videoUrl && (
            <div className="flex items-center gap-1.5 text-[0.65rem] text-muted-foreground font-mono">
              <Film className="size-3" /> Evaluation video saved
            </div>
          )
        )}

        {(flags.length > 0 || warnings.length > 0) && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {flags.map((flag, idx) => (
              <Badge
                key={idx}
                variant="outline"
                className={cn(
                  "gap-1 text-[0.65rem] font-mono",
                  flag.severity === "high"
                    ? "border-destructive/60 bg-destructive/10 text-destructive"
                    : "border-amber-500/50 bg-amber-50 text-amber-800 dark:bg-amber-950 dark:text-amber-200"
                )}
                title={flag.evidence}
              >
                {flag.severity === "high" ? <AlertOctagon className="size-3" /> : <AlertTriangle className="size-3" />}
                {flagLabel(flag.code)}
              </Badge>
            ))}
            {warnings.length > 0 && (
              <Badge
                variant="outline"
                className="gap-1 text-[0.65rem] font-mono border-border text-muted-foreground"
                title={warnings.join("\n")}
              >
                <AlertTriangle className="size-3" /> {warnings.length} validator {warnings.length === 1 ? "warning" : "warnings"}
              </Badge>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
