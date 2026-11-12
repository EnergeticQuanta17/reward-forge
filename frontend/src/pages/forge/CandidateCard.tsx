import { useState } from "react";
import {
  Crown,
  AlertTriangle,
  AlertOctagon,
  CornerDownRight,
  Play,
  Film,
  Loader2,
  XCircle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { StatusBadge, type StudioStatus } from "@/components/studio";
import { cn } from "@/lib/utils";
import { RewardCandidate } from "./forge-data";
import { backendAsset } from "@/lib/backend";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  YAxis,
} from "recharts";

function toStudioStatus(status: string): StudioStatus {
  switch (status) {
    case "completed":
    case "evaluated":
      return "completed";
    case "running":
    case "training":
    case "validating":
      return "running";
    case "queued":
      return "queued";
    case "paused":
      return "paused";
    case "failed":
    case "rejected":
    case "cancelled":
      return "failed";
    case "draft":
    case "drafting":
    case "awaiting_approval":
    default:
      return "draft";
  }
}

export function CandidateCard({
  candidate,
  isWinner,
  onClick,
}: {
  candidate: RewardCandidate;
  isWinner?: boolean;
  onClick?: () => void;
}) {
  const [hovered, setHovered] = useState(false);
  const [videoPlaying, setVideoPlaying] = useState(false);

  // Generate sparkline points from candidate metrics or episode lengths without placeholder fallbacks
  const series = candidate.diagnostics?.episode_lengths || [];
  const sparklineData = series.length > 0
    ? series.map((len, idx) => ({
        step: idx,
        return: candidate.score != null ? (candidate.score * (idx + 1)) / series.length : len,
      }))
    : [];

  const hasHighSeverityFlag = candidate.flags?.some((f) => f.severity === "high");
  const hasFlags = (candidate.flags?.length ?? 0) > 0;

  return (
    <div
      onClick={onClick}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => {
        setHovered(false);
        setVideoPlaying(false);
      }}
      className={cn(
        "group relative flex flex-col justify-between rounded-xl border p-4.5 cursor-pointer transition-all hover:-translate-y-0.5 hover:shadow-md",
        isWinner
          ? "border-amber-400/60 bg-amber-400/[0.03] ring-1 ring-amber-400/40"
          : hasHighSeverityFlag
          ? "border-destructive/40 bg-destructive/[0.02]"
          : "border-border bg-card hover:border-primary/40"
      )}
    >
      {/* Top Bar: Label, Parent & Status */}
      <div className="space-y-2">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 space-y-1">
            <div className="flex items-center gap-2">
              <span className="font-heading text-sm font-semibold truncate">
                {candidate.label}
              </span>
              {isWinner && (
                <Badge
                  variant="outline"
                  className="gap-1 border-amber-400/50 bg-amber-400/10 text-amber-400 text-[0.65rem] font-mono"
                >
                  <Crown className="size-3 fill-amber-400 text-amber-400" /> Winner
                </Badge>
              )}
            </div>
            {candidate.parent_id && (
              <span className="flex items-center gap-1 font-mono text-[0.65rem] text-muted-foreground">
                <CornerDownRight className="size-3" /> from {candidate.parent_id}
              </span>
            )}
          </div>
          <StatusBadge status={toStudioStatus(candidate.status)} label={candidate.status} />
        </div>

        {/* Strategy description */}
        <p className="line-clamp-2 text-xs text-muted-foreground leading-relaxed">
          {candidate.strategy}
        </p>
      </div>

      {/* Center: Sparkline, Metrics & Live State */}
      <div className="my-3 space-y-2">
        <div className="flex items-baseline justify-between">
          <div>
            <span className="font-mono text-xl font-bold tracking-tight">
              {candidate.score != null ? candidate.score.toFixed(1) : "—"}
            </span>
            <span className="ml-1.5 text-[0.65rem] text-muted-foreground uppercase font-mono">
              Fitness
            </span>
          </div>
          {candidate.env_return != null && (
            <div className="text-right font-mono text-xs text-muted-foreground">
              Env: <span className="font-medium text-foreground">{candidate.env_return.toFixed(1)}</span>
            </div>
          )}
        </div>

        {/* Live Training / Queued / Failed Indicators */}
        {candidate.status === "training" ? (
          <div className="flex items-center gap-2 rounded bg-primary/10 px-3 py-2 text-xs font-mono text-primary">
            <Loader2 className="size-3.5 animate-spin shrink-0" />
            <span className="truncate">Active training rollout…</span>
          </div>
        ) : candidate.status === "queued" ? (
          <div className="flex items-center gap-2 rounded bg-muted/40 px-3 py-2 text-xs font-mono text-muted-foreground">
            <span className="size-2 rounded-full bg-amber-400 animate-pulse" />
            <span>Queued in RQ queue</span>
          </div>
        ) : candidate.status === "failed" ? (
          <div className="rounded bg-destructive/10 p-2 text-[0.7rem] font-mono text-destructive space-y-0.5">
            <div className="flex items-center gap-1 font-semibold">
              <XCircle className="size-3 shrink-0" /> Training Failed
            </div>
            <p className="line-clamp-2 text-muted-foreground">
              {candidate.failure_reason || candidate.error || "Training process exited with an error."}
            </p>
          </div>
        ) : sparklineData.length > 0 ? (
          <div className="h-10 w-full overflow-hidden rounded bg-muted/20">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sparklineData}>
                <YAxis domain={["auto", "auto"]} hide />
                <Line
                  type="monotone"
                  dataKey="return"
                  stroke={hasHighSeverityFlag ? "#ef4444" : isWinner ? "#f59e0b" : "#3b82f6"}
                  strokeWidth={1.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="h-10 flex items-center justify-center rounded bg-muted/20 text-[0.68rem] text-muted-foreground font-mono">
            Waiting for first episode…
          </div>
        )}
      </div>

      {/* Bottom: Keyframes Filmstrip or Video Preview */}
      <div className="space-y-2 pt-2 border-t border-border/50">
        {candidate.keyframe_urls && candidate.keyframe_urls.length > 0 ? (
          <div className="relative overflow-hidden rounded-md bg-black/40">
            {hovered && candidate.video_url ? (
              <div className="relative aspect-video w-full overflow-hidden">
                <video
                  src={backendAsset(candidate.video_url)}
                  autoPlay
                  loop
                  muted
                  playsInline
                  className="h-full w-full object-cover"
                />
              </div>
            ) : (
              <div className="grid grid-cols-6 gap-0.5 p-0.5">
                {candidate.keyframe_urls.slice(0, 6).map((kf, i) => (
                  <img
                    key={i}
                    src={backendAsset(kf)}
                    alt={`Frame ${i}`}
                    className="aspect-square w-full object-cover rounded-sm"
                  />
                ))}
              </div>
            )}
          </div>
        ) : (
          candidate.video_url && (
            <div className="flex items-center gap-1.5 text-[0.65rem] text-muted-foreground font-mono">
              <Film className="size-3" /> Video recording saved
            </div>
          )
        )}

        {/* Hacking Flags */}
        {hasFlags && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {candidate.flags.map((flag, idx) => (
              <Badge
                key={idx}
                variant="outline"
                className={cn(
                  "gap-1 text-[0.65rem] font-mono",
                  flag.severity === "high"
                    ? "border-destructive/60 bg-destructive/10 text-destructive"
                    : "border-amber-500/50 bg-amber-500/10 text-amber-400"
                )}
                title={flag.description || (typeof flag.evidence === "string" ? flag.evidence : "")}
              >
                {flag.severity === "high" ? (
                  <AlertOctagon className="size-3" />
                ) : (
                  <AlertTriangle className="size-3" />
                )}
                {(flag.type || flag.code || "flag").replaceAll("_", " ")}
              </Badge>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
