import { useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { API_BASE } from "@/lib/backend";
import { formatFitness } from "./format";
import { Crown, AlertTriangle, AlertOctagon, CornerDownRight, Film, Loader2, XCircle, Ban, Play, Pause } from "lucide-react";
import { SCORE_ROLE_COPY } from "@/lib/evidence";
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
    case "draft": // not yet handed to a worker; "draft" reads as jargon on a running forge
      return "queued";
    case "failed":
    case "invalid":
      return "failed";
    default:
      return "draft";
  }
}

type JobProgress = { status?: string; timeElapsed?: number | null; estimatedTimeRemaining?: number | null };

/** Live ETA for a training candidate, from its queue job (polled only while training). */
function useTrainingEta(jobId: string | undefined, active: boolean) {
  return useQuery<JobProgress>({
    queryKey: ["forge-job-progress", jobId],
    queryFn: async () => {
      const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    },
    enabled: Boolean(jobId) && active,
    refetchInterval: 10_000,
    retry: false,
  });
}

function formatEta(job?: JobProgress): string | null {
  if (job?.status === "completed") return "evaluating";
  const elapsed = job?.timeElapsed ?? 0;
  const left = job?.estimatedTimeRemaining;
  if (left == null || !Number.isFinite(left) || elapsed < 15) return null;
  if (left < 60) return "<1 min left";
  return `~${Math.round(left / 60)} min left`;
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
  const videoRef = useRef<HTMLVideoElement>(null);
  const isTraining = candidate.status === "training" && !candidate.evaluation;
  const { data: job } = useTrainingEta(candidate.job_ids?.[0], isTraining);
  const eta = isTraining ? formatEta(job) : null;
  const [playing, setPlaying] = useState(false);
  // Set by tap/click on the Play button so touch users (no hover) can start and stop playback.
  const [pinned, setPinned] = useState(false);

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
  const posterUrl = keyframes.length ? keyframes[Math.floor(keyframes.length / 2)] : undefined;
  const warnings = candidate.status !== "invalid" ? candidate.validation_errors ?? [] : [];

  const startPreview = () => {
    const v = videoRef.current;
    if (!v) return;
    v.play().then(() => setPlaying(true)).catch(() => setPlaying(false));
  };
  const stopPreview = () => {
    const v = videoRef.current;
    if (!v || pinned) return;
    v.pause();
    setPlaying(false);
  };

  const togglePinned = (e: React.SyntheticEvent) => {
    e.stopPropagation();
    const v = videoRef.current;
    if (!v) return;
    if (pinned) {
      v.pause();
      setPinned(false);
      setPlaying(false);
    } else {
      setPinned(true);
      v.play().then(() => setPlaying(true)).catch(() => {
        setPinned(false);
        setPlaying(false);
      });
    }
  };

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
      onMouseEnter={startPreview}
      onMouseLeave={stopPreview}
      onFocus={startPreview}
      onBlur={stopPreview}
      data-testid="candidate-card"
      className={cn(
        // Six subgrid rows (header, strategy, fitness, curve, media, flags) so rows line up across cards.
        "group relative row-span-6 grid grid-rows-subgrid gap-y-2 rounded-lg border p-3 cursor-pointer transition-colors hover:shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary",
        isWinner
          ? "border-amber-400/60 bg-amber-400/[0.03] ring-1 ring-amber-400/40"
          : hasHighSeverityFlag || candidate.status === "invalid"
          ? "border-destructive/40 bg-destructive/[0.02]"
          : "border-border bg-card hover:border-primary/40"
      )}
    >
      {/* Row 1: label, parent, status */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <span className="block font-heading text-sm font-semibold leading-snug line-clamp-2" title={candidate.label}>
            {candidate.label}
          </span>
          {(isWinner || candidate.parent_id) && (
            <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
              {isWinner && (
                <span className="inline-flex items-center gap-1 font-mono text-[0.6875rem] font-medium text-amber-700 dark:text-amber-300">
                  <Crown className="size-3 fill-amber-400 text-amber-500" /> Best so far
                </span>
              )}
              {candidate.parent_id && (
                <span className="flex items-center gap-1 font-mono text-[0.6875rem] text-muted-foreground" >
                  <CornerDownRight className="size-3" /> from {parentLabel ?? "unknown parent"}
                </span>
              )}
            </div>
          )}
        </div>
        <StatusBadge status={toStudioStatus(candidate.status)} label={candidate.status} className="shrink-0" />
      </div>

      {/* Row 2: strategy */}
      <p className="line-clamp-2 text-xs text-muted-foreground leading-snug" title={candidate.strategy}>
        {candidate.strategy}
      </p>

      {/* Row 3: fitness (primary) + env return (secondary) */}
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[0.6875rem] font-mono text-muted-foreground" title={SCORE_ROLE_COPY.search.tooltip}>{SCORE_ROLE_COPY.search.label}</div>
          <div className="font-mono leading-7 whitespace-nowrap">
            <span className="text-lg font-bold tracking-tight">
              {formatFitness(candidate.score)}
            </span>
            {candidate.score != null && fitnessStd != null && episodes > 1 && (
              <span className="ml-1 text-xs text-muted-foreground" title={`Std over ${episodes} evaluation episodes`}>
                ± {formatFitness(fitnessStd)}
              </span>
            )}
          </div>
        </div>
        {envReturn != null && candidate.status === "evaluated" && (
          <div className="min-w-0 text-right" title="Mean native environment return">
            <div className="text-[0.6875rem] font-mono text-muted-foreground">Env return</div>
            <div className="font-mono text-sm font-medium leading-7 text-foreground/80 whitespace-nowrap">
              {envReturn.toFixed(1)}
            </div>
          </div>
        )}
      </div>

      {/* Row 4: training curve or state */}
      {candidate.status === "training" ? (
        <div className="flex h-9 items-center gap-2 rounded bg-primary/10 px-2.5 text-xs font-mono text-primary">
          <Loader2 className="size-3.5 animate-spin shrink-0" />
          {/* Training finished and the rollout is recorded; the judge/diagnostics step is next. */}
          <span className="truncate">
            {candidate.evaluation ? "Scoring rollout…" : eta === "evaluating" ? "Evaluating policy…" : eta ? `Training · ${eta}` : "Training…"}
          </span>
        </div>
      ) : candidate.status === "queued" ? (
        <div className="flex h-9 items-center gap-2 rounded bg-muted/40 px-2.5 text-xs font-mono text-muted-foreground">
          <span className="size-2 rounded-full bg-amber-400 animate-pulse" />
          <span>Queued for a worker</span>
        </div>
      ) : candidate.status === "invalid" ? (
        <div className="rounded bg-destructive/10 p-2 text-[0.6875rem] font-mono text-destructive space-y-0.5">
          <div className="flex items-center gap-1 font-semibold">
            <Ban className="size-3 shrink-0" /> Rejected by validator
          </div>
          <p className="line-clamp-3 text-muted-foreground">
            {(candidate.validation_errors ?? []).join("; ") || candidate.failure_reason || "Reward terms failed validation."}
          </p>
        </div>
      ) : candidate.status === "failed" ? (
        <div className="rounded bg-destructive/10 p-2 text-[0.6875rem] font-mono text-destructive space-y-0.5">
          <div className="flex items-center gap-1 font-semibold">
            <XCircle className="size-3 shrink-0" /> {candidate.failure_reason === "Cancelled by user" ? "Cancelled" : "Training failed"}
          </div>
          <p className="line-clamp-2 text-muted-foreground">
            {candidate.failure_reason || "Training process exited with an error."}
          </p>
        </div>
      ) : sparklineData.length > 1 ? (
        <div className="h-9 w-full overflow-hidden rounded bg-muted/20" title="Training curve: shaped return (solid) and fitness (dashed) per episode">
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
      ) : (
        <div className="flex h-9 items-center justify-center rounded bg-muted/20 text-[0.6875rem] text-muted-foreground font-mono">
          {candidate.status === "evaluated"
            ? "No training curve recorded"
            : candidate.status === "validating"
            ? "Dry-running reward terms…"
            : "Waiting to start…"}
        </div>
      )}

      {/* Row 5: rollout preview (full frame, plays on hover/focus) */}
      {videoUrl || posterUrl ? (
        <div className="relative aspect-video w-full overflow-hidden rounded-md bg-black">
          {videoUrl ? (
            <video
              ref={videoRef}
              src={backendAsset(videoUrl)}
              poster={posterUrl ? backendAsset(posterUrl) : undefined}
              preload={posterUrl ? "none" : "metadata"}
              loop
              muted
              playsInline
              aria-label={`Rollout video for ${candidate.label}`}
              className="h-full w-full object-contain"
            />
          ) : (
            <img src={backendAsset(posterUrl!)} alt={`Rollout keyframe for ${candidate.label}`} className="h-full w-full object-contain" />
          )}
          {videoUrl && (!playing || pinned) && (
            <button
              type="button"
              onClick={togglePinned}
              onKeyDown={(e) => e.stopPropagation()}
              aria-label={pinned ? `Pause rollout video for ${candidate.label}` : `Play rollout video for ${candidate.label}`}
              className="absolute bottom-1.5 left-1.5 inline-flex min-h-6 items-center gap-1 rounded bg-black/70 px-2 py-0.5 font-mono text-[0.6875rem] text-white hover:bg-black/85 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
            >
              {pinned ? <Pause className="size-3 fill-current" /> : <Play className="size-3 fill-current" />}
              {pinned ? "Pause" : "Play"}
            </button>
          )}
          {!videoUrl && (
            <span className="pointer-events-none absolute bottom-1.5 left-1.5 inline-flex items-center gap-1 rounded bg-black/60 px-1.5 py-0.5 font-mono text-[0.6875rem] text-white">
              <Film className="size-2.5" /> Keyframe
            </span>
          )}
        </div>
      ) : (
        <div aria-hidden />
      )}

      {/* Row 6: flags + validator warnings */}
      {flags.length > 0 || warnings.length > 0 ? (
        <div className="flex flex-wrap content-start items-start gap-1">
          {flags.map((flag, idx) => (
            <span
              key={idx}
              className={cn(
                "inline-flex items-center gap-1 rounded border px-1.5 py-px font-mono text-[0.6875rem] leading-4",
                flag.severity === "high"
                  ? "border-destructive/50 bg-destructive/10 text-destructive"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200"
              )}
              title={flag.evidence}
            >
              {flag.severity === "high" ? <AlertOctagon className="size-2.5" /> : <AlertTriangle className="size-2.5" />}
              {flagLabel(flag.code)}
            </span>
          ))}
          {warnings.length > 0 && (
            <span
              className="inline-flex items-center gap-1 rounded border border-border px-1.5 py-px font-mono text-[0.6875rem] leading-4 text-muted-foreground"
              title={warnings.join("\n")}
            >
              <AlertTriangle className="size-2.5" /> {warnings.length} validator {warnings.length === 1 ? "warning" : "warnings"}
            </span>
          )}
        </div>
      ) : (
        <div aria-hidden />
      )}
    </div>
  );
}
