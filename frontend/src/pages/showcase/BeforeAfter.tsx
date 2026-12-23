import { useEffect, useRef, useState } from "react";
import { Pause, Play, VideoOff } from "lucide-react";
import {
  TREATED_LABEL,
  fmtSigned,
  mediaName,
  mediaUrl,
  midFrame,
  summarizeResult,
  type ShowcaseData,
} from "./showcase-data";
import { usePrefersReducedMotion } from "./useShowcase";

interface Props {
  slug: string;
  data: ShowcaseData;
  /** Start playing immediately (muted, looping). Ignored when the visitor prefers reduced motion. */
  autoPlay?: boolean;
}

/** The environment's own reward vs Forge winner, side by side, from the bundle's own recorded rollouts. */
export function BeforeAfter({ slug, data, autoPlay = false }: Props) {
  const reduced = usePrefersReducedMotion();
  const refs = useRef<(HTMLVideoElement | null)[]>([]);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState<Record<string, boolean>>({});

  const result = summarizeResult(data);
  const baseVideo = mediaName(result?.baselineVideo ?? data.validation?.baseline?.video_url);
  const winVideo = mediaName(data.validation?.treatment?.video_url);
  const frame = midFrame(data, slug);

  const panes = [
    { key: "base", label: result?.baselineLabel ?? "Built-in reward", value: result?.baseline, video: baseVideo, poster: undefined as string | undefined },
    { key: "win", label: TREATED_LABEL, value: result?.winner, video: winVideo, poster: frame },
  ];
  const anyVideo = panes.some((p) => p.video && !failed[p.key]);

  // Start or stop every clip together.
  useEffect(() => {
    refs.current.forEach((v) => {
      if (!v) return;
      if (playing) v.play().catch(() => setPlaying(false));
      else v.pause();
    });
  }, [playing]);

  useEffect(() => {
    if (autoPlay && !reduced && anyVideo) setPlaying(true);
  }, [autoPlay, reduced, anyVideo, slug]);

  return (
    <figure className="space-y-3">
      <div className="relative grid grid-cols-2 gap-2 sm:gap-3">
        {panes.map((p, i) => {
          const ok = !!p.video && !failed[p.key];
          return (
            <div key={p.key} className="space-y-2">
              <div className="flex items-baseline justify-between gap-2 px-0.5">
                <span className="text-sm font-semibold text-foreground">{p.label}</span>
                {p.value != null && (
                  <span
                    className={`font-mono text-sm font-bold tabular-nums ${p.key === "win" ? "text-primary" : "text-muted-foreground"}`}
                  >
                    {fmtSigned(p.value)}
                  </span>
                )}
              </div>
              {ok ? (
                <video
                  ref={(el) => {
                    refs.current[i] = el;
                  }}
                  src={`${mediaUrl(slug, p.video!)}${p.poster ? "" : "#t=1"}`}
                  poster={p.poster ? mediaUrl(slug, p.poster) : undefined}
                  muted
                  loop
                  playsInline
                  preload="auto"
                  aria-label={`${p.label}, recorded rollout`}
                  onError={() => setFailed((f) => ({ ...f, [p.key]: true }))}
                  className="aspect-video w-full rounded-xl border border-border bg-black object-cover"
                />
              ) : (
                <div className="flex aspect-video w-full flex-col items-center justify-center gap-1 rounded-xl border border-dashed border-border text-xs text-muted-foreground">
                  <VideoOff className="size-4" aria-hidden /> No recording
                </div>
              )}
            </div>
          );
        })}

        {anyVideo && !playing && (
          <button
            type="button"
            onClick={() => setPlaying(true)}
            aria-label="Play both recordings"
            className="group absolute inset-x-0 bottom-0 top-8 grid place-items-center focus-visible:outline-none"
          >
            <span className="grid size-16 place-items-center rounded-full bg-primary text-primary-foreground shadow-xl shadow-black/30 ring-4 ring-background/70 transition-transform duration-200 group-hover:scale-105 group-focus-visible:ring-ring">
              <Play className="size-7 translate-x-0.5 fill-current" aria-hidden />
            </span>
          </button>
        )}
      </div>

      <figcaption className="flex min-h-8 items-center justify-between gap-3 text-xs text-muted-foreground">
        <span>
          Recorded run · {data.environment_id} ({data.algorithm_id}). Muted, looped.
        </span>
        {anyVideo && playing && (
          <button
            type="button"
            onClick={() => setPlaying(false)}
            className="inline-flex min-h-8 items-center gap-1.5 rounded-md px-2 font-medium text-foreground hover:bg-muted"
          >
            <Pause className="size-3.5" aria-hidden /> Pause
          </button>
        )}
      </figcaption>
    </figure>
  );
}
