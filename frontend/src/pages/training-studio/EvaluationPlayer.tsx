import { useEffect, useRef, useState } from "react";
import { Maximize, Pause, Play, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { backendAsset } from "@/lib/backend";

export interface EvaluationPlayerProps {
  canvasRef: React.RefObject<HTMLCanvasElement>;
  active: boolean;
  paused: boolean;
  hasFrame: boolean;
  sourceEpisode?: number;
  runIndex?: number;
  currentStep?: number;
  totalSteps?: number;
  outcome?: string;
  returnValue?: number;
  recordedVideo?: string | null;
  speed: number;
  onSpeedChange: (speed: number) => void;
  onWatch: () => void;
  onPauseResume: () => void;
  onStop: () => void;
}

export function EvaluationPlayer({ canvasRef, active, paused, hasFrame, sourceEpisode, runIndex, currentStep, totalSteps, outcome, returnValue, recordedVideo, speed, onSpeedChange, onWatch, onPauseResume, onStop }: EvaluationPlayerProps) {
  const container = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [recordingFailed, setRecordingFailed] = useState(false);
  useEffect(() => {
    const onFullscreen = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFullscreen);
    return () => document.removeEventListener("fullscreenchange", onFullscreen);
  }, []);
  useEffect(() => setRecordingFailed(false), [recordedVideo]);
  const filename = recordedVideo?.replace(/\\/g, "/").split("/").filter(Boolean).at(-1);
  const source = recordedVideo?.startsWith("http") ? recordedVideo : recordedVideo?.startsWith("/") ? backendAsset(recordedVideo) : filename ? backendAsset(`videos/${filename}`) : null;

  return <section ref={container} className={`overflow-hidden rounded-xl border bg-zinc-950 text-zinc-100 ${fullscreen ? "flex h-screen flex-col" : ""}`} aria-label="Rollout viewer">
    <div className="relative grid min-h-52 place-items-center bg-[radial-gradient(#3f3f46_1px,transparent_1px)] [background-size:20px_20px] sm:min-h-64">
      {source ? <video ref={video} className="h-full max-h-[75vh] w-full object-contain" src={source} controls playsInline onError={() => setRecordingFailed(true)} /> : <canvas ref={canvasRef} className="aspect-video w-full max-h-[65vh] object-contain" aria-label="Live rollout frames" />}
      {recordingFailed && <div className="absolute inset-0 grid place-items-center bg-black/80 p-5 text-center" role="alert"><div><p className="text-sm font-medium">The saved recording could not be loaded.</p><p className="mt-1 text-xs text-zinc-300">The rollout outcome remains available. You can retry the episode.</p><Button className="mt-3 min-h-11" onClick={onWatch}>Retry rollout</Button></div></div>}
      {!hasFrame && !source && <div className="absolute inset-0 grid place-items-center px-5 text-center"><div><p className="text-sm font-medium">{active ? "Waiting for the first rollout frame…" : "Rollout preview"}</p><p className="mt-1 text-xs text-zinc-400">A single episode is shown when you choose Watch rollout.</p></div></div>}
      {outcome && <div className="absolute bottom-3 left-3 rounded-md bg-black/75 px-3 py-2 text-sm" role="status">{outcome}{returnValue !== undefined && Number.isFinite(returnValue) ? ` · return ${returnValue.toFixed(2)}` : ""}</div>}
    </div>
    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 p-3">
      <div className="text-xs text-zinc-300"><span className="font-medium">Qualitative rollout</span>{sourceEpisode !== undefined && <span> · selected from training episode {sourceEpisode}</span>}{currentStep !== undefined && currentStep > 0 && <span className="block pt-1">Demo run {runIndex ?? 1} • Step {currentStep}{totalSteps && totalSteps >= currentStep ? `/${totalSteps}` : ""}</span>}</div>
      <div className="flex items-center gap-2">
        {active ? <><Button variant="secondary" className="min-h-11" onClick={onPauseResume} aria-label={paused ? "Resume rollout" : "Pause rollout"}>{paused ? <Play className="size-4" /> : <Pause className="size-4" />}{paused ? "Resume" : "Pause"}</Button><Button variant="destructive" className="min-h-11" onClick={onStop} aria-label="Stop rollout"><Square className="mr-2 size-4" />Stop</Button></> : <Button className="min-h-11" onClick={onWatch}><Play className="mr-2 size-4 fill-current" />Watch rollout</Button>}
        <label className="flex min-h-11 items-center gap-2 text-xs text-zinc-300">Speed<select aria-label="Rollout speed" className="h-11 rounded-md border border-white/20 bg-zinc-900 px-2 text-sm text-white" value={speed} onChange={(event) => { const next = Number(event.target.value); onSpeedChange(next); if (video.current) video.current.playbackRate = next; }}><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
        <Button variant="outline" className="min-h-11" onClick={() => { if (document.fullscreenElement) void document.exitFullscreen(); else void container.current?.requestFullscreen().catch(() => undefined); }} aria-label={fullscreen ? "Exit fullscreen" : "Enter fullscreen"}><Maximize className="size-4" /><span className="sr-only">{fullscreen ? "Exit fullscreen" : "Fullscreen"}</span></Button>
      </div>
    </div>
  </section>;
}
