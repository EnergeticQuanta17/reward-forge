import { Pause, Play, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import type { RunSummary, StudioPhase } from "./studio-state";

const value = (input: number | null, digits = 2) => input === null || !Number.isFinite(input) ? "—" : input.toFixed(digits);

export function RunProgress({ phase, summary, episodeBudget, elapsedSeconds, onPause, onResume, onStop }: { phase: StudioPhase; summary: RunSummary; episodeBudget: number; elapsedSeconds: number; onPause: () => void; onResume: () => void; onStop: () => void }) {
  const active = ["starting", "training", "paused", "reconnecting"].includes(phase);
  const progress = episodeBudget > 0 ? Math.min(100, summary.completedEpisodes / episodeBudget * 100) : 0;
  const elapsed = Number.isFinite(elapsedSeconds) && elapsedSeconds > 0 ? `${Math.floor(elapsedSeconds / 60)}:${String(Math.floor(elapsedSeconds % 60)).padStart(2, "0")}` : "—";
  return <Card>
    <CardContent className="space-y-4 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div><p className="text-sm font-semibold">Run progress</p><p className="text-xs text-muted-foreground" aria-live="polite">{phase === "starting" ? "Waiting for backend acknowledgement" : phase === "reconnecting" ? "Connection lost; run state unknown" : phase === "paused" ? "Training is paused" : phase === "training" ? "Training in progress" : phase === "completed" ? "Training completed" : phase === "stopped" ? "Training stopped" : phase === "failed" ? "Training failed" : "No active run"}</p></div>
        {active && <div className="flex gap-2">
          {phase === "paused" ? <Button className="min-h-11" variant="outline" onClick={onResume} disabled={!active}><Play className="mr-2 size-4" />Resume</Button> : <Button className="min-h-11" variant="outline" onClick={onPause} disabled={phase !== "training"}><Pause className="mr-2 size-4" />Pause</Button>}
          <Button className="min-h-11" variant="destructive" onClick={onStop} disabled={phase === "reconnecting" || phase === "starting"}><Square className="mr-2 size-4" />Stop</Button>
        </div>}
      </div>
      <div className="space-y-2"><div className="flex justify-between text-sm"><span>Completed episodes</span><span className="font-mono tabular-nums">{summary.completedEpisodes} / {episodeBudget || "—"}</span></div><Progress value={progress} aria-label={`${summary.completedEpisodes} of ${episodeBudget} episodes completed`} className="h-2" /></div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Metric label="Elapsed" value={elapsed} />
        <Metric label="Latest episode reward" value={value(summary.latestReward)} />
        <Metric label="Best recorded reward" value={value(summary.bestReward)} />
        <Metric label="Recent average (last 10)" value={value(summary.recentAverage)} />
      </div>
    </CardContent>
  </Card>;
}

function Metric({ label, value }: { label: string; value: string }) { return <div className="min-w-0 rounded-lg border bg-muted/20 p-3"><p className="truncate text-xs text-muted-foreground">{label}</p><p className="mt-1 font-mono text-lg font-semibold tabular-nums">{value}</p></div>; }
