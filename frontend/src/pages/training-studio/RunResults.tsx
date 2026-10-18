import type { RunArtifacts } from "./run-artifacts";
import { backendAsset } from "@/lib/backend";
import { Activity, Play, Save, ShieldCheck, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Link } from "react-router-dom";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { RunSummary } from "./studio-state";

const format = (value: number | null) => value === null || !Number.isFinite(value) ? "—" : value.toFixed(2);

export interface RunResultsProps {
  summary: RunSummary;
  artifacts?: RunArtifacts | null;
  checkpointStatus?: "not_saved" | "saving" | "saved" | "failed";
  evaluationStatus?: string;
  candidateId?: string | null;
  canEvaluate?: boolean;
  policyBlockedReason?: string;
  onWatchRollout: () => void;
  onSaveCheckpoint: () => void;
  onEvaluateForPolicy: () => void;
  onStartNewRun: () => void;
}

export function RunResults({ summary, artifacts, checkpointStatus = "not_saved", evaluationStatus = "Not evaluated", candidateId, canEvaluate = false, policyBlockedReason = "Save a checkpoint for this run before evaluating it for policy.", onWatchRollout, onSaveCheckpoint, onEvaluateForPolicy, onStartNewRun }: RunResultsProps) {
  return <Card className="border-emerald-500/20">
    <CardHeader className="pb-3"><CardTitle className="flex items-center gap-2 text-base"><Activity className="size-4 text-emerald-600" />Run results</CardTitle></CardHeader>
    <CardContent className="space-y-4">
      <p className="text-sm text-muted-foreground">{summary.completedEpisodes} completed episodes{summary.target === null ? " recorded." : ` recorded; ${summary.targetMetEpisodes ?? 0} met the reward target of ${summary.target}.`}</p>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Result label="Latest reward" value={format(summary.latestReward)} />
        <Result label="Best reward" value={format(summary.bestReward)} />
        <Result label="Recent average" value={format(summary.recentAverage)} />
        <Result label="Policy evaluation" value={evaluationStatus} />
      </div>
      {artifacts && <div className="space-y-2 text-sm">
        <p>{artifacts.model_available ? "Trained model saved automatically." : `Model could not be saved: ${artifacts.model_error || "unavailable"}`}</p>
        <p>{artifacts.video_status === "pending" ? "Recording the trained agent… Your model is already saved." : artifacts.video_status === "saved" ? "Demo video saved with this run." : `Demo recording failed: ${artifacts.video_error || "unavailable"}`}</p>
        <div className="flex flex-wrap gap-3">
          {artifacts.model_url && <a className="underline" href={backendAsset(artifacts.model_url)}>Download trained model</a>}
          <a className="underline" href={backendAsset(artifacts.config_url)}>Run configuration</a>
          {artifacts.provenance_url && <a className="underline" href={backendAsset(artifacts.provenance_url)}>Execution provenance</a>}
          {artifacts.trace_url && <a className="underline" href={backendAsset(artifacts.trace_url)}>Recorded transitions</a>}
          <a className="underline" href={backendAsset(artifacts.metrics_url)}>Recorded metrics</a>
        </div>
      </div>}
      <p className="text-xs text-muted-foreground">Replaying a saved checkpoint does not reproduce its training. Compare independently trained seeds before claiming an improvement.</p>
      <div className="flex flex-wrap gap-2 border-t pt-4">
        <Button asChild variant="outline" className="min-h-11"><Link to="/experiments/lineage">Compare independent runs</Link></Button>
        <Button onClick={onWatchRollout} className="min-h-11"><Play className="mr-2 size-4 fill-current" />Watch rollout</Button>
        <Button variant="outline" onClick={onSaveCheckpoint} className="min-h-11" disabled={checkpointStatus === "saving" || checkpointStatus === "saved"}>
          <Save className="mr-2 size-4" />{checkpointStatus === "saving" ? "Saving checkpoint…" : checkpointStatus === "saved" ? "Checkpoint saved" : "Save checkpoint"}
        </Button>
        <Button variant="outline" onClick={onEvaluateForPolicy} className="min-h-11" disabled={!canEvaluate} title={!canEvaluate ? policyBlockedReason : undefined}><ShieldCheck className="mr-2 size-4" />Evaluate for policy</Button>
        {candidateId && <Button asChild variant="outline" className="min-h-11"><Link to={`/policies?candidate=${encodeURIComponent(candidateId)}`}>Review evaluation</Link></Button>}
        <Button asChild variant="ghost" className="min-h-11"><Link to="/policies">Policy Library</Link></Button>
        <Button variant="ghost" onClick={onStartNewRun} className="min-h-11"><RotateCcw className="mr-2 size-4" />Start new run</Button>
      </div>
      {!canEvaluate && !candidateId && <p className="text-xs text-muted-foreground">{policyBlockedReason}</p>}
      {checkpointStatus === "saved" && <p className="text-xs text-emerald-700 dark:text-emerald-400">Checkpoint saved. It has not been evaluated or verified.</p>}
    </CardContent>
  </Card>;
}

function Result({ label, value }: { label: string; value: string }) { return <div className="rounded-lg border bg-muted/20 p-3"><p className="text-xs text-muted-foreground">{label}</p><p className="mt-1 truncate font-mono text-base font-semibold tabular-nums">{value}</p></div>; }
