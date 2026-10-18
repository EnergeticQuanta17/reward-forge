import { Play, ChevronDown, ExternalLink, PackageCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { StudioPhase } from "./studio-state";

interface RunSetupProps {
  environment: string;
  algorithm: string;
  episodes: number;
  target: number | null;
  phase: StudioPhase;
  connected: boolean;
  onEpisodesChange: (value: number) => void;
  onTargetChange: (value: number | null) => void;
  onStart: () => void;
  onOpenEnvironment: () => void;
  onOpenAlgorithm: () => void;
  onOpenAdvanced: () => void;
  onOpenPolicies: () => void;
}

export function RunSetup({ environment, algorithm, episodes, target, phase, connected, onEpisodesChange, onTargetChange, onStart, onOpenEnvironment, onOpenAlgorithm, onOpenAdvanced, onOpenPolicies }: RunSetupProps) {
  const [episodeInput, setEpisodeInput] = useState(String(episodes));
  const [targetInput, setTargetInput] = useState(target === null ? "" : String(target));
  useEffect(() => {
    setEpisodeInput(previous => Number(previous) === episodes ? previous : String(episodes));
  }, [episodes]);
  useEffect(() => {
    setTargetInput(previous => (previous.trim() === "" ? null : Number(previous)) === target ? previous : target === null ? "" : String(target));
  }, [target]);
  const episodeNumber = Number(episodeInput);
  const episodeError = !/^\d+$/.test(episodeInput) || episodeNumber < 1 || episodeNumber > 10000
    ? "Enter a whole number from 1 to 10,000 episodes."
    : null;
  const targetNumber = targetInput.trim() === "" ? null : Number(targetInput);
  const targetError = targetNumber !== null && (!Number.isFinite(targetNumber) || targetNumber < 0)
    ? "Enter a non-negative reward, or leave the target unset."
    : null;
  const canStart = !episodeError && !targetError && connected && ["ready", "stopped", "failed", "completed"].includes(phase);

  return (
    <Card className="border-primary/20 shadow-sm">
      <CardHeader className="pb-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">New training run</p>
            <CardTitle className="mt-1 text-lg">Set up your experiment</CardTitle>
          </div>
          <span className="rounded-full border px-2.5 py-1 text-xs text-muted-foreground" aria-live="polite">
            {!connected ? "Backend offline" : phase === "starting" ? "Waiting for backend" : phase === "training" ? "Training" : phase === "paused" ? "Paused" : phase === "reconnecting" ? "Reconnecting" : "Ready"}
          </span>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="space-y-1.5">
            <Label>Environment</Label>
            <Button type="button" variant="outline" className="w-full justify-between" onClick={onOpenEnvironment} aria-label={`Choose environment, current ${environment}`}>
              <span className="truncate">{environment || "Choose environment"}</span><ExternalLink className="ml-2 size-4 shrink-0" />
            </Button>
          </div>
          <div className="space-y-1.5">
            <Label>Algorithm</Label>
            <Button type="button" variant="outline" className="w-full justify-between" onClick={onOpenAlgorithm} aria-label={`Choose algorithm, current ${algorithm}`}>
              <span className="truncate">{algorithm || "Choose algorithm"}</span><ExternalLink className="ml-2 size-4 shrink-0" />
            </Button>
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="studio-episodes">Episode budget</Label>
            <Input id="studio-episodes" inputMode="numeric" type="number" min={1} max={10000} value={episodeInput} aria-invalid={Boolean(episodeError)} aria-describedby={episodeError ? "studio-episodes-error" : undefined} onChange={(event) => { setEpisodeInput(event.target.value); const value = Number(event.target.value); onEpisodesChange(event.target.value.trim() === "" ? NaN : value); }} />
            {episodeError && <p id="studio-episodes-error" className="text-xs text-destructive">{episodeError}</p>}
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="studio-target">Success target <span className="font-normal text-muted-foreground">(optional)</span></Label>
            <Input id="studio-target" type="number" min={0} placeholder="Not set" value={targetInput} aria-invalid={Boolean(targetError)} aria-describedby={targetError ? "studio-target-error" : undefined} onChange={(event) => { const value = event.target.value; setTargetInput(value); onTargetChange(value.trim() === "" ? null : Number(value)); }} />
            {targetError && <p id="studio-target-error" className="text-xs text-destructive">{targetError}</p>}
          </div>
        </div>
        <div className="flex flex-col gap-3 border-t pt-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="order-2 flex flex-wrap items-center gap-2 sm:order-1">
            <Button type="button" variant="outline" onClick={onOpenAdvanced} className="min-h-11 gap-2"><ChevronDown className="size-4" />Advanced settings</Button>
            <Button type="button" variant="ghost" onClick={onOpenPolicies} className="min-h-11 gap-2"><PackageCheck className="size-4" />Policy Library</Button>
            <span className="text-xs text-muted-foreground">A rollout can be watched after training. It does not stream during training.</span>
          </div>
          <Button type="button" size="lg" onClick={onStart} disabled={!canStart} className="order-1 min-h-11 gap-2 sm:order-2 sm:min-w-48">
            <Play className="size-4 fill-current" />Start training
          </Button>
        </div>
        {!connected && <p className="text-sm text-destructive">Connect to the backend before starting a run.</p>}
        {phase === "reconnecting" && <p className="text-sm text-warning">The run may still be active. Reconnect and reconcile its status before starting another run.</p>}
      </CardContent>
    </Card>
  );
}
