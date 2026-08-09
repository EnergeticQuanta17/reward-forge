import { Activity, ArrowRight, Bot, BrainCircuit, Clock3, Gamepad2, ListOrdered, Play, SearchCode, Sparkles, Wifi, WifiOff } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { useTrainingState } from "@/context/TrainingContext";
import { useWebSocket } from "@/context/WebSocketContext";
import { MetricTile, PageHeader, QuickAction, SectionCard, StatusBadge } from "@/components/studio";

export default function Overview() {
  const { state } = useTrainingState();
  const { connectionState, sessionId, forceReconnect } = useWebSocket();
  const progress = state.metrics.isComplete ? 100 : state.isTraining ? Math.min(99, state.metrics.episode) : 0;

  return (
    <div className="studio-page">
      <PageHeader
        eyebrow="Overview"
        title="Research home"
        description="Configure, run, and understand reinforcement-learning experiments from one reproducible workspace."
        meta={
          <>
            <StatusBadge status={connectionState.isConnected ? "ready" : "offline"} label={connectionState.isConnected ? "Backend ready" : "Backend offline"} />
            <StatusBadge status={state.isTraining ? state.isPaused ? "paused" : "running" : state.metrics.isComplete ? "completed" : "draft"} />
            <span className="font-mono text-[0.68rem] text-muted-foreground">{sessionId}</span>
          </>
        }
        actions={
          <>
            {!connectionState.isConnected && (
              <Button variant="outline" onClick={forceReconnect} disabled={connectionState.isConnecting}>
                {connectionState.isConnecting ? <Activity className="animate-pulse" /> : <Wifi />}
                {connectionState.isConnecting ? "Connecting" : "Reconnect"}
              </Button>
            )}
            <Button asChild>
              <Link to="/dashboard"><Play /> Open Training Studio</Link>
            </Button>
          </>
        }
      />

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricTile label="Environment" value={state.selectedEnvironment} detail="Current experiment world" icon={Gamepad2} tone="primary" />
        <MetricTile label="Algorithm" value={state.selectedAlgorithm} detail="Current learning policy" icon={BrainCircuit} tone="info" />
        <MetricTile label="Episodes" value={state.metrics.episode.toLocaleString()} detail={state.isTraining ? "Training in progress" : "Latest active session"} icon={Activity} tone={state.isTraining ? "success" : "neutral"} />
        <MetricTile label="Best reward" value={Number.isFinite(state.metrics.bestReward) ? state.metrics.bestReward.toFixed(2) : "—"} detail="Best observed return" icon={Sparkles} tone="warning" />
      </div>

      <div className="grid gap-4 xl:grid-cols-[1.35fr_0.65fr]">
        <SectionCard
          title={state.isTraining ? "Active experiment" : "Experiment draft"}
          description="Your current environment, algorithm, and run state stay available throughout the studio."
          action={<StatusBadge status={state.isTraining ? state.isPaused ? "paused" : "running" : "draft"} />}
        >
          <div className="grid gap-5 lg:grid-cols-[1fr_auto] lg:items-end">
            <div className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-lg border bg-muted/30 p-3.5">
                  <p className="studio-kicker">World</p>
                  <p className="mt-2 font-heading text-lg font-semibold">{state.selectedEnvironment}</p>
                  <Button asChild variant="link" className="mt-1 h-auto p-0 text-xs">
                    <Link to="/environments">Change environment <ArrowRight /></Link>
                  </Button>
                </div>
                <div className="rounded-lg border bg-muted/30 p-3.5">
                  <p className="studio-kicker">Learner</p>
                  <p className="mt-2 font-heading text-lg font-semibold">{state.selectedAlgorithm}</p>
                  <Button asChild variant="link" className="mt-1 h-auto p-0 text-xs">
                    <Link to="/algorithms">Change algorithm <ArrowRight /></Link>
                  </Button>
                </div>
              </div>
              <div className="space-y-2">
                <div className="flex items-center justify-between font-mono text-[0.68rem] text-muted-foreground">
                  <span>{state.isTraining ? `Episode ${state.metrics.episode}` : "Ready for configuration"}</span>
                  <span>{progress}%</span>
                </div>
                <Progress value={progress} className="h-1.5" />
              </div>
            </div>
            <Button asChild variant={state.isTraining ? "outline" : "default"}>
              <Link to="/dashboard">{state.isTraining ? "Monitor run" : "Configure run"}<ArrowRight /></Link>
            </Button>
          </div>
        </SectionCard>

        <SectionCard title="System readiness" description="Local services required for live experiments.">
          <div className="space-y-3">
            <div className="flex items-center justify-between rounded-lg border bg-muted/25 p-3">
              <div className="flex items-center gap-2.5">
                {connectionState.isConnected ? <Wifi className="size-4 text-success" /> : <WifiOff className="size-4 text-muted-foreground" />}
                <div>
                  <p className="text-sm font-medium">Training backend</p>
                  <p className="text-xs text-muted-foreground">WebSocket transport</p>
                </div>
              </div>
              <StatusBadge status={connectionState.isConnected ? "ready" : "offline"} />
            </div>
            <div className="flex items-center justify-between rounded-lg border bg-muted/25 p-3">
              <div className="flex items-center gap-2.5">
                <Clock3 className="size-4 text-primary" />
                <div>
                  <p className="text-sm font-medium">Session persistence</p>
                  <p className="max-w-40 truncate font-mono text-[0.65rem] text-muted-foreground">{sessionId}</p>
                </div>
              </div>
              <StatusBadge status="ready" label="Local" />
            </div>
          </div>
        </SectionCard>
      </div>

      <SectionCard title="Start your next move" description="Follow the build, run, and analyze lifecycle without losing experiment context.">
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          <QuickAction title="Choose a world" description="Browse RL environments" to="/environments" icon={Gamepad2} />
          <QuickAction title="Design a reward" description="Shape agent behavior" to="/reward-policy" icon={Sparkles} />
          <QuickAction title="Schedule runs" description="Manage the experiment queue" to="/experiment-queue" icon={ListOrdered} />
          <QuickAction title="Inspect decisions" description="Open explainability tools" to="/explainable-rl" icon={SearchCode} />
        </div>
      </SectionCard>
    </div>
  );
}
