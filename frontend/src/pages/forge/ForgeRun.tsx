import { useState, useMemo } from "react";
import { Link } from "react-router-dom";
import {
  Pause,
  Play,
  XCircle,
  Clock,
  Sparkles,
  Bot,
  Layers,
  ArrowLeft,
  Crown,
  AlertTriangle,
  RotateCcw,
  CheckCircle2,
  FileText,
  LayoutGrid,
  Network,
  Award,
} from "lucide-react";
import { PageHeader, StatusBadge, type StudioStatus } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  ForgeRecord,
  RewardCandidate,
  usePauseForge,
  useResumeForge,
  useCancelForge,
  useAgentTasks,
  normalizeReflections,
} from "./forge-data";
import { CandidateGrid } from "./CandidateGrid";
import { CandidateDrawer } from "./CandidateDrawer";
import { EvolutionTree } from "./EvolutionTree";
import { ForgeReport } from "./ForgeReport";
import { ReflectionFeed } from "./ReflectionFeed";
import { WaitingForAgentCard } from "./WaitingForAgentCard";
import { API_BASE } from "@/lib/backend";
import { toast } from "@/hooks/use-toast";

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

export default function ForgeRun({
  forge,
}: {
  forge: ForgeRecord;
}) {
  const pauseMutation = usePauseForge(forge.id);
  const resumeMutation = useResumeForge(forge.id);
  const cancelMutation = useCancelForge(forge.id);
  const { data: agentTasks } = useAgentTasks(forge.id);

  // Track the selection by id so the drawer always shows the latest live data.
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);
  const setSelectedCandidate = (c: RewardCandidate | null) => setSelectedCandidateId(c?.id ?? null);

  const isRunning = forge.status === "running";
  const isPaused = forge.status === "paused";
  const isValidating = forge.status === "validating";
  const isCompleted = forge.status === "completed";
  const isFailed = forge.status === "failed";
  const hasActiveAgentTask = Boolean(
    forge.engine === "agent" &&
    agentTasks?.some((t) => t.status === "pending" || t.status === "claimed")
  );

  const [activeTab, setActiveTab] = useState<string>(
    isCompleted || isValidating ? "report" : "candidates"
  );

  const candidates = forge.candidates || [];
  const selectedCandidate = candidates.find((c) => c.id === selectedCandidateId) ?? null;
  const totalGens = forge.total_generations || 1;
  const genLabel = isCompleted
    ? `Complete · ${totalGens} ${totalGens === 1 ? "generation" : "generations"}`
    : isValidating
    ? "Validating winner"
    : `Gen ${Math.min((forge.current_generation ?? 0) + 1, totalGens)} of ${totalGens}`;
  const notifyError = (title: string) => (err: Error) =>
    toast({ title, description: err.message, variant: "destructive" });

  // Compute status summary counts
  const runningCount = candidates.filter((c) => c.status === "training").length;
  const queuedCount = candidates.filter((c) => c.status === "queued" || c.status === "draft").length;
  const evaluatedCount = candidates.filter((c) => c.status === "evaluated").length;

  const handlePause = () => pauseMutation.mutate(undefined, { onError: notifyError("Could not pause") });
  const handleResume = () => resumeMutation.mutate(undefined, { onError: notifyError("Could not resume") });
  const handleCancel = () => {
    if (confirm("Cancel this Forge run? Queued and running training jobs will be stopped.")) {
      cancelMutation.mutate(undefined, { onError: notifyError("Could not cancel") });
    }
  };

  return (
    <div className="studio-page space-y-6">
      {/* Top Header Strip */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 rounded-xl border border-border bg-card p-5">
        <div className="space-y-1.5 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-heading text-lg font-bold truncate max-w-xl">
              {forge.goal}
            </span>
            <Badge variant="outline" className="font-mono text-xs">
              {forge.environment_id}
            </Badge>
            <StatusBadge status={toStudioStatus(forge.status)} label={forge.status} />
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground font-mono">
            <span>{genLabel}</span>
            <span>·</span>
            <span>{runningCount} training</span>
            <span>·</span>
            <span>{queuedCount} queued</span>
            <span>·</span>
            <span>{evaluatedCount} evaluated</span>
          </div>
        </div>

        {/* Action Controls */}
        <div className="flex items-center gap-2 shrink-0">
          {isRunning && (
            <Button
              variant="outline"
              size="sm"
              onClick={handlePause}
              disabled={pauseMutation.isPending}
            >
              <Pause className="size-3.5" /> Pause
            </Button>
          )}

          {isPaused && (
            <Button
              size="sm"
              onClick={handleResume}
              disabled={resumeMutation.isPending}
            >
              <Play className="size-3.5 fill-current" /> Resume
            </Button>
          )}

          {(isRunning || isPaused || isValidating) && (
            <Button
              variant="ghost"
              size="sm"
              onClick={handleCancel}
              disabled={cancelMutation.isPending}
              className="text-muted-foreground hover:text-destructive"
            >
              <XCircle className="size-3.5" /> Cancel
            </Button>
          )}

          {isCompleted && forge.report && (
            <Button asChild size="sm" variant="outline">
              <a href={`${API_BASE}/api/forge/${forge.id}/report.md`} download={`forge-${forge.id}-report.md`}>
                <FileText className="size-3.5" /> Export Report
              </a>
            </Button>
          )}
        </div>
      </div>

      {/* Active Agent Task Card */}
      {hasActiveAgentTask && !isCompleted && !isFailed && (
        <WaitingForAgentCard forge={forge} context="run" />
      )}

      {/* Failure Alert Banner */}
      {isFailed && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-4 text-xs text-destructive flex items-start gap-3">
          <XCircle className="size-5 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-semibold text-sm">Forge Run Failed</h4>
            <p className="text-muted-foreground">{forge.error || "An unexpected error occurred during execution."}</p>
          </div>
        </div>
      )}

      {/* Offline Demo Mode Banner (I3) */}
      {(forge.engine === "fake" || forge.llm_provider === "fake") && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-100 flex items-center gap-2.5">
          <AlertTriangle className="size-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <span>
            <strong>Offline demo mode:</strong> reward functions come from test fixtures, not an active LLM.
          </span>
        </div>
      )}

      {/* Validating Banner */}
      {isValidating && (
        <div className="rounded-xl border border-primary/40 bg-primary/5 p-4 text-xs text-primary flex items-start gap-3">
          <Sparkles className="size-5 shrink-0 mt-0.5 animate-spin" />
          <div className="space-y-1">
            <h4 className="font-semibold text-sm text-foreground">Multi-Seed Validation in Progress</h4>
            <p className="text-muted-foreground">
              Evaluating winner candidate against the default environment baseline across multiple random seeds with statistical significance bounds.
            </p>
          </div>
        </div>
      )}

      {/* Completed Success Headline */}
      {isCompleted && forge.report?.headline && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-4 text-xs flex items-start gap-3">
          <CheckCircle2 className="size-5 shrink-0 mt-0.5 text-emerald-600 dark:text-emerald-400" />
          <div className="space-y-1">
            <h4 className="font-semibold text-sm text-emerald-700 dark:text-emerald-300">Search & Validation Complete</h4>
            <p className="text-foreground/80 leading-relaxed">{String(forge.report.headline)}</p>
          </div>
        </div>
      )}

      {/* Main 2-Column Body Layout */}
      <div className="grid gap-6 lg:grid-cols-3">
        {/* Main Column (2/3): Candidate Grid / Tree / Report Tabs */}
        <div className="lg:col-span-2 space-y-4">
          <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <TabsList className="bg-muted/80 p-1">
                <TabsTrigger value="candidates" className="gap-1.5 text-xs">
                  <LayoutGrid className="size-3.5" /> Candidates ({candidates.length})
                </TabsTrigger>
                <TabsTrigger value="tree" className="gap-1.5 text-xs">
                  <Network className="size-3.5" /> Evolution Tree
                </TabsTrigger>
                {(isCompleted || isValidating || Boolean(forge.validation) || Boolean(forge.report)) && (
                  <TabsTrigger value="report" className="gap-1.5 text-xs">
                    <Award className="size-3.5" /> Validation Report
                  </TabsTrigger>
                )}
              </TabsList>
              <span className="text-xs text-muted-foreground hidden sm:inline">
                {activeTab === "candidates" && "Click any candidate to inspect telemetry"}
                {activeTab === "tree" && "Interactive candidate pedigree graph"}
                {activeTab === "report" && "95% bootstrap CI comparison vs baseline"}
              </span>
            </div>

            <TabsContent value="candidates" className="space-y-4 mt-0">
              <CandidateGrid
                candidates={candidates}
                direction={forge.contract?.fitness?.direction ?? "maximize"}
                onSelectCandidate={(c) => setSelectedCandidate(c)}
              />
            </TabsContent>

            <TabsContent value="tree" className="mt-0">
              <EvolutionTree
                candidates={candidates}
                direction={forge.contract?.fitness?.direction ?? "maximize"}
                onSelectCandidate={(c) => setSelectedCandidate(c)}
              />
            </TabsContent>

            <TabsContent value="report" className="mt-0">
              <ForgeReport forge={forge} />
            </TabsContent>
          </Tabs>
        </div>

        {/* Side Column (1/3): Generation Reflection Feed & Goal Spec */}
        <div className="space-y-6">
          {/* Target Fitness Metric Card */}
          <section className="rounded-xl border border-border bg-card p-4 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-foreground">Target Fitness Metric</span>
              <Badge variant="outline" className="font-mono text-[0.65rem] uppercase">
                {forge.contract?.fitness?.aggregate} ({forge.contract?.fitness?.direction})
              </Badge>
            </div>
            <code className="block rounded bg-muted/60 p-2 font-mono text-xs text-foreground overflow-x-auto">
              {forge.contract?.fitness?.per_step_expression}
            </code>
            <p className="text-[0.7rem] text-muted-foreground leading-normal">
              {forge.contract?.fitness?.description}
            </p>
          </section>

          {/* Reflections Feed */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="font-heading text-sm font-semibold flex items-center gap-2">
                <Bot className="size-4 text-primary" /> LLM Reflection Feed
              </h3>
              <span className="text-xs text-muted-foreground font-mono">
                {normalizeReflections(forge.reflections).length}{" "}
                {normalizeReflections(forge.reflections).length === 1 ? "generation" : "generations"}
              </span>
            </div>

            <ReflectionFeed reflections={forge.reflections} candidates={candidates} />
          </section>
        </div>
      </div>

      {/* Candidate Detail Drawer */}
      <CandidateDrawer
        candidate={selectedCandidate}
        forgeId={forge.id}
        forgeStatus={forge.status}
        isFixture={forge.engine === "fake" || forge.llm_model === "fake-fixture"}
        open={Boolean(selectedCandidate)}
        onClose={() => setSelectedCandidate(null)}
      />
    </div>
  );
}
