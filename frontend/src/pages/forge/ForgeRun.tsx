import { useEffect, useRef, useState } from "react";
import {
  Pause,
  Play,
  XCircle,
  Bot,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  MinusCircle,
  LayoutGrid,
  Network,
  Award,
} from "lucide-react";
import { StatusBadge, type StudioStatus } from "@/components/studio";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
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
import { getForgeVerdict, fmtSigned, fmtValue, verdictCopy } from "./forge-verdict";
import { toast } from "@/hooks/use-toast";
import { MjxRunChips } from "./MjxRunInfo";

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

  const [goalExpanded, setGoalExpanded] = useState(false);
  // Show the expand chevron only when the one-line title is actually cut off.
  const goalRef = useRef<HTMLHeadingElement>(null);
  const [goalTruncated, setGoalTruncated] = useState(false);
  useEffect(() => {
    const el = goalRef.current;
    if (!el) return;
    const measure = () => {
      if (!goalExpanded) setGoalTruncated(el.scrollWidth > el.clientWidth + 1);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [forge.goal, goalExpanded]);
  const goalIsLong = goalTruncated || goalExpanded;
  const verdict = getForgeVerdict(forge);
  const showResultBadge = isCompleted && verdict.kind != null;
  const resultTone =
    verdict.kind === "better"
      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-900 hover:bg-emerald-500/15 dark:text-emerald-300"
      : verdict.kind === "worse"
      ? "border-amber-500/40 bg-amber-500/10 text-amber-800 hover:bg-amber-500/15 dark:text-amber-300"
      : "border-border bg-muted text-muted-foreground hover:bg-muted/80";
  const ResultIcon = verdict.kind === "better" ? CheckCircle2 : verdict.kind === "worse" ? AlertTriangle : MinusCircle;

  const candidates = forge.candidates || [];
  const selectedCandidate = candidates.find((c) => c.id === selectedCandidateId) ?? null;
  const totalGens = forge.total_generations || 1;
  const genLabel = isCompleted
    ? `Complete · ${totalGens} ${totalGens === 1 ? "generation" : "generations"}`
    : isValidating
    ? "Validating winner"
    : `Gen ${Math.min((forge.current_generation ?? 0) + 1, totalGens)} of ${totalGens}`;
  const direction = forge.contract?.fitness?.direction ?? "maximize";
  const scored = candidates.filter((c) => c.score != null && c.status === "evaluated");
  const bestScore = scored.length
    ? (direction === "maximize" ? Math.max : Math.min)(...scored.map((c) => c.score as number))
    : null;
  const notifyError = (title: string) => (err: Error) =>
    toast({ title, description: err.message, variant: "destructive" });

  // Compute status summary counts
  const runningCount = candidates.filter((c) => c.status === "training").length;
  const queuedCount = candidates.filter((c) => c.status === "queued" || c.status === "draft").length;
  const evaluatedCount = candidates.filter((c) => c.status === "evaluated").length;

  const statusLine = (() => {
    const best = bestScore != null ? ` · best search score ${bestScore.toFixed(2)}` : "";
    if (isFailed) return "Failed";
    if (isPaused) return `Paused · ${genLabel}${best}`;
    if (isCompleted) {
      const ci = forge.validation?.comparison?.confidence_interval;
      if (ci && ci.lower != null && ci.upper != null) {
        const control = getForgeVerdict(forge).control.toLowerCase();
        const better = direction === "maximize" ? ci.lower > 0 : ci.upper < 0;
        const worse = direction === "maximize" ? ci.upper < 0 : ci.lower > 0;
        return better ? `Done · beat ${control}` : worse ? `Done · ${control} was better` : `Done · no clear difference vs ${control}`;
      }
      return `Done${best}`;
    }
    if (isValidating) return `Re-testing the top candidates on fresh seeds against the controls${best}`;
    if (forge.status === "cancelled") return "Cancelled";
    const work = runningCount > 0 ? `training ${runningCount}` : queuedCount > 0 ? `${queuedCount} queued` : `${evaluatedCount} evaluated`;
    return `${genLabel} · ${work}${best}`;
  })();

  const handlePause = () => pauseMutation.mutate(undefined, { onError: notifyError("Could not pause") });
  const handleResume = () => resumeMutation.mutate(undefined, { onError: notifyError("Could not resume") });
  const handleCancel = () => {
    if (confirm("Cancel this Forge run? Queued and running training jobs will be stopped.")) {
      cancelMutation.mutate(undefined, { onError: notifyError("Could not cancel") });
    }
  };

  return (
    <div className="studio-page space-y-4">
      {/* Compact run header: goal, env + status chips, result badge, controls */}
      <header className="flex flex-col gap-2 rounded-xl border border-border bg-card px-4 py-3 md:flex-row md:items-center md:justify-between md:gap-4">
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex min-w-0 items-start gap-1.5">
            <h1
              id="forge-run-goal"
              ref={goalRef}
              className={`min-w-0 font-heading text-base font-bold leading-snug text-foreground sm:text-lg ${
                goalExpanded ? "whitespace-normal break-words" : "truncate"
              }`}
              title={goalExpanded ? undefined : forge.goal}
            >
              {forge.goal}
            </h1>
            {goalIsLong && (
              <button
                type="button"
                onClick={() => setGoalExpanded((v) => !v)}
                aria-expanded={goalExpanded}
                aria-controls="forge-run-goal"
                aria-label={goalExpanded ? "Collapse goal" : "Show full goal"}
                className="mt-0.5 shrink-0 rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <ChevronDown className={`size-4 transition-transform ${goalExpanded ? "rotate-180" : ""}`} />
              </button>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="outline" className="font-mono text-xs">
              {forge.environment_id}
            </Badge>
            <MjxRunChips forge={forge} />
            <StatusBadge status={toStudioStatus(forge.status)} label={forge.status} />
            {showResultBadge ? (
              <Tooltip>
                <TooltipTrigger asChild>
                  <button
                    type="button"
                    onClick={() => setActiveTab("report")}
                    data-testid="forge-result-badge"
                    aria-describedby="forge-result-detail"
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${resultTone}`}
                  >
                    <ResultIcon className="size-3.5" aria-hidden />
                    <span>{verdictCopy(verdict.kind!, verdict.control).short}</span>
                    {verdict.winner != null && verdict.baseline != null && (
                      <span className="font-mono tabular-nums">
                        · {fmtValue(verdict.winner, verdict.unit)} vs {fmtValue(verdict.baseline, verdict.unit)}
                      </span>
                    )}
                  </button>
                </TooltipTrigger>
                <TooltipContent side="bottom" className="max-w-xs text-xs leading-relaxed">
                  <span id="forge-result-detail">
                    {verdict.metricName ? `${verdict.metricName}, ` : ""}winner vs {verdict.control.toLowerCase()}.
                    {verdict.diff != null && ` Difference ${fmtSigned(verdict.diff, verdict.unit)}`}
                    {verdict.diffCi && ` (95% CI ${fmtSigned(verdict.diffCi.lower)} to ${fmtSigned(verdict.diffCi.upper)})`}
                    {verdict.seeds != null && `, ${verdict.seeds} seeds each`}. Click for the full report.
                  </span>
                </TooltipContent>
              </Tooltip>
            ) : (
              <span className="text-xs text-muted-foreground font-mono" aria-live="polite">
                {statusLine}
              </span>
            )}
          </div>
        </div>

        {/* Action Controls */}
        {(isRunning || isPaused || isValidating) && (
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

            <Button
              variant="ghost"
              size="sm"
              onClick={handleCancel}
              disabled={cancelMutation.isPending}
              className="text-muted-foreground hover:text-destructive"
            >
              <XCircle className="size-3.5" /> Cancel
            </Button>
          </div>
        )}
      </header>

      {/* Active Agent Task Card */}
      {hasActiveAgentTask && !isCompleted && !isFailed && (
        <WaitingForAgentCard forge={forge} context="run" />
      )}

      {/* Failure Alert Banner */}
      {isFailed && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-4 text-xs text-destructive flex items-start gap-3">
          <XCircle className="size-5 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-semibold text-sm">Run failed</h4>
            <p className="text-muted-foreground">{forge.error || "An unexpected error occurred during execution."}</p>
          </div>
        </div>
      )}

      {/* Test fixture provenance banner (I3) */}
      {(forge.engine === "fake" || forge.llm_provider === "fake") && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-100 flex items-center gap-2.5">
          <AlertTriangle className="size-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <span>
            <strong>Test fixture run:</strong> reward functions come from built-in fixtures, not an LLM.
          </span>
        </div>
      )}

      {/* Main 2-Column Body Layout */}
      <div className="grid gap-4 lg:grid-cols-3">
        {/* Main Column (2/3): Candidate Grid / Tree / Report Tabs */}
        <div className="min-w-0 lg:col-span-2 space-y-4">
          <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <TabsList className="bg-muted/80 p-1">
                <TabsTrigger value="candidates" className="gap-1.5 text-xs">
                  <LayoutGrid className="size-3.5" /> Candidates ({candidates.length})
                </TabsTrigger>
                <TabsTrigger value="tree" className="gap-1.5 text-xs">
                  <Network className="size-3.5" /> Tree
                </TabsTrigger>
                {(isCompleted || isValidating || Boolean(forge.validation) || Boolean(forge.report)) && (
                  <TabsTrigger value="report" className="gap-1.5 text-xs">
                    <Award className="size-3.5" /> Report
                  </TabsTrigger>
                )}
              </TabsList>
            </div>

            <TabsContent value="candidates" className="space-y-4 mt-0">
              <CandidateGrid
                candidates={candidates}
                direction={forge.contract?.fitness?.direction ?? "maximize"}
                winnerId={forge.validation?.treatment?.candidate_id ?? null}
                onSelectCandidate={(c) => setSelectedCandidate(c)}
              />
            </TabsContent>

            <TabsContent value="tree" className="mt-0">
              <EvolutionTree
                candidates={candidates}
                direction={forge.contract?.fitness?.direction ?? "maximize"}
                winnerId={forge.validation?.treatment?.candidate_id ?? null}
                onSelectCandidate={(c) => setSelectedCandidate(c)}
              />
            </TabsContent>

            <TabsContent value="report" className="mt-0">
              <ForgeReport forge={forge} />
            </TabsContent>
          </Tabs>
        </div>

        {/* Side Column (1/3): Generation Reflection Feed & Goal Spec */}
        <div className="space-y-4">
          {/* Fitness Card */}
          {forge.contract?.fitness && (
            <section className="rounded-xl border border-border bg-card p-3 space-y-1.5">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-foreground">Goal metric</span>
                {typeof forge.contract.fitness.success_threshold === "number" && (
                  <Badge variant="outline" className="font-mono text-[0.6875rem]">
                    target {forge.contract.fitness.direction === "minimize" ? "≤" : "≥"} {forge.contract.fitness.success_threshold}
                  </Badge>
                )}
              </div>
              <p className="text-sm text-foreground line-clamp-3">
                {forge.contract.fitness.description || forge.contract.fitness.per_step_expression}
              </p>
              <details className="text-[0.6875rem] text-muted-foreground leading-normal">
                <summary className="cursor-pointer text-primary hover:underline">How it's computed</summary>
                <code className="mt-1 block rounded bg-muted/60 px-2 py-1.5 font-mono text-xs text-foreground overflow-x-auto">
                  {forge.contract.fitness.per_step_expression}
                </code>
                <p className="pt-1">
                  {forge.contract.fitness.aggregate} over the episode, {forge.contract.fitness.direction === "minimize" ? "lower" : "higher"} is better
                </p>
              </details>
            </section>
          )}

          {/* Reflections Feed */}
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="font-heading text-sm font-semibold flex items-center gap-2">
                <Bot className="size-4 text-primary" /> Reflections
              </h3>
              <span
                className="text-xs text-muted-foreground font-mono"
                title="One reflection is written after each generation except the last, which goes straight to validation."
              >
                {normalizeReflections(forge.reflections).length}{" "}
                {normalizeReflections(forge.reflections).length === 1 ? "reflection" : "reflections"}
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
