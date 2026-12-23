import { useState, useMemo, type ReactNode } from "react";
import { MjxProvenanceLine } from "./MjxRunInfo";
import { Link } from "react-router-dom";
import {
  Crown,
  Download,
  Copy,
  Check,
  CheckCircle2,
  AlertTriangle,
  MinusCircle,
  Film,
  ExternalLink,
  BarChart3,
  FileText,
  ShieldCheck,
  ShieldAlert,
  ChevronRight,
  Loader2,
  Target,
  TrendingUp,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { API_BASE, backendAsset } from "@/lib/backend";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { EVIDENCE_COPY, SCORE_ROLE_COPY, evidenceLevel, seedsLabel } from "@/lib/evidence";
import { toast } from "@/hooks/use-toast";
import {
  ForgeRecord,
  RewardCandidate,
  normalizeReflections,
  usePromoteCandidate,
} from "./forge-data";
import { getForgeVerdict, fmtSigned, fmtValue, verdictCopy } from "./forge-verdict";
import { renderSafeMarkdown, summarize } from "./reflection-text";
import { GenerationProgressChart, TrainingCurvesChart } from "./ProgressCharts";

interface ForgeReportProps {
  forge: ForgeRecord;
}

/** Native <details> disclosure: keyboard accessible, collapsed by default. */
function Disclosure({
  title,
  hint,
  children,
  defaultOpen = false,
}: {
  title: string;
  hint?: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
}) {
  return (
    <details className="group border-b border-border/70 last:border-b-0" open={defaultOpen}>
      <summary className="flex cursor-pointer list-none items-center gap-3 px-4 py-3.5 hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring sm:px-5 [&::-webkit-details-marker]:hidden">
        <ChevronRight className="size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-90" aria-hidden />
        <span className="font-heading text-sm font-semibold text-foreground">{title}</span>
        {hint && <span className="ml-auto hidden truncate pl-2 text-right text-xs text-muted-foreground sm:block">{hint}</span>}
      </summary>
      <div className="space-y-4 px-4 pb-5 pt-1 text-sm sm:px-5 sm:pl-12">{children}</div>
    </details>
  );
}

function StatTile({
  label,
  value,
  tone = "default",
  sub,
}: {
  label: string;
  value: string;
  tone?: "default" | "primary" | "muted";
  sub?: string;
}) {
  return (
    <div
      className={`min-w-0 rounded-lg border px-3.5 py-3 ${
        tone === "primary" ? "border-primary/30 bg-primary/5" : "border-border bg-muted/30"
      }`}
    >
      <div className="truncate text-xs text-muted-foreground" title={sub ? `${label} · ${sub}` : label}>
        {label}
      </div>
      <div
        className={`mt-0.5 font-heading text-2xl font-bold tabular-nums tracking-tight sm:text-3xl ${
          tone === "primary" ? "text-primary" : tone === "muted" ? "text-muted-foreground" : "text-foreground"
        }`}
      >
        {value}
      </div>
      {sub && <div className="line-clamp-2 text-[0.6875rem] text-muted-foreground">{sub}</div>}
    </div>
  );
}

function VideoPane({ label, src, winner, emptyText }: { label: ReactNode; src: string | null; winner?: boolean; emptyText: string }) {
  return (
    <figure className="space-y-1.5">
      <figcaption className={`flex items-center gap-1.5 text-xs ${winner ? "font-semibold text-foreground" : "font-medium text-muted-foreground"}`}>
        {label}
      </figcaption>
      <div
        className={`flex aspect-video w-full items-center justify-center overflow-hidden rounded-lg border bg-black/80 ${
          winner ? "border-primary/50 ring-1 ring-primary/20" : "border-border"
        }`}
      >
        {src ? (
          <video controls playsInline preload="metadata" className="h-full w-full object-contain" src={backendAsset(src)} />
        ) : (
          <div className="flex flex-col items-center gap-2 p-4 text-center text-xs text-muted-foreground">
            <Film className="size-6 text-muted-foreground/50" aria-hidden />
            <span>{emptyText}</span>
          </div>
        )}
      </div>
    </figure>
  );
}

export function ForgeReport({ forge }: ForgeReportProps) {
  const [copiedJson, setCopiedJson] = useState(false);
  const [promotedSuccess, setPromotedSuccess] = useState<string | null>(null);
  const [progressView, setProgressView] = useState<"generations" | "training">("generations");

  const validation = forge.validation;
  const comparison = validation?.comparison;
  const baseline = validation?.baseline;
  const treatment = validation?.treatment;
  const verdict = getForgeVerdict(forge);
  const defaultWasBetter = verdict.kind === "worse";
  const unit = verdict.unit;

  const isFinal = forge.status === "completed";
  const isValidating = forge.status === "validating";
  const report = (forge.report ?? {}) as {
    headline?: string;
    ceiling_caveat?: string | null;
    best_candidate?: { id?: string } | null;
  };

  // Winner: the candidate the backend validated (report.best_candidate), else same ranking rule.
  const winner = useMemo<RewardCandidate | null>(() => {
    if (!forge.candidates || forge.candidates.length === 0) return null;
    const reported = report.best_candidate?.id && forge.candidates.find((c) => c.id === report.best_candidate?.id);
    if (reported) return reported;
    const evaluated = forge.candidates.filter((c) => c.status === "evaluated" && c.score !== null);
    if (evaluated.length === 0) return null;
    const clean = evaluated.filter((c) => !(c.flags || []).some((f) => f.severity === "high"));
    const pool = clean.length > 0 ? clean : evaluated;
    const direction = forge.contract?.fitness?.direction ?? "maximize";
    const sorted = [...pool].sort((a, b) => {
      const sa = a.score ?? -Infinity;
      const sb = b.score ?? -Infinity;
      return direction === "maximize" ? sb - sa : sa - sb;
    });
    return sorted[0] || null;
  }, [forge.candidates, forge.contract?.fitness?.direction, report.best_candidate?.id]);

  const promoteMutation = usePromoteCandidate(forge.id);

  const handlePromote = async () => {
    if (!winner) return;
    try {
      const res = await promoteMutation.mutateAsync(winner.id);
      setPromotedSuccess(res.policy_id || "promoted");
    } catch (err) {
      toast({ title: "Promotion failed", description: (err as Error).message, variant: "destructive" });
    }
  };

  const handleCopyJson = () => {
    if (!winner) return;
    const json = JSON.stringify(
      {
        label: winner.label,
        strategy: winner.strategy,
        base_reward_mode: winner.base_reward_mode,
        terms: winner.terms,
        fitness: forge.contract?.fitness,
      },
      null,
      2
    );
    navigator.clipboard.writeText(json);
    setCopiedJson(true);
    setTimeout(() => setCopiedJson(false), 2000);
  };

  // Precise one-line headline (backend report first, else derived from the validation block).
  const headline = useMemo(() => {
    if (report.headline) return report.headline;
    if (isValidating) return "Re-testing the top candidates on fresh seeds against the controls…";
    if (comparison && baseline && treatment) {
      const bEst = baseline.estimate;
      const tEst = treatment.estimate;
      const ci = comparison.confidence_interval;
      const seeds = comparison.paired_training_seeds || 5;
      const desc = forge.contract?.fitness?.description?.trim().replace(/\.$/, "");
      const fitnessName = desc && desc.length <= 40 ? desc : "fitness";
      if (bEst !== null && tEst !== null && ci) {
        const rel = ((tEst - bEst) / Math.abs(bEst || 1)) * 100;
        const sign = rel >= 0 ? "+" : "";
        if (ci.lower > 0) {
          return `Forge reward beat the default reward on ${fitnessName}: ${tEst.toFixed(2)} vs ${bEst.toFixed(2)} (${sign}${rel.toFixed(1)}%, 95% CI [${ci.lower.toFixed(2)}, ${ci.upper.toFixed(2)}], ${seeds} seeds each).`;
        } else if (ci.upper < 0) {
          return `Forge reward underperformed default reward on ${fitnessName}: ${tEst.toFixed(2)} vs ${bEst.toFixed(2)} (${sign}${rel.toFixed(1)}%, 95% CI [${ci.lower.toFixed(2)}, ${ci.upper.toFixed(2)}], ${seeds} seeds each).`;
        } else {
          return `Forge reward showed no statistically significant difference vs default on ${fitnessName}: ${tEst.toFixed(2)} vs ${bEst.toFixed(2)} (95% CI [${ci.lower.toFixed(2)}, ${ci.upper.toFixed(2)}], ${seeds} seeds each).`;
        }
      }
    }
    return "Validation pending.";
  }, [report.headline, isValidating, comparison, baseline, treatment, forge.contract?.fitness?.description]);

  const claimReady = Boolean(comparison?.claim_ready && baseline?.claim_ready && treatment?.claim_ready);
  const level = evidenceLevel(claimReady);
  const issues = Array.from(new Set([...(baseline?.issues || []), ...(treatment?.issues || [])]));
  const anyFailedSeeds =
    (baseline?.failed_training_seeds?.length ?? 0) + (treatment?.failed_training_seeds?.length ?? 0) > 0;
  // Dedupe and drop caveats that don't apply to this run.
  const limitations = Array.from(
    new Set([...(baseline?.limitations || []), ...(treatment?.limitations || [])])
  ).filter((lim) => anyFailedSeeds || !lim.startsWith("Failed training runs"));
  if (report.ceiling_caveat) limitations.unshift(report.ceiling_caveat);
  const caveatCount = issues.length + limitations.length;

  // CI chart on an absolute axis starting at 0 (or the lowest value if negative) so bars are proportional.
  const hasValidation = baseline?.estimate != null && treatment?.estimate != null;
  const baseEst = baseline?.estimate ?? 0;
  const treatEst = treatment?.estimate ?? 0;
  const baseCi = baseline?.confidence_interval;
  const treatCi = treatment?.confidence_interval;
  const threshold = verdict.threshold;
  const seedValues = [...(baseline?.per_training_seed ?? []), ...(treatment?.per_training_seed ?? [])].map((p) => p.estimate);
  const axisMin = Math.min(0, baseCi?.lower ?? baseEst, treatCi?.lower ?? treatEst, baseEst, treatEst, ...seedValues);
  const rawMax = Math.max(baseCi?.upper ?? baseEst, treatCi?.upper ?? treatEst, baseEst, treatEst, threshold ?? 0, ...seedValues);
  const axisMax = rawMax > axisMin ? rawMax * 1.05 : axisMin + 1;
  const rangeSpan = axisMax - axisMin;
  const getPct = (val: number) => Math.max(0, Math.min(100, ((val - axisMin) / rangeSpan) * 100));
  const axisDigits = rangeSpan < 10 ? 2 : 0;
  const fmtAxis = (v: number) => fmtValue(v, null, axisDigits);
  const zeroPct = getPct(0);
  const baselineVideo = baseline?.video_url ?? null;
  const winnerVideo = treatment?.video_url ?? winner?.evaluation?.video_url ?? null;

  const isFixture = forge.engine === "fake" || forge.llm_model === "fake-fixture";
  const isAgent = forge.engine === "agent" || forge.llm_provider === "mcp-agent";
  const seeds = verdict.seeds ?? treatment?.independent_training_runs ?? null;
  const reflections = normalizeReflections(forge.reflections).sort((a, b) => a.generation - b.generation);
  const generations = Array.from(new Set((forge.candidates || []).map((c) => c.generation))).sort((a, b) => a - b);
  const hasProgressData = (forge.candidates || []).some((c) => c.status === "evaluated" && typeof c.score === "number");
  const betterWord = verdict.direction === "minimize" ? "lower" : "higher";

  // Plain-language verdict
  const VerdictIcon =
    verdict.kind === "better" ? CheckCircle2 : verdict.kind === "worse" ? AlertTriangle : isValidating ? Loader2 : MinusCircle;
  const verdictTitle = verdict.kind
    ? verdictCopy(verdict.kind, verdict.control).title
    : isValidating
    ? "Re-testing the winner on fresh seeds…"
    : "No validation results yet";
  const verdictTone =
    verdict.kind === "better"
      ? "text-emerald-600 dark:text-emerald-400"
      : verdict.kind === "worse"
      ? "text-amber-600 dark:text-amber-400"
      : "text-muted-foreground";

  return (
    <div className="min-w-0 space-y-4">
      {/* 1. Hero verdict */}
      <section aria-labelledby="forge-verdict-title" className="space-y-4 rounded-xl border border-primary/25 bg-card p-4 shadow-sm sm:p-6">
        <div className="flex items-center justify-end gap-3">
          <Tooltip>
            <TooltipTrigger asChild>
              {claimReady ? (
                <Badge tabIndex={0} className="cursor-help gap-1.5 border-emerald-600/40 bg-emerald-100 font-mono text-xs text-emerald-900 hover:bg-emerald-100 dark:border-emerald-400/30 dark:bg-emerald-950 dark:text-emerald-200 dark:hover:bg-emerald-950">
                  <ShieldCheck className="size-3.5" aria-hidden /> {EVIDENCE_COPY[level].label}
                  {seeds != null && <span className="font-normal"> · {seedsLabel(seeds)}</span>}
                </Badge>
              ) : (
                <Badge tabIndex={0} variant="outline" className="cursor-help gap-1.5 border-amber-600/50 font-mono text-xs text-amber-800 dark:border-amber-400/40 dark:text-amber-300">
                  <ShieldAlert className="size-3.5" aria-hidden /> {EVIDENCE_COPY[level].label}
                  {seeds != null && <span className="font-normal"> · {seedsLabel(seeds)}</span>}
                </Badge>
              )}
            </TooltipTrigger>
            <TooltipContent side="left" className="max-w-xs text-xs leading-relaxed">
              {EVIDENCE_COPY[level].tooltip} See “How confident is this?” below.
            </TooltipContent>
          </Tooltip>
        </div>

        <div className="space-y-1.5">
          <h2 id="forge-verdict-title" className="flex items-start gap-2.5 font-heading text-xl font-bold leading-tight text-foreground sm:text-2xl">
            <VerdictIcon className={`mt-0.5 size-6 shrink-0 ${verdictTone} ${isValidating && !verdict.kind ? "animate-spin" : ""}`} aria-hidden />
            {verdictTitle}
          </h2>
          {verdict.metricName && (
            <p className="text-sm text-muted-foreground sm:pl-[2.125rem]">
              Measured by <span className="font-medium text-foreground">{verdict.metricName.toLowerCase()}</span> ({betterWord} is better)
              {seeds != null && <>, averaged over {seeds} training runs each</>}.
            </p>
          )}
        </div>

        {hasValidation && (
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
            <StatTile label={`Forge's reward · ${SCORE_ROLE_COPY.validated.label}`} value={fmtValue(treatEst, unit)} tone="primary" sub={[winner?.label, seedsLabel(seeds)].filter(Boolean).join(" · ")} />
            <StatTile label={`${verdict.control} · ${SCORE_ROLE_COPY.validated.label}`} value={fmtValue(baseEst, unit)} tone="muted" sub={[verdict.control, seedsLabel(seeds)].filter(Boolean).join(" · ")} />
            {verdict.diff != null && (
              <div className="col-span-2 sm:col-span-1">
                <StatTile label="Difference" value={fmtSigned(verdict.diff, unit)} sub={verdict.metTarget != null && threshold != null ? `Target ${verdict.direction === "minimize" ? "≤" : "≥"} ${fmtValue(threshold, unit)}: ${verdict.metTarget ? "reached" : "not reached"}` : undefined} />
              </div>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2 pt-1">
          {winner && !IS_PUBLIC_MODE && (
            <Button
              onClick={handlePromote}
              disabled={promoteMutation.isPending || Boolean(promotedSuccess) || !isFinal}
              title={
                !isFinal
                  ? "Available once multi-seed validation completes"
                  : defaultWasBetter
                  ? `${verdict.control} did better than this winner`
                  : "Save the winning policy to the Policy Library"
              }
              variant={defaultWasBetter ? "outline" : "default"}
              className="gap-2"
            >
              <Crown className="size-4 fill-current" />
              {promotedSuccess
                ? "Promoted"
                : promoteMutation.isPending
                ? "Promoting…"
                : defaultWasBetter
                ? "Promote anyway"
                : "Promote winner"}
            </Button>
          )}

          {promotedSuccess && !IS_PUBLIC_MODE && (
            <Button asChild variant="outline" size="sm">
              <Link
                to={promotedSuccess !== "promoted" ? `/policies/${promotedSuccess}` : "/policies"}
                className="gap-1.5 text-emerald-700 dark:text-emerald-300"
              >
                <Check className="size-3.5" /> View in Policy Library
                <ExternalLink className="size-3" />
              </Link>
            </Button>
          )}

          <Button asChild variant="outline" size="sm">
            <a href={`${API_BASE}/api/forge/${forge.id}/report.md`} download={`forge-${forge.id}-report.md`} className="gap-1.5">
              <FileText className="size-3.5" aria-hidden /> Download report (.md)
            </a>
          </Button>

          {isFinal && (
            <Button asChild variant="outline" size="sm">
              <a href={`${API_BASE}/api/forge/${forge.id}/showcase`} download={`showcase-${forge.id}.zip`} className="gap-1.5">
                <Download className="size-3.5" aria-hidden /> Download showcase bundle
              </a>
            </Button>
          )}
        </div>
      </section>

      {/* 2. Watch the difference */}
      <section aria-labelledby="forge-videos-title" className="space-y-3 rounded-xl border border-border bg-card p-4 sm:p-5">
        <h3 id="forge-videos-title" className="flex items-center gap-2 font-heading text-sm font-semibold text-foreground">
          <Film className="size-4 text-primary" aria-hidden /> Watch the difference
        </h3>
        <div className="grid gap-3 sm:grid-cols-2">
          <VideoPane label={verdict.control} src={baselineVideo} emptyText={isValidating ? "Still training…" : "No video recorded."} />
          <VideoPane
            winner
            label={
              <>
                <Crown className="size-3 text-amber-500" aria-hidden /> Forge's reward
                {winner?.label && <span className="truncate font-normal text-muted-foreground">· {winner.label}</span>}
              </>
            }
            src={winnerVideo}
            emptyText="No video recorded."
          />
        </div>
      </section>

      {/* 3. Progress over generations */}
      {hasProgressData && (
        <section aria-labelledby="forge-progress-title" className="space-y-3 rounded-xl border border-border bg-card p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 id="forge-progress-title" className="flex items-center gap-2 font-heading text-sm font-semibold text-foreground">
              <TrendingUp className="size-4 text-primary" aria-hidden /> How it improved
            </h3>
            <div role="tablist" aria-label="Progress view" className="inline-flex rounded-md bg-muted p-0.5 text-xs">
              {(["generations", "training"] as const).map((view) => (
                <button
                  key={view}
                  type="button"
                  role="tab"
                  aria-selected={progressView === view}
                  onClick={() => setProgressView(view)}
                  className={`rounded px-2.5 py-1 transition-colors ${progressView === view ? "bg-card font-medium text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"}`}
                >
                  {view === "generations" ? "By generation" : "During training"}
                </button>
              ))}
            </div>
          </div>
          {progressView === "generations" ? (
            <GenerationProgressChart
              candidates={forge.candidates}
              direction={verdict.direction}
              winnerId={winner?.id ?? null}
              unit={unit}
              threshold={threshold}
              defaultReward={baseline?.estimate ?? null}
              controlLabel={verdict.control}
              randomBaseline={typeof forge.settings?.random_baseline_fitness === "number" ? forge.settings.random_baseline_fitness : null}
            />
          ) : (
            <TrainingCurvesChart candidates={forge.candidates} winnerId={winner?.id ?? null} unit={unit} threshold={threshold} />
          )}
          {progressView === "generations" && (
            <p className="text-[0.6875rem] text-muted-foreground">
              Each dot is one reward's {SCORE_ROLE_COPY.search.label.toLowerCase()}: one training seed, measured during the search.
              {baseline?.estimate != null && <> The “{verdict.control.toLowerCase()}” line comes from the final re-test ({seeds ?? "several"} runs), so it is a reference, not a same-run comparison.</>}
            </p>
          )}
        </section>
      )}

      {/* 4. Small comparison chart */}
      <section aria-labelledby="forge-chart-title" className="space-y-4 rounded-xl border border-border bg-card p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2">
          <h3 id="forge-chart-title" className="flex items-center gap-2 font-heading text-sm font-semibold text-foreground">
            <BarChart3 className="size-4 text-primary" aria-hidden /> Winner vs {verdict.control.toLowerCase()}
          </h3>
        </div>

        {!hasValidation ? (
          <div className="rounded-lg border border-dashed border-border p-6 text-center text-xs text-muted-foreground">
            {isValidating ? "Validation is running." : "No validation results."}
          </div>
        ) : (
          <div className="space-y-3">
            {[
              { key: "base", label: verdict.control, est: baseEst, ci: baseCi, primary: false, seeds: baseline?.per_training_seed ?? [] },
              { key: "treat", label: "Forge's reward", est: treatEst, ci: treatCi, primary: true, seeds: treatment?.per_training_seed ?? [] },
            ].map((row) => {
              const from = Math.min(zeroPct, getPct(row.est));
              const to = Math.max(zeroPct, getPct(row.est));
              const ciText = row.ci ? `95% CI ${fmtValue(row.ci.lower, unit)} to ${fmtValue(row.ci.upper, unit)}` : undefined;
              return (
                <div key={row.key} className="grid grid-cols-[5.5rem_1fr_auto] items-center gap-2 sm:grid-cols-[8rem_1fr_auto] sm:gap-3">
                  <span className={`truncate text-xs ${row.primary ? "font-semibold text-foreground" : "text-muted-foreground"}`}>{row.label}</span>
                  <div
                    className="relative h-6 rounded bg-muted/50"
                    role="img"
                    aria-label={`${row.label}: ${fmtValue(row.est, unit)}${ciText ? ` (${ciText})` : ""}`}
                    title={ciText}
                  >
                    {/* zero line */}
                    {axisMin < 0 && <div className="absolute inset-y-0 w-px bg-foreground/30" style={{ left: `${zeroPct}%` }} />}
                    {/* bar from zero to estimate */}
                    <div
                      className={`absolute inset-y-1 rounded-sm ${row.primary ? "bg-primary/70" : "bg-muted-foreground/40"}`}
                      style={{ left: `${from}%`, width: `${Math.max(0.6, to - from)}%` }}
                    />
                    {/* CI band */}
                    {row.ci && (
                      <div
                        className={`absolute inset-y-0 rounded-sm ${row.primary ? "bg-primary/25" : "bg-muted-foreground/25"}`}
                        style={{ left: `${getPct(row.ci.lower)}%`, width: `${Math.max(0.8, getPct(row.ci.upper) - getPct(row.ci.lower))}%` }}
                      />
                    )}
                    {threshold != null && (
                      <div
                        className="absolute -inset-y-1 w-0 border-l border-dashed border-emerald-600/70 dark:border-emerald-400/70"
                        style={{ left: `${getPct(threshold)}%` }}
                      />
                    )}
                    {/* one dot per independent training seed */}
                    {row.seeds.map((sd) => (
                      <span
                        key={sd.training_seed}
                        title={`Seed ${sd.training_seed}: ${fmtValue(sd.estimate, unit)}`}
                        className={`absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card ${row.primary ? "bg-primary" : "bg-muted-foreground"}`}
                        style={{ left: `${getPct(sd.estimate)}%` }}
                      />
                    ))}
                  </div>
                  <span className={`w-16 text-right font-mono sm:w-20 text-xs tabular-nums ${row.primary ? "font-bold text-primary" : "text-muted-foreground"}`}>
                    {fmtValue(row.est, unit)}
                  </span>
                </div>
              );
            })}
            <div className="grid grid-cols-[5.5rem_1fr_auto] gap-2 sm:grid-cols-[8rem_1fr_auto] sm:gap-3">
              <span />
              <div className="relative flex h-4 justify-between font-mono text-[0.6875rem] text-muted-foreground">
                <span>{fmtAxis(axisMin)}</span>
                {threshold != null && (
                  <span
                    className="absolute top-0 hidden -translate-x-1/2 items-center gap-1 whitespace-nowrap sm:flex text-emerald-700 dark:text-emerald-400"
                    style={{ left: `${Math.min(85, Math.max(15, getPct(threshold)))}%` }}
                  >
                    <Target className="size-3" aria-hidden /> target {fmtValue(threshold, unit, axisDigits)}
                  </span>
                )}
                <span>{fmtAxis(axisMax)}</span>
              </div>
              <span className="w-16 sm:w-20" />
            </div>
            <p className="text-[0.6875rem] text-muted-foreground">
              Bars show the average result, dots are individual training runs, and the lighter band is the 95% confidence range
              {threshold != null && <>; the dashed line is the target ({fmtValue(threshold, unit)})</>}.
            </p>
          </div>
        )}
      </section>

      <MjxProvenanceLine forge={forge} />

      {/* 5. Details on demand */}
      <section aria-label="Report details" className="overflow-hidden rounded-xl border border-border bg-card">
        <Disclosure
          title="How confident is this?"
          hint={
            <>
              {EVIDENCE_COPY[level].label}
              {seeds != null && ` · ${seeds} seeds`}
              {caveatCount > 0 && ` · ${caveatCount} caveat${caveatCount === 1 ? "" : "s"}`}
            </>
          }
        >
          <p className="font-medium leading-relaxed text-foreground">{String(headline)}</p>

          {hasValidation && (
            <dl className="grid gap-x-6 gap-y-2 text-xs sm:grid-cols-2">
              {baseCi && (
                <div>
                  <dt className="text-muted-foreground">{verdict.control}, 95% CI</dt>
                  <dd className="font-mono">{fmtValue(baseCi.lower)} to {fmtValue(baseCi.upper)}</dd>
                </div>
              )}
              {treatCi && (
                <div>
                  <dt className="text-muted-foreground">Forge's reward, 95% CI</dt>
                  <dd className="font-mono">{fmtValue(treatCi.lower)} to {fmtValue(treatCi.upper)}</dd>
                </div>
              )}
              {verdict.diffCi && (
                <div>
                  <dt className="text-muted-foreground">Difference, 95% CI</dt>
                  <dd className="font-mono">{fmtSigned(verdict.diffCi.lower)} to {fmtSigned(verdict.diffCi.upper)}</dd>
                </div>
              )}
              {treatment?.evaluation_episodes != null && (
                <div>
                  <dt className="text-muted-foreground">Evaluation episodes per condition</dt>
                  <dd className="font-mono">{treatment.evaluation_episodes}</dd>
                </div>
              )}
            </dl>
          )}

          {(baseline?.per_training_seed?.length ?? 0) > 0 && (
            <div className="overflow-x-auto rounded-lg border border-border">
              <table className="w-full text-left font-mono text-xs">
                <caption className="sr-only">Result per training seed</caption>
                <thead className="border-b border-border bg-muted/60 text-[0.6875rem] text-muted-foreground">
                  <tr>
                    <th className="px-3 py-2">Seed</th>
                    <th className="px-3 py-2 text-right">Control</th>
                    <th className="px-3 py-2 text-right">Forge</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {baseline!.per_training_seed!.map((row) => {
                    const t = treatment?.per_training_seed?.find((x) => x.training_seed === row.training_seed);
                    return (
                      <tr key={row.training_seed}>
                        <td className="px-3 py-1.5">{row.training_seed}</td>
                        <td className="px-3 py-1.5 text-right text-muted-foreground">{fmtValue(row.estimate)}</td>
                        <td className="px-3 py-1.5 text-right text-primary">{fmtValue(t?.estimate)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {(treatment?.finalists?.length ?? 0) > 1 && (
            <p className="text-xs text-muted-foreground">
              Re-tested the top {treatment!.finalists!.length} on fresh seeds:{" "}
              {treatment!.finalists!
                .map((f) => `${f.label} ${f.validation_estimate != null ? fmtValue(f.validation_estimate) : "n/a"}`)
                .join(" · ")}
            </p>
          )}

          {caveatCount > 0 && (
            <div className="space-y-1.5 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-100">
              <div className="flex items-center gap-1.5 font-medium">
                <AlertTriangle className="size-3.5" aria-hidden /> Caveats ({caveatCount})
              </div>
              <ul className="list-disc space-y-0.5 pl-5">
                {issues.map((iss, i) => (
                  <li key={`i${i}`}>{iss}</li>
                ))}
                {limitations.map((lim, i) => (
                  <li key={`l${i}`} className="opacity-85">
                    {lim}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Disclosure>

        {winner && (
          <Disclosure title="The winning reward" hint={`${winner.label} · ${winner.terms?.length ?? 0} terms`}>
            {winner.strategy && <p className="text-xs leading-relaxed text-muted-foreground">{winner.strategy}</p>}
            <div className="overflow-x-auto rounded-lg border border-border">
              <table className="w-full text-left font-mono text-xs">
                <thead className="border-b border-border bg-muted/60 text-[0.6875rem] text-muted-foreground">
                  <tr>
                    <th className="p-2.5">Term</th>
                    <th className="p-2.5">Expression</th>
                    <th className="p-2.5 text-right">Weight</th>
                    <th className="p-2.5">Intent</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {winner.terms?.map((term, i) => (
                    <tr key={i}>
                      <td className="p-2.5 font-semibold text-foreground">{term.name}</td>
                      <td className="p-2.5 text-primary">{term.expression}</td>
                      <td className="p-2.5 text-right font-bold">{term.weight}</td>
                      <td className="p-2.5 font-sans text-muted-foreground">{term.intent || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Button variant="outline" size="sm" onClick={handleCopyJson} className="gap-1.5 font-mono text-xs">
              {copiedJson ? (
                <>
                  <Check className="size-3.5 text-emerald-500" /> Copied!
                </>
              ) : (
                <>
                  <Copy className="size-3.5" /> Copy JSON
                </>
              )}
            </Button>
          </Disclosure>
        )}

        {generations.length > 0 && (
          <Disclosure
            title="How Forge got here"
            hint={`${generations.length} generation${generations.length === 1 ? "" : "s"} · ${forge.candidates.length} rewards tried`}
          >
            <ol className="space-y-3">
              {generations.map((g) => {
                const cands = forge.candidates.filter((c) => c.generation === g);
                const flagged = cands.filter((c) => (c.flags || []).length > 0).length;
                const r = reflections.find((x) => x.generation === g);
                return (
                  <li key={g} className="space-y-1 border-l-2 border-primary/30 pl-3">
                    <div className="text-xs font-semibold text-foreground">
                      Generation {g + 1}
                      <span className="font-normal text-muted-foreground">
                        {" "}· {cands.length} reward{cands.length === 1 ? "" : "s"}
                        {flagged > 0 && ` · ${flagged} flagged`}
                        {winner && winner.generation === g && " · produced the winner"}
                      </span>
                    </div>
                    {r?.analysis ? (
                      <>
                        <p className="text-xs leading-relaxed text-muted-foreground">{summarize(r.analysis)}</p>
                        <details className="text-xs">
                          <summary className="cursor-pointer text-primary hover:underline">Full reasoning</summary>
                          <div className="pt-1">{renderSafeMarkdown(r.analysis)}</div>
                        </details>
                      </>
                    ) : (
                      <p className="text-xs text-muted-foreground">
                        {cands.map((c) => c.label).join(" · ")}
                      </p>
                    )}
                  </li>
                );
              })}
            </ol>
          </Disclosure>
        )}

        <Disclosure title="Methodology">
          <dl className="grid gap-x-6 gap-y-3 text-xs sm:grid-cols-2">
            <div>
              <dt className="text-muted-foreground">Rewards designed by</dt>
              <dd className="font-mono">
                {IS_PUBLIC_MODE ? (
                  <strong className="text-foreground">An AI agent</strong>
                ) : isFixture ? (
                  <><strong className="text-foreground">Offline fixture</strong> (no LLM)</>
                ) : isAgent ? (
                  <><strong className="text-foreground">MCP agent</strong> ({forge.llm_model || "unknown client"})</>
                ) : (
                  <><strong className="text-foreground">{forge.llm_provider || "Direct API"}</strong> ({forge.llm_model || "default"})</>
                )}
              </dd>
            </div>
            {!IS_PUBLIC_MODE && (
            <div>
              <dt className="text-muted-foreground">LLM cost</dt>
              <dd className="font-mono">
                {isFixture
                  ? "$0 (offline)"
                  : isAgent || forge.usage?.cost_usd == null
                  ? "— (your own plan)"
                  : `$${Number(forge.usage.cost_usd).toFixed(3)}`}
              </dd>
            </div>
            )}
            <div>
              <dt className="text-muted-foreground">Training</dt>
              <dd className="font-mono">
                {forge.algorithm_id} · {forge.environment_id} · {forge.preset} preset
              </dd>
            </div>
            {forge.contract?.fitness && (
              <div>
                <dt className="text-muted-foreground">Goal metric</dt>
                <dd>
                  <code className="font-mono text-primary">{forge.contract.fitness.per_step_expression}</code>
                  <span className="text-muted-foreground"> · {forge.contract.fitness.aggregate}, {betterWord} is better</span>
                </dd>
              </div>
            )}
            {comparison?.confidence_interval?.method && (
              <div>
                <dt className="text-muted-foreground">Statistics</dt>
                <dd className="font-mono">{comparison.confidence_interval.method}</dd>
              </div>
            )}
            {comparison?.reason && (
              <div>
                <dt className="text-muted-foreground">Comparison</dt>
                <dd>{comparison.reason}</dd>
              </div>
            )}
          </dl>
        </Disclosure>
      </section>
    </div>
  );
}

export default ForgeReport;
