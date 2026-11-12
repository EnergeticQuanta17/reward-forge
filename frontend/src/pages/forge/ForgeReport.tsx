import { useState, useMemo } from "react";
import { Link } from "react-router-dom";
import {
  Award,
  Crown,
  Download,
  Copy,
  Check,
  CheckCircle2,
  AlertTriangle,
  Film,
  ExternalLink,
  Sparkles,
  BarChart3,
  Layers,
  FileText,
  ShieldCheck,
  ShieldAlert,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { API_BASE, backendAsset } from "@/lib/backend";
import { toast } from "@/hooks/use-toast";
import {
  ForgeRecord,
  RewardCandidate,
  usePromoteCandidate,
} from "./forge-data";

interface ForgeReportProps {
  forge: ForgeRecord;
}

export function ForgeReport({ forge }: ForgeReportProps) {
  const [copiedJson, setCopiedJson] = useState(false);
  const [promotedSuccess, setPromotedSuccess] = useState<string | null>(null);

  const validation = forge.validation;
  const comparison = validation?.comparison;
  const baseline = validation?.baseline;
  const treatment = validation?.treatment;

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
    const evaluated = forge.candidates.filter(
      (c) => c.status === "evaluated" && c.score !== null
    );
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

  // Headline generation from data if not present
  const headline = useMemo(() => {
    if (report.headline) return report.headline;
    if (isValidating) return "Multi-seed validation is running: training the winner and the default-reward baseline on independent seeds…";
    if (comparison && baseline && treatment) {
      const bEst = baseline.estimate;
      const tEst = treatment.estimate;
      const ci = comparison.confidence_interval;
      const seeds = comparison.paired_training_seeds || 5;
      const fitnessName = forge.contract?.fitness?.description || "fitness";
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
    return "Multi-seed validation report pending completion.";
  }, [report.headline, isValidating, comparison, baseline, treatment, forge.contract?.fitness?.description]);

  const claimReady = Boolean(comparison?.claim_ready && baseline?.claim_ready && treatment?.claim_ready);
  const issues = Array.from(new Set([...(baseline?.issues || []), ...(treatment?.issues || [])]));
  const anyFailedSeeds =
    (baseline?.failed_training_seeds?.length ?? 0) + (treatment?.failed_training_seeds?.length ?? 0) > 0;
  // Dedupe and drop caveats that don't apply to this run.
  const limitations = Array.from(
    new Set([...(baseline?.limitations || []), ...(treatment?.limitations || [])])
  ).filter((lim) => anyFailedSeeds || !lim.startsWith("Failed training runs"));
  if (report.ceiling_caveat) limitations.unshift(report.ceiling_caveat);

  // CI chart on an absolute axis starting at 0 (or the lowest value if negative) so bars are proportional.
  const hasValidation = baseline?.estimate != null && treatment?.estimate != null;
  const baseEst = baseline?.estimate ?? 0;
  const treatEst = treatment?.estimate ?? 0;
  const baseCi = baseline?.confidence_interval;
  const treatCi = treatment?.confidence_interval;
  const threshold = forge.contract?.fitness?.success_threshold ?? null;
  const axisMin = Math.min(0, baseCi?.lower ?? baseEst, treatCi?.lower ?? treatEst, baseEst, treatEst);
  const rawMax = Math.max(baseCi?.upper ?? baseEst, treatCi?.upper ?? treatEst, baseEst, treatEst, threshold ?? 0);
  const axisMax = rawMax > axisMin ? rawMax * 1.05 : axisMin + 1;
  const rangeSpan = axisMax - axisMin;
  const getPct = (val: number) => Math.max(0, Math.min(100, ((val - axisMin) / rangeSpan) * 100));
  const baselineVideo = baseline?.video_url ?? null;
  const winnerVideo = treatment?.video_url ?? winner?.evaluation?.video_url ?? null;

  return (
    <div className="space-y-6">
      {/* 1. Statistically Rigorous Headline Banner */}
      <section className="rounded-xl border border-primary/30 bg-card p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <span className="flex size-7 items-center justify-center rounded-lg bg-primary/10 text-primary">
              <Award className="size-4" />
            </span>
            <h2 className="font-heading text-lg font-bold text-foreground">
              Statistical Evaluation & Validation Report
            </h2>
          </div>
          <div className="flex items-center gap-2">
            {claimReady ? (
              <Badge className="bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/30 gap-1.5 font-mono text-xs">
                <ShieldCheck className="size-3.5" /> Claim Verified (5+ Seeds)
              </Badge>
            ) : (
              <Badge variant="outline" className="text-amber-700 dark:text-amber-300 border-amber-500/40 gap-1.5 font-mono text-xs">
                <ShieldAlert className="size-3.5" /> Exploratory Claim
              </Badge>
            )}
          </div>
        </div>

        {/* Provenance Strip (5.4) */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/60 pb-3 text-xs text-muted-foreground font-mono">
          <div>
            {forge.engine === "fake" || forge.llm_model === "fake-fixture" ? (
              <span>
                Reward design: <strong className="text-foreground">offline fixture</strong> (no LLM)
              </span>
            ) : forge.engine === "agent" || forge.llm_provider === "mcp-agent" ? (
              <span>
                Reward design: <strong className="text-foreground">MCP agent</strong> ({forge.llm_model || "unknown client"})
              </span>
            ) : (
              <span>
                Reward design: <strong className="text-foreground">{forge.llm_provider || "Direct API"}</strong> ({forge.llm_model || "default"})
              </span>
            )}
          </div>
          <div>
            <span>LLM Cost: </span>
            <strong className="text-foreground">
              {forge.engine === "fake" || forge.llm_model === "fake-fixture"
                ? "$0 (offline)"
                : forge.engine === "agent" || forge.llm_provider === "mcp-agent" || forge.usage?.cost_usd == null
                ? "— (your own plan)"
                : `$${Number(forge.usage.cost_usd).toFixed(3)}`}
            </strong>
          </div>
        </div>

        {/* Data-Derived Headline */}
        <div className="rounded-lg bg-muted/60 p-4 border border-border/80">
          <p className="text-sm font-semibold text-foreground leading-relaxed">
            {String(headline)}
          </p>
        </div>

        {/* Claim Issues & Limitations warning if not claim_ready */}
        {!claimReady && (issues.length > 0 || limitations.length > 0) && (
          <div className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-xs space-y-2 text-amber-900 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-100">
            <div className="flex items-center gap-1.5 font-medium">
              <AlertTriangle className="size-4" />
              <span>Study Limitations & Statistical Diagnostics</span>
            </div>
            {issues.length > 0 && (
              <ul className="list-disc list-inside space-y-0.5 pl-1">
                {issues.map((iss, i) => (
                  <li key={i}>{iss}</li>
                ))}
              </ul>
            )}
            {limitations.length > 0 && (
              <ul className="list-disc list-inside space-y-0.5 pl-1 opacity-80">
                {limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {/* Action Buttons Toolbar */}
        <div className="flex flex-wrap items-center gap-3 pt-2">
          {winner && (
            <Button
              onClick={handlePromote}
              disabled={promoteMutation.isPending || Boolean(promotedSuccess) || !isFinal}
              title={!isFinal ? "Available once multi-seed validation completes" : undefined}
              className="gap-2"
            >
              <Crown className="size-4 fill-current" />
              {promotedSuccess
                ? "Promoted to Policy Library"
                : promoteMutation.isPending
                ? "Promoting Policy…"
                : "Promote to Policy Library"}
            </Button>
          )}

          {promotedSuccess && (
            <Button asChild variant="outline" size="sm">
              <Link to={promotedSuccess && promotedSuccess !== "promoted" ? `/policies/${promotedSuccess}` : "/policies"} className="gap-1.5 text-emerald-700 dark:text-emerald-300">
                <Check className="size-3.5" /> View in Policy Library
                <ExternalLink className="size-3" />
              </Link>
            </Button>
          )}

          <Button asChild variant="outline" size="sm">
            <a
              href={`${API_BASE}/api/forge/${forge.id}/report.md`}
              download={`forge-${forge.id}-report.md`}
              className="gap-1.5"
            >
              <FileText className="size-3.5" /> Download Report (.md)
            </a>
          </Button>

          {isFinal && (
          <Button asChild variant="ghost" size="sm">
            <a
              href={`${API_BASE}/api/forge/${forge.id}/showcase`}
              download={`showcase-${forge.id}.zip`}
              className="gap-1.5 text-muted-foreground"
            >
              <Download className="size-3.5" /> Export Showcase Bundle
            </a>
          </Button>
          )}
        </div>
      </section>

      {/* 2. Side-by-Side Validation Comparison Bar & CI Chart */}
      <section className="rounded-xl border border-border bg-card p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <BarChart3 className="size-4 text-primary" />
            <h3 className="font-heading text-sm font-semibold text-foreground">
              95% Bootstrap Confidence Intervals vs Default Baseline
            </h3>
          </div>
          <span className="font-mono text-xs text-muted-foreground">
            Metric: {forge.contract?.fitness?.description || "Fitness Score"}
          </span>
        </div>

        {!hasValidation ? (
          <div className="rounded-lg border border-dashed border-border p-6 text-center text-xs text-muted-foreground">
            {isValidating
              ? "Validation runs are training. Confidence intervals appear here when they finish."
              : "No multi-seed validation results for this forge."}
          </div>
        ) : (
        <div className="space-y-6 pt-2">
          {/* Baseline Bar */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="font-medium text-muted-foreground">Default Environment Baseline</span>
              <span className="font-mono font-semibold">
                {baseEst.toFixed(2)}{" "}
                {baseCi ? `(95% CI [${baseCi.lower.toFixed(2)}, ${baseCi.upper.toFixed(2)}])` : ""}
              </span>
            </div>
            <div className="relative h-7 w-full rounded-md bg-muted/50 overflow-hidden border border-border/60">
              {/* Range Interval */}
              {baseCi && (
                <div
                  className="absolute top-1 bottom-1 bg-muted-foreground/20 rounded"
                  style={{
                    left: `${getPct(baseCi.lower)}%`,
                    width: `${Math.max(2, getPct(baseCi.upper) - getPct(baseCi.lower))}%`,
                  }}
                />
              )}
              {/* Point Estimate marker */}
              <div
                className="absolute top-0 bottom-0 w-1 bg-muted-foreground/80 z-10"
                style={{ left: `${getPct(baseEst)}%` }}
              />
            </div>
          </div>

          {/* Forge Winner Bar */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="font-semibold text-foreground flex items-center gap-1.5">
                <Crown className="size-3 text-amber-400" /> Discovered Forge Winner ({winner?.label || "Candidate"})
              </span>
              <span className="font-mono font-bold text-primary">
                {treatEst.toFixed(2)}{" "}
                {treatCi ? `(95% CI [${treatCi.lower.toFixed(2)}, ${treatCi.upper.toFixed(2)}])` : ""}
              </span>
            </div>
            <div className="relative h-7 w-full rounded-md bg-muted/50 overflow-hidden border border-primary/30">
              {/* Range Interval */}
              {treatCi && (
                <div
                  className="absolute top-1 bottom-1 bg-primary/20 rounded"
                  style={{
                    left: `${getPct(treatCi.lower)}%`,
                    width: `${Math.max(2, getPct(treatCi.upper) - getPct(treatCi.lower))}%`,
                  }}
                />
              )}
              {/* Point Estimate marker */}
              <div
                className="absolute top-0 bottom-0 w-1.5 bg-primary z-10"
                style={{ left: `${getPct(treatEst)}%` }}
              />
            </div>
          </div>
          <div className="flex justify-between font-mono text-[0.65rem] text-muted-foreground">
            <span>{axisMin.toFixed(0)}</span>
            {threshold != null && <span>success threshold {threshold.toFixed(0)}</span>}
            <span>{axisMax.toFixed(0)}</span>
          </div>
        </div>
        )}
      </section>

      {/* 3. Side-by-Side Videos */}
      <section className="rounded-xl border border-border bg-card p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Film className="size-4 text-primary" />
          <h3 className="font-heading text-sm font-semibold text-foreground">
            Side-by-Side Behavior Comparison
          </h3>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {/* Baseline Video Card */}
          <div className="rounded-lg border border-border bg-muted/20 p-4 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-muted-foreground">Default Baseline Agent</span>
              <Badge variant="outline" className="font-mono text-[0.65rem]">
                Raw Return
              </Badge>
            </div>
            <div className="aspect-video w-full rounded-md bg-black/40 flex items-center justify-center border border-border/80 overflow-hidden">
              {baselineVideo ? (
                <video
                  controls
                  playsInline
                  preload="metadata"
                  className="h-full w-full object-contain"
                  src={backendAsset(baselineVideo)}
                />
              ) : (
                <div className="flex flex-col items-center justify-center text-center p-4 text-xs text-muted-foreground gap-2">
                  <Film className="size-6 text-muted-foreground/40" />
                  <span>{isValidating ? "Baseline is still training…" : "No baseline rollout video was recorded for this forge."}</span>
                </div>
              )}
            </div>
          </div>

          {/* Winner Video Card */}
          <div className="rounded-lg border border-primary/30 bg-primary/5 p-4 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-foreground flex items-center gap-1.5">
                <Crown className="size-3 text-amber-400" /> Forge Winner Agent
              </span>
              <Badge variant="default" className="font-mono text-[0.65rem]">
                Reward Shaped
              </Badge>
            </div>
            <div className="aspect-video w-full rounded-md bg-black/40 flex items-center justify-center border border-primary/40 overflow-hidden">
              {winnerVideo ? (
                <video
                  controls
                  playsInline
                  preload="metadata"
                  className="h-full w-full object-contain"
                  src={backendAsset(winnerVideo)}
                />
              ) : (
                <div className="flex flex-col items-center justify-center text-center p-4 text-xs text-muted-foreground gap-2">
                  <Film className="size-6 text-muted-foreground/40" />
                  <span>No recorded evaluation rollout captured for this candidate.</span>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* 4. Discovered Reward Function Terms Table */}
      {winner && (
        <section className="rounded-xl border border-border bg-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Layers className="size-4 text-primary" />
              <h3 className="font-heading text-sm font-semibold text-foreground">
                Discovered Reward Terms ({winner.label})
              </h3>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={handleCopyJson}
              className="gap-1.5 text-xs font-mono"
            >
              {copiedJson ? (
                <>
                  <Check className="size-3.5 text-emerald-400" /> Copied!
                </>
              ) : (
                <>
                  <Copy className="size-3.5" /> Copy as JSON
                </>
              )}
            </Button>
          </div>

          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-muted/80 text-muted-foreground uppercase text-[0.68rem] tracking-wider border-b border-border">
                <tr>
                  <th className="p-3">Term Name</th>
                  <th className="p-3">Expression</th>
                  <th className="p-3 text-right">Weight</th>
                  <th className="p-3">Intent</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {winner.terms?.map((term, i) => (
                  <tr key={i} className="hover:bg-muted/30">
                    <td className="p-3 font-semibold text-foreground">{term.name}</td>
                    <td className="p-3 text-primary">{term.expression}</td>
                    <td className="p-3 text-right font-bold">{term.weight}</td>
                    <td className="p-3 text-muted-foreground font-sans text-xs">
                      {term.intent || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

export default ForgeReport;
