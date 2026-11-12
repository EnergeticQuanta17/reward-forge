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

  // Determine winner candidate
  const winner = useMemo<RewardCandidate | null>(() => {
    if (!forge.candidates || forge.candidates.length === 0) return null;
    const evaluated = forge.candidates.filter(
      (c) => c.status === "evaluated" && c.score !== null
    );
    if (evaluated.length === 0) return null;
    const clean = evaluated.filter((c) => !c.flags || c.flags.length === 0);
    const pool = clean.length > 0 ? clean : evaluated;
    const direction = forge.contract?.fitness?.direction ?? "maximize";
    const sorted = [...pool].sort((a, b) => {
      const sa = a.score ?? -Infinity;
      const sb = b.score ?? -Infinity;
      return direction === "maximize" ? sb - sa : sa - sb;
    });
    return sorted[0] || null;
  }, [forge.candidates, forge.contract?.fitness?.direction]);

  const promoteMutation = usePromoteCandidate(forge.id);

  const handlePromote = async () => {
    if (!winner) return;
    try {
      const res = await promoteMutation.mutateAsync(winner.id);
      setPromotedSuccess(res.policy_id || "promoted");
    } catch (err) {
      console.error("Failed to promote policy", err);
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
    if (forge.report?.headline) return forge.report.headline;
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
  }, [forge.report?.headline, comparison, baseline, treatment, forge.contract?.fitness?.description]);

  const claimReady = comparison?.claim_ready && baseline?.claim_ready && treatment?.claim_ready;
  const issues = [
    ...(baseline?.issues || []),
    ...(treatment?.issues || []),
  ];
  const limitations = [
    ...(baseline?.limitations || []),
    ...(treatment?.limitations || []),
  ];

  // Helper values for CI bar chart
  const baseEst = baseline?.estimate ?? 0;
  const treatEst = treatment?.estimate ?? 0;
  const baseCi = baseline?.confidence_interval;
  const treatCi = treatment?.confidence_interval;

  const minVal = Math.min(
    baseCi?.lower ?? baseEst,
    treatCi?.lower ?? treatEst,
    baseEst,
    treatEst
  );
  const maxVal = Math.max(
    baseCi?.upper ?? baseEst,
    treatCi?.upper ?? treatEst,
    baseEst,
    treatEst
  );
  const rangeSpan = Math.max(0.001, maxVal - minVal);
  const getPct = (val: number) => {
    return Math.max(0, Math.min(100, ((val - minVal) / rangeSpan) * 100));
  };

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
              <Badge className="bg-emerald-500/10 text-emerald-400 border-emerald-500/30 gap-1.5 font-mono text-xs">
                <ShieldCheck className="size-3.5" /> Claim Verified (5+ Seeds)
              </Badge>
            ) : (
              <Badge variant="outline" className="text-amber-400 border-amber-500/30 gap-1.5 font-mono text-xs">
                <ShieldAlert className="size-3.5" /> Exploratory Claim
              </Badge>
            )}
          </div>
        </div>

        {/* Provenance Strip (5.4) */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/60 pb-3 text-xs text-muted-foreground font-mono">
          <div>
            {forge.engine === "agent" || forge.llm_provider === "mcp-agent" ? (
              <span>
                Reward design: <strong className="text-foreground">MCP agent</strong> ({forge.llm_model || "claude-code"})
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
              {forge.engine === "agent" || forge.llm_provider === "mcp-agent" || forge.usage?.cost_usd == null
                ? "— (your own plan)"
                : `$${Number(forge.usage.cost_usd).toFixed(3)}`}
            </strong>
          </div>
        </div>

        {/* Data-Derived Headline */}
        <div className="rounded-lg bg-muted/60 p-4 border border-border/80">
          <p className="text-sm font-semibold text-foreground leading-relaxed">
            {headline}
          </p>
        </div>

        {/* Claim Issues & Limitations warning if not claim_ready */}
        {!claimReady && (issues.length > 0 || limitations.length > 0) && (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-4 text-xs space-y-2 text-muted-foreground">
            <div className="flex items-center gap-1.5 text-amber-400 font-medium">
              <AlertTriangle className="size-4" />
              <span>Study Limitations & Statistical Diagnostics</span>
            </div>
            {issues.length > 0 && (
              <ul className="list-disc list-inside space-y-0.5 text-amber-300/90 pl-1">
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
              disabled={promoteMutation.isPending || Boolean(promotedSuccess)}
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
              <Link to="/policies" className="gap-1.5 text-emerald-400">
                <Check className="size-3.5" /> View in Policy Library
                <ExternalLink className="size-3" />
              </Link>
            </Button>
          )}

          <Button asChild variant="outline" size="sm">
            <a
              href={`/backend/api/forge/${forge.id}/report.md`}
              download={`forge-${forge.id}-report.md`}
              className="gap-1.5"
            >
              <FileText className="size-3.5" /> Download Report (.md)
            </a>
          </Button>

          <Button asChild variant="ghost" size="sm">
            <a
              href={`/backend/api/forge/${forge.id}/showcase`}
              download={`showcase-${forge.id}.zip`}
              className="gap-1.5 text-muted-foreground"
            >
              <Download className="size-3.5" /> Export Showcase Bundle
            </a>
          </Button>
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
        </div>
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
            <div className="aspect-video w-full rounded-md bg-black/60 flex items-center justify-center border border-border/80 overflow-hidden">
              <video
                controls
                className="h-full w-full object-contain"
                poster="/backend/assets/forge-baseline-preview.jpg"
              >
                <source src={`/backend/api/forge/${forge.id}/videos/baseline.mp4`} type="video/mp4" />
                Baseline video evaluation playback unavailable.
              </video>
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
            <div className="aspect-video w-full rounded-md bg-black/60 flex items-center justify-center border border-primary/40 overflow-hidden">
              <video
                controls
                autoPlay
                loop
                muted
                className="h-full w-full object-contain"
                poster={winner?.evaluation?.video_url ? undefined : "/backend/assets/forge-winner-preview.jpg"}
              >
                <source
                  src={
                    winner?.evaluation?.video_url
                      ? winner.evaluation.video_url
                      : `/backend/api/forge/${forge.id}/videos/winner.mp4`
                  }
                  type="video/mp4"
                />
                Forge winner video evaluation playback unavailable.
              </video>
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
