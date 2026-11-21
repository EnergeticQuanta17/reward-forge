import { useState } from "react";
import { formatFitness } from "./format";
import { Link } from "react-router-dom";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetDescription,
} from "@/components/ui/sheet";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { StatusBadge, type StudioStatus } from "@/components/studio";
import {
  type ForgeRecord,
  RewardCandidate,
  usePromoteCandidate,
} from "./forge-data";
import { toast } from "@/hooks/use-toast";
import { backendAsset } from "@/lib/backend";
import {
  Crown,
  AlertTriangle,
  AlertOctagon,
  Eye,
  SearchCode,
  Network,
  PackageCheck,
  CheckCircle2,
  Film,
  Activity,
  Layers,
  Sparkles,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { SCORE_ROLE_COPY } from "@/lib/evidence";

function toStudioStatus(status: string): StudioStatus {
  switch (status) {
    case "evaluated":
      return "completed";
    case "training":
    case "validating":
      return "running";
    case "queued":
      return "queued";
    case "failed":
    case "invalid":
      return "failed";
    default:
      return "draft";
  }
}

function meanOf(values: number[]): number | null {
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
}

export function CandidateDrawer({
  candidate,
  forgeId,
  forgeStatus,
  isFixture = false,
  open,
  onClose,
}: {
  candidate: RewardCandidate | null;
  forgeId: string;
  forgeStatus?: ForgeRecord["status"];
  isFixture?: boolean;
  open: boolean;
  onClose: () => void;
}) {
  const promoteMutation = usePromoteCandidate(forgeId);
  const [promotedPolicyId, setPromotedPolicyId] = useState<string | null>(null);

  if (!candidate) return null;

  const handlePromote = async () => {
    try {
      const res = await promoteMutation.mutateAsync(candidate.id);
      setPromotedPolicyId(res.policy_id);
    } catch (err) {
      toast({ title: "Promotion failed", description: (err as Error).message, variant: "destructive" });
    }
  };

  const diagnostics = candidate.diagnostics;
  const evaluation = candidate.evaluation;
  const judge = candidate.judge;
  const contributions = diagnostics?.term_share || {};
  const envReturn = evaluation?.env_return_mean ?? diagnostics?.env_return_mean;
  const videoUrl = evaluation?.video_url;
  const episodes = evaluation?.episodes ?? [];
  const meanAbsAction = meanOf(episodes.map((e) => e.action_stats?.mean_abs_action).filter((v): v is number => typeof v === "number"));
  const signFlipRate = meanOf(episodes.map((e) => e.action_stats?.sign_flip_rate).filter((v): v is number => typeof v === "number"));
  const promoteBlocked = forgeStatus === "validating" || candidate.status !== "evaluated";

  return (
    <Sheet open={open} onOpenChange={(isOpen) => !isOpen && onClose()}>
      <SheetContent
        side="right"
        className="w-full sm:max-w-2xl overflow-y-auto space-y-6 p-6"
      >
        <SheetHeader className="space-y-2 border-b border-border/60 pb-4 text-left">
          {/* pr-10 keeps the badge clear of the sheet's close button */}
          <div className="flex items-start justify-between gap-3 pr-10">
            <div>
              <SheetTitle className="font-heading text-lg font-bold">
                {candidate.label}
              </SheetTitle>
              <SheetDescription className="text-xs text-muted-foreground mt-0.5">
                Generation {candidate.generation + 1}
              </SheetDescription>
            </div>
            <StatusBadge status={toStudioStatus(candidate.status)} label={candidate.status} />
          </div>
          <p className="text-xs leading-relaxed text-muted-foreground">
            {candidate.strategy}
          </p>
        </SheetHeader>

        {/* Primary Metrics */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 rounded-xl border border-border bg-card p-4 text-center">
          <div title={SCORE_ROLE_COPY.search.tooltip}>
            <span className="block font-mono text-xl font-bold">
              {formatFitness(candidate.score)}
            </span>
            <span className="block text-[0.6875rem] text-muted-foreground font-mono">
              {SCORE_ROLE_COPY.search.label}
            </span>
            {episodes.length > 1 && diagnostics && (
              <span className="block text-[0.6875rem] text-muted-foreground font-mono">
                ±{formatFitness(diagnostics.fitness_std)} · {episodes.length} eps
              </span>
            )}
          </div>
          <div>
            <span className="block font-mono text-xl font-bold">
              {envReturn != null ? envReturn.toFixed(2) : "—"}
            </span>
            <span className="block text-[0.6875rem] text-muted-foreground font-mono">
              Environment return
            </span>
          </div>
          <div>
            <span className="block font-mono text-xl font-bold">
              {meanAbsAction != null ? meanAbsAction.toFixed(2) : "—"}
            </span>
            <span className="block text-[0.6875rem] text-muted-foreground font-mono">
              Action magnitude
            </span>
          </div>
          <div>
            <span className="block font-mono text-xl font-bold">
              {signFlipRate != null ? `${(signFlipRate * 100).toFixed(0)}%` : "—"}
            </span>
            <span className="block text-[0.6875rem] text-muted-foreground font-mono">
              Sign flip rate
            </span>
          </div>
        </div>

        {/* Evaluation Video */}
        {(candidate.status === "invalid" || candidate.status === "failed") && (
          <section role="alert" className="rounded-xl border border-destructive/40 bg-destructive/5 p-3.5 text-xs space-y-1">
            <p className="font-semibold text-destructive">
              {candidate.status === "invalid" ? "Rejected by the reward validator" : "Training did not complete"}
            </p>
            {candidate.failure_reason && <p className="text-muted-foreground">{candidate.failure_reason}</p>}
            {(candidate.validation_errors ?? []).map((e, i) => (
              <p key={i} className="font-mono text-[0.6875rem] text-muted-foreground">• {e}</p>
            ))}
          </section>
        )}
        {candidate.status !== "invalid" && (candidate.validation_errors ?? []).length > 0 && (
          <section className="rounded-xl border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-100 space-y-1">
            <p className="font-semibold">Validator warnings</p>
            {candidate.validation_errors.map((e, i) => (
              <p key={i} className="font-mono text-[0.6875rem]">• {e}</p>
            ))}
          </section>
        )}

        {videoUrl && (
          <section className="space-y-2">
            <h4 className="flex items-center gap-2 text-xs font-semibold text-muted-foreground">
              <Film className="size-3.5" /> Rollout Video
            </h4>
            <div className="relative overflow-hidden rounded-xl border border-border bg-black aspect-video">
              <video
                src={backendAsset(videoUrl)}
                controls
                playsInline
                className="h-full w-full object-contain"
              />
            </div>
          </section>
        )}

        {/* Reward Terms & Relative Contributions */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h4 className="flex items-center gap-2 text-xs font-semibold text-muted-foreground">
              <Layers className="size-3.5" /> Reward Formula Terms
            </h4>
            <Badge variant="outline" className="text-[0.6875rem] font-mono">
              {candidate.base_reward_mode}
            </Badge>
          </div>

          <div className="space-y-2 rounded-xl border border-border bg-card p-4">
            {candidate.terms.map((term, i) => {
              const contribution = contributions[term.name] ?? 0;
              return (
                <div key={i} className="space-y-1.5 border-b border-border/40 pb-2.5 last:border-0 last:pb-0">
                  <div className="flex items-center justify-between text-xs font-mono">
                    <span className="font-semibold text-foreground">{term.name}</span>
                    <span className="text-muted-foreground">Weight: {term.weight}</span>
                  </div>
                  <code className="block rounded bg-muted/60 px-2 py-1 font-mono text-[0.6875rem] text-primary">
                    {term.expression}
                  </code>
                  {term.intent && (
                    <p className="text-[0.6875rem] text-muted-foreground">{term.intent}</p>
                  )}
                  {contributions[term.name] != null && (
                    <div className="pt-1">
                      <div className="flex justify-between text-[0.6875rem] text-muted-foreground font-mono">
                        <span>Share of |shaped reward|</span>
                        <span>{(contribution * 100).toFixed(1)}%</span>
                      </div>
                      <div className="mt-1 h-1.5 w-full rounded-full bg-muted/50 overflow-hidden">
                        <div
                          className="h-full bg-primary rounded-full transition-all"
                          style={{ width: `${Math.min(100, Math.max(0, contribution * 100))}%` }}
                        />
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Reward-Hacking Diagnostics */}
        {candidate.flags && candidate.flags.length > 0 && (
          <section className="space-y-2">
            <h4 className="flex items-center gap-2 text-xs font-semibold text-muted-foreground">
              <AlertTriangle className="size-3.5" /> Reward-hacking flags ({candidate.flags.length})
            </h4>
            <div className="space-y-2">
              {candidate.flags.map((flag, i) => (
                <div
                  key={i}
                  className={cn(
                    "rounded-xl border p-3.5 space-y-1.5 text-xs",
                    flag.severity === "high" ? "border-destructive/30 bg-destructive/5" : "border-amber-300 bg-amber-50 dark:border-amber-700 dark:bg-amber-950"
                  )}
                >
                  <div className="flex items-center justify-between">
                    <span className={cn("font-semibold uppercase text-[0.6875rem] font-mono flex items-center gap-1", flag.severity === "high" ? "text-destructive" : "text-amber-900 dark:text-amber-100")}>
                      {flag.severity === "high" ? <AlertOctagon className="size-3" /> : <AlertTriangle className="size-3" />}
                      {flag.code.replace(/_/g, " ")}
                    </span>
                    <Badge variant={flag.severity === "high" ? "destructive" : "outline"} className="text-[0.6875rem] font-mono">
                      {flag.severity === "high" ? "high" : "info"}
                    </Badge>
                  </div>
                  <p className="text-muted-foreground leading-relaxed">{flag.evidence}</p>
                  {flag.values && Object.keys(flag.values).length > 0 && (
                    <div className="rounded bg-muted/50 p-2 font-mono text-[0.6875rem] text-muted-foreground space-y-0.5">
                      {Object.entries(flag.values).map(([k, v]) => (
                        <div key={k} className="flex justify-between gap-3">
                          <span>{k}:</span>
                          <span className="text-foreground truncate">{typeof v === "number" ? Number(v.toFixed(3)) : String(v)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Visual judge verdict */}
        {judge && (
          <section className="space-y-2">
            <h4 className="flex items-center gap-2 text-xs font-semibold text-muted-foreground">
              <Eye className="size-3.5" /> Visual judge
              {isFixture && (
                <Badge variant="outline" className="text-[0.6875rem] font-mono normal-case">fixture output</Badge>
              )}
            </h4>
            <div className="rounded-xl border border-border bg-card p-4 space-y-2 text-xs">
              {judge.skipped ? (
                <p className="text-muted-foreground">Judge skipped: {judge.skipped}</p>
              ) : (
                <>
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-foreground">Alignment {judge.alignment}/10</span>
                    <Badge variant={judge.matches_goal ? "default" : "secondary"} className="font-mono text-[0.6875rem]">
                      {judge.matches_goal ? "matches goal" : "does not match goal"}
                    </Badge>
                  </div>
                  <p className="rounded bg-muted/40 p-2 italic text-muted-foreground">"{judge.behavior_summary}"</p>
                  {judge.concerns?.length > 0 && (
                    <ul className="space-y-0.5 text-muted-foreground">
                      {judge.concerns.map((c, i) => (
                        <li key={i}>• {c}</li>
                      ))}
                    </ul>
                  )}
                </>
              )}
            </div>
          </section>
        )}

        {/* Actions & Deep Links */}
        {!IS_PUBLIC_MODE && (
        <div className="space-y-3 pt-4 border-t border-border/60">
          <div className="flex flex-col sm:flex-row gap-2">
            <Button
              onClick={handlePromote}
              disabled={promoteMutation.isPending || Boolean(promotedPolicyId) || promoteBlocked}
              title={forgeStatus === "validating" ? "Wait for multi-seed validation to finish" : undefined}
              className="flex-1"
            >
              {promoteMutation.isPending ? (
                <>
                  <Sparkles className="size-4 animate-spin" /> Promoting…
                </>
              ) : promotedPolicyId ? (
                <>
                  <CheckCircle2 className="size-4" /> Promoted!
                </>
              ) : (
                <>
                  <PackageCheck className="size-4" /> Promote to Policy Library
                </>
              )}
            </Button>

            {promotedPolicyId && (
              <Button asChild variant="outline">
                <Link to={`/policies/${promotedPolicyId}`}>View Policy</Link>
              </Button>
            )}
          </div>

          <div className="flex flex-wrap gap-2 text-xs">
            {/* Explainability for forge candidates is not wired up yet: keep the button visible but inert. */}
            <span className="flex-1" title="Coming soon" tabIndex={0} aria-label="Open Explainability: coming soon">
              <Button variant="outline" size="sm" className="pointer-events-none w-full" disabled aria-disabled="true">
                <SearchCode className="size-3.5" /> Open Explainability
                <span className="ml-1 rounded bg-muted px-1 font-mono text-[0.6875rem] text-muted-foreground">soon</span>
              </Button>
            </span>
            {candidate.lineage_node_id && (
              <Button asChild variant="outline" size="sm" className="flex-1">
                <Link to={`/experiments/${candidate.lineage_node_id}`}>
                  <Network className="size-3.5" /> View Lineage Node
                </Link>
              </Button>
            )}
          </div>
        </div>
        )}

        {!IS_PUBLIC_MODE && (
          <details className="rounded-xl border border-border/70 px-3 py-2 text-xs">
            <summary className="cursor-pointer font-medium text-muted-foreground">Technical details</summary>
            <dl className="mt-2 space-y-1 font-mono text-[0.6875rem] text-muted-foreground">
              <div className="flex gap-2"><dt>Candidate</dt><dd className="break-all text-foreground">{candidate.id}</dd></div>
              {candidate.parent_id && <div className="flex gap-2"><dt>Parent</dt><dd className="break-all text-foreground">{candidate.parent_id}</dd></div>}
              {(candidate.job_ids ?? []).map((j) => <div key={j} className="flex gap-2"><dt>Job</dt><dd className="break-all text-foreground">{j}</dd></div>)}
              {(candidate.session_ids ?? []).map((j) => <div key={j} className="flex gap-2"><dt>Session</dt><dd className="break-all text-foreground">{j}</dd></div>)}
            </dl>
          </details>
        )}
      </SheetContent>
    </Sheet>
  );
}
