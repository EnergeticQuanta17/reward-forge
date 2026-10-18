import { useState } from "react";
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
  RewardCandidate,
  usePromoteCandidate,
} from "./forge-data";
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

export function CandidateDrawer({
  candidate,
  forgeId,
  open,
  onClose,
}: {
  candidate: RewardCandidate | null;
  forgeId: string;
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
      console.error("Promotion failed:", err);
    }
  };

  const diagnostics = candidate.diagnostics;
  const judge = candidate.judge_verdict;
  const contributions = diagnostics?.per_term_contributions || {};

  return (
    <Sheet open={open} onOpenChange={(isOpen) => !isOpen && onClose()}>
      <SheetContent
        side="right"
        className="w-full sm:max-w-2xl overflow-y-auto space-y-6 p-6"
      >
        <SheetHeader className="space-y-2 border-b border-border/60 pb-4 text-left">
          <div className="flex items-start justify-between gap-3">
            <div>
              <SheetTitle className="font-heading text-lg font-bold">
                {candidate.label}
              </SheetTitle>
              <SheetDescription className="text-xs text-muted-foreground mt-0.5">
                Generation {candidate.generation} · ID: {candidate.id}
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
          <div>
            <span className="block font-mono text-xl font-bold">
              {candidate.score != null ? candidate.score.toFixed(2) : "—"}
            </span>
            <span className="block text-[0.65rem] text-muted-foreground uppercase font-mono">
              Fitness Score
            </span>
          </div>
          <div>
            <span className="block font-mono text-xl font-bold">
              {candidate.env_return != null ? candidate.env_return.toFixed(2) : "—"}
            </span>
            <span className="block text-[0.65rem] text-muted-foreground uppercase font-mono">
              Environment Return
            </span>
          </div>
          <div>
            <span className="block font-mono text-xl font-bold">
              {diagnostics?.mean_abs_action != null ? diagnostics.mean_abs_action.toFixed(2) : "—"}
            </span>
            <span className="block text-[0.65rem] text-muted-foreground uppercase font-mono">
              Action Magnitude
            </span>
          </div>
          <div>
            <span className="block font-mono text-xl font-bold">
              {diagnostics?.sign_flip_rate != null ? `${(diagnostics.sign_flip_rate * 100).toFixed(0)}%` : "—"}
            </span>
            <span className="block text-[0.65rem] text-muted-foreground uppercase font-mono">
              Sign Flip Rate
            </span>
          </div>
        </div>

        {/* Evaluation Video */}
        {candidate.video_url && (
          <section className="space-y-2">
            <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              <Film className="size-3.5" /> Rollout Video
            </h4>
            <div className="relative overflow-hidden rounded-xl border border-border bg-black aspect-video">
              <video
                src={backendAsset(candidate.video_url)}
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
            <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              <Layers className="size-3.5" /> Reward Formula Terms
            </h4>
            <Badge variant="outline" className="text-[0.65rem] font-mono">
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
                  <code className="block rounded bg-muted/60 px-2 py-1 font-mono text-[0.72rem] text-primary">
                    {term.expression}
                  </code>
                  {term.intent && (
                    <p className="text-[0.7rem] text-muted-foreground">{term.intent}</p>
                  )}
                  {contributions[term.name] != null && (
                    <div className="pt-1">
                      <div className="flex justify-between text-[0.65rem] text-muted-foreground font-mono">
                        <span>Contribution</span>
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
            <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-destructive">
              <AlertTriangle className="size-3.5" /> Detected Hacking Flags ({candidate.flags.length})
            </h4>
            <div className="space-y-2">
              {candidate.flags.map((flag, i) => (
                <div
                  key={i}
                  className="rounded-xl border border-destructive/30 bg-destructive/5 p-3.5 space-y-1.5 text-xs"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-destructive uppercase text-[0.7rem] font-mono">
                      {(flag.type || flag.code || "flag").replaceAll("_", " ")}
                    </span>
                    <Badge variant="destructive" className="text-[0.6rem] font-mono">
                      {flag.severity}
                    </Badge>
                  </div>
                  <p className="text-muted-foreground leading-relaxed">
                    {flag.description || (typeof flag.evidence === "string" ? flag.evidence : "")}
                  </p>
                  {flag.evidence && typeof flag.evidence === "object" && Object.keys(flag.evidence).length > 0 && (
                    <div className="rounded bg-black/40 p-2 font-mono text-[0.65rem] text-muted-foreground space-y-0.5">
                      {Object.entries(flag.evidence).map(([k, v]) => (
                        <div key={k} className="flex justify-between">
                          <span>{k}:</span>
                          <span className="text-foreground">{String(v)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Multimodal VLM Judge Verdict */}
        {judge && (
          <section className="space-y-2">
            <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              <Eye className="size-3.5" /> Visual Judge Evaluation
            </h4>
            <div className="rounded-xl border border-border bg-card p-4 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-foreground">Verdict: {judge.verdict}</span>
                <Badge
                  variant={judge.verdict === "aligned" ? "default" : "secondary"}
                  className="capitalize font-mono text-[0.65rem]"
                >
                  {judge.verdict}
                </Badge>
              </div>
              <p className="text-muted-foreground leading-relaxed">{judge.reasoning}</p>
              {judge.behavior_summary && (
                <p className="rounded bg-muted/40 p-2 italic text-muted-foreground">
                  "{judge.behavior_summary}"
                </p>
              )}
            </div>
          </section>
        )}

        {/* Actions & Deep Links */}
        <div className="space-y-3 pt-4 border-t border-border/60">
          <div className="flex flex-col sm:flex-row gap-2">
            <Button
              onClick={handlePromote}
              disabled={promoteMutation.isPending || Boolean(promotedPolicyId)}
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
            <Button asChild variant="outline" size="sm" className="flex-1">
              <Link to="/explainable-rl">
                <SearchCode className="size-3.5" /> Open Explainability
              </Link>
            </Button>
            {candidate.lineage_node_id && (
              <Button asChild variant="outline" size="sm" className="flex-1">
                <Link to={`/experiments/${candidate.lineage_node_id}`}>
                  <Network className="size-3.5" /> View Lineage Node
                </Link>
              </Button>
            )}
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
}
