import { useMemo } from "react";
import { Bot, CheckCircle2, AlertOctagon, HelpCircle, ArrowRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { renderSafeMarkdown, summarize } from "./reflection-text";
import { normalizeReflections, type ReflectionDraft, type ReflectionRecord, type RewardCandidate } from "./forge-data";

interface ReflectionFeedProps {
  reflections?: ReflectionRecord[] | Record<string, ReflectionDraft> | null;
  candidates?: RewardCandidate[];
  className?: string;
}

export function ReflectionFeed({ reflections = [], candidates = [], className = "" }: ReflectionFeedProps) {
  const sortedReflections = useMemo(() => {
    return normalizeReflections(reflections)
      .map((r, idx) => ({ gen: typeof r.generation === "number" ? r.generation : idx, reflection: r }))
      .sort((a, b) => b.gen - a.gen); // Newest generation on top
  }, [reflections]);
  const labelById = useMemo(() => new Map(candidates.map((c) => [c.id, c.label])), [candidates]);

  if (sortedReflections.length === 0) {
    return (
      <div className="flex items-start gap-2 rounded-lg border border-dashed border-border/70 px-3 py-2 text-xs text-muted-foreground">
        <Bot className="mt-0.5 size-4 shrink-0 text-muted-foreground/60" />
        <p>No reflections yet. One appears after each generation.</p>
      </div>
    );
  }

  return (
    <div className={`space-y-3 ${className}`}>
      {sortedReflections.map(({ gen, reflection }) => {
        const nextCount = reflection.next_candidates?.length ?? 0;
        const verdicts = reflection.per_candidate || [];

        return (
          <div
            key={gen}
            className="rounded-lg border border-border bg-card p-3 space-y-2.5 shadow-xs"
          >
            {/* Header */}
            <div className="flex items-center justify-between border-b border-border/50 pb-2">
              <div className="flex items-center gap-2">
                <span className="flex size-5 items-center justify-center rounded-full bg-primary/10 text-[0.6875rem] font-bold text-primary">
                  {gen + 1}
                </span>
                <span className="font-heading text-sm font-semibold text-foreground">
                  Generation {gen + 1}
                </span>
              </div>
              {nextCount > 0 && (
                <Badge
                  variant="secondary"
                  className="font-mono text-[0.6875rem] gap-1"
                  title={`This reflection proposed ${nextCount} new ${nextCount === 1 ? "reward" : "rewards"} for the next generation.`}
                >
                  <ArrowRight className="size-3 text-muted-foreground" aria-hidden /> {nextCount} {nextCount === 1 ? "proposal" : "proposals"} next
                </Badge>
              )}
            </div>

            {/* Summary + collapsed full analysis */}
            <p className="text-xs text-foreground/80 leading-relaxed line-clamp-2">{summarize(reflection.analysis)}</p>
            {reflection.analysis && reflection.analysis.trim().length > 0 && (
              <details className="text-xs">
                <summary className="cursor-pointer text-primary hover:underline">Show full analysis</summary>
                <div className="space-y-1 pt-1">{renderSafeMarkdown(reflection.analysis)}</div>
              </details>
            )}

            {/* Per-candidate Verdict Chips */}
            {verdicts.length > 0 && (
              <div className="pt-2 border-t border-border/40">
                <div className="flex flex-wrap gap-1.5">
                  {verdicts.map((v, i) => {
                    const isPromising = v.verdict === "promising";
                    const isHacking = v.verdict === "hacking";
                    const isDiscard = v.verdict === "broken" || v.verdict === "weak";

                    return (
                      <div
                        key={i}
                        className={`inline-flex max-w-full items-center gap-1.5 px-2 py-0.5 rounded-md text-[0.6875rem] border font-mono transition-colors ${
                          isPromising
                            ? "bg-emerald-500/10 text-emerald-800 dark:text-emerald-300 border-emerald-500/30"
                            : isHacking
                            ? "bg-destructive/10 text-destructive border-destructive/30"
                            : isDiscard
                            ? "bg-muted text-muted-foreground border-border/60"
                            : "bg-secondary text-secondary-foreground border-border/80"
                        }`}
                        title={v.reason || undefined}
                      >
                        {isPromising ? (
                          <CheckCircle2 className="size-3 text-emerald-600 dark:text-emerald-400" />
                        ) : isHacking ? (
                          <AlertOctagon className="size-3 text-destructive" />
                        ) : (
                          <HelpCircle className="size-3 text-muted-foreground" />
                        )}
                        <span className="truncate font-semibold">{labelById.get(v.candidate_id) ?? "unknown candidate"}:</span>
                        <span className="capitalize">{v.verdict}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

export default ReflectionFeed;
