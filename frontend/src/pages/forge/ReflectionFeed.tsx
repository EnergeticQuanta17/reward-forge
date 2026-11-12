import { useMemo, ReactNode } from "react";
import { Bot, Sparkles, CheckCircle2, AlertOctagon, HelpCircle, ArrowRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { normalizeReflections, type ReflectionDraft, type ReflectionRecord, type RewardCandidate } from "./forge-data";

/**
 * Safely parse markdown text into React elements without raw HTML or dangerouslySetInnerHTML.
 */
function renderSafeMarkdown(text: string): ReactNode[] {
  if (!text) return [];

  const lines = text.split("\n");
  const elements: ReactNode[] = [];
  let currentList: string[] = [];

  const flushList = () => {
    if (currentList.length > 0) {
      elements.push(
        <ul key={`list-${elements.length}`} className="list-disc list-inside space-y-1 my-1.5 pl-1 text-muted-foreground">
          {currentList.map((item, idx) => (
            <li key={idx} className="leading-relaxed">
              {renderInline(item)}
            </li>
          ))}
        </ul>
      );
      currentList = [];
    }
  };

  const renderInline = (str: string): ReactNode[] => {
    // Regex splits by code blocks `...` and bold **...**
    const parts: ReactNode[] = [];
    const regex = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let lastIdx = 0;
    let match;

    while ((match = regex.exec(str)) !== null) {
      if (match.index > lastIdx) {
        parts.push(str.slice(lastIdx, match.index));
      }
      const token = match[0];
      if (token.startsWith("`") && token.endsWith("`")) {
        parts.push(
          <code key={`code-${lastIdx}`} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.72rem] text-foreground">
            {token.slice(1, -1)}
          </code>
        );
      } else if (token.startsWith("**") && token.endsWith("**")) {
        parts.push(
          <strong key={`bold-${lastIdx}`} className="font-semibold text-foreground">
            {token.slice(2, -2)}
          </strong>
        );
      }
      lastIdx = regex.lastIndex;
    }

    if (lastIdx < str.length) {
      parts.push(str.slice(lastIdx));
    }
    return parts;
  };

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      flushList();
      continue;
    }

    if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      currentList.push(trimmed.slice(2));
      continue;
    }

    flushList();

    if (trimmed.startsWith("### ")) {
      elements.push(
        <h5 key={`h5-${i}`} className="font-heading font-semibold text-xs text-foreground mt-2 mb-1">
          {renderInline(trimmed.slice(4))}
        </h5>
      );
    } else if (trimmed.startsWith("## ")) {
      elements.push(
        <h4 key={`h4-${i}`} className="font-heading font-semibold text-sm text-foreground mt-2 mb-1">
          {renderInline(trimmed.slice(3))}
        </h4>
      );
    } else if (trimmed.startsWith("# ")) {
      elements.push(
        <h3 key={`h3-${i}`} className="font-heading font-bold text-sm text-foreground mt-3 mb-1.5">
          {renderInline(trimmed.slice(2))}
        </h3>
      );
    } else if (trimmed.startsWith("> ")) {
      elements.push(
        <blockquote key={`quote-${i}`} className="border-l-2 border-primary/50 pl-2.5 py-0.5 text-xs italic text-muted-foreground my-1.5">
          {renderInline(trimmed.slice(2))}
        </blockquote>
      );
    } else {
      elements.push(
        <p key={`p-${i}`} className="text-xs text-muted-foreground leading-relaxed my-1">
          {renderInline(trimmed)}
        </p>
      );
    }
  }

  flushList();
  return elements;
}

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
      <div className="rounded-xl border border-dashed border-border/70 p-6 text-center text-xs text-muted-foreground">
        <Bot className="size-8 mx-auto mb-2 text-muted-foreground/50" />
        <p className="font-medium text-foreground">No reflections recorded yet</p>
        <p className="mt-1 text-muted-foreground/80">
          The LLM reflection agent reviews telemetry, hacking flags, and learning curves at the end of each generation.
        </p>
      </div>
    );
  }

  return (
    <div className={`space-y-4 ${className}`}>
      {sortedReflections.map(({ gen, reflection }) => {
        const nextCount = reflection.next_candidates?.length ?? 0;
        const verdicts = reflection.per_candidate || [];

        return (
          <div
            key={gen}
            className="rounded-xl border border-border bg-card p-4 space-y-3.5 shadow-xs transition-all duration-300 animate-in fade-in slide-in-from-top-1"
          >
            {/* Header */}
            <div className="flex items-center justify-between border-b border-border/50 pb-2.5">
              <div className="flex items-center gap-2">
                <span className="flex size-5 items-center justify-center rounded-full bg-primary/10 text-[0.65rem] font-bold text-primary">
                  {gen}
                </span>
                <span className="font-heading text-sm font-semibold text-foreground">
                  Generation {gen} Reflection
                </span>
              </div>
              {nextCount > 0 && (
                <Badge variant="secondary" className="font-mono text-[0.68rem] gap-1">
                  <ArrowRight className="size-3 text-muted-foreground" /> Next: {nextCount} cands
                </Badge>
              )}
            </div>

            {/* Markdown Analysis */}
            <div className="text-xs space-y-1">
              {renderSafeMarkdown(reflection.analysis)}
            </div>

            {/* Per-candidate Verdict Chips */}
            {verdicts.length > 0 && (
              <div className="pt-2 border-t border-border/40 space-y-2">
                <span className="text-[0.68rem] font-mono uppercase tracking-wider text-muted-foreground block font-medium">
                  Candidate Verdicts
                </span>
                <div className="flex flex-wrap gap-2">
                  {verdicts.map((v, i) => {
                    const isPromising = v.verdict === "promising";
                    const isHacking = v.verdict === "hacking";
                    const isDiscard = v.verdict === "broken" || v.verdict === "weak";

                    return (
                      <div
                        key={i}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[0.7rem] border font-mono transition-colors ${
                          isPromising
                            ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/30"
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
                        <span className="font-semibold" title={v.candidate_id}>{labelById.get(v.candidate_id) ?? "unknown candidate"}:</span>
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
