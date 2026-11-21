import { useState, useMemo } from "react";
import { ChevronDown, ChevronRight, Layers, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { RewardCandidate } from "./forge-data";
import { CandidateCard } from "./CandidateCard";

export function CandidateGrid({
  candidates,
  direction = "maximize",
  onSelectCandidate,
  winnerId: validatedWinnerId,
}: {
  candidates: RewardCandidate[];
  direction?: "maximize" | "minimize";
  /** Winner picked by multi-seed validation; overrides the search-score ranking. */
  winnerId?: string | null;
  onSelectCandidate?: (candidate: RewardCandidate) => void;
}) {
  // Group candidates by generation
  const groupedByGen = useMemo(() => {
    const map = new Map<number, RewardCandidate[]>();
    for (const c of candidates) {
      const gen = c.generation ?? 0;
      if (!map.has(gen)) map.set(gen, []);
      map.get(gen)!.push(c);
    }
    // Sort descending by generation
    return Array.from(map.entries()).sort(([a], [b]) => b - a);
  }, [candidates]);

  // Track expanded state for each generation (default: newest expanded)
  const [collapsedGens, setCollapsedGens] = useState<Record<number, boolean>>({});

  const labelById = useMemo(() => new Map(candidates.map((c) => [c.id, c.label])), [candidates]);

  // Best candidate without a high-severity hacking flag (mirrors backend rank_candidates).
  const winnerId = useMemo(() => {
    if (validatedWinnerId) return validatedWinnerId;
    const valid = candidates.filter(
      (c) => c.status === "evaluated" && c.score != null && !(c.flags || []).some((f) => f.severity === "high")
    );
    if (!valid.length) return null;
    const sorted = [...valid].sort((a, b) =>
      direction === "maximize" ? (b.score ?? 0) - (a.score ?? 0) : (a.score ?? 0) - (b.score ?? 0)
    );
    return sorted[0].id;
  }, [candidates, direction, validatedWinnerId]);

  // Default open: the generation holding the winner, else the newest. User toggles override.
  const defaultOpenGen = useMemo(() => {
    const winner = candidates.find((c) => c.id === winnerId);
    if (winner) return winner.generation ?? 0;
    return groupedByGen.length ? groupedByGen[0][0] : 0;
  }, [candidates, winnerId, groupedByGen]);

  const toggleGen = (gen: number) => {
    setCollapsedGens((prev) => ({ ...prev, [gen]: !(prev[gen] ?? gen !== defaultOpenGen) }));
  };

  if (!candidates || candidates.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-border/80 p-8 text-center text-sm text-muted-foreground">
        No candidate policies generated yet.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {groupedByGen.map(([gen, cands]) => {
        const isCollapsed = collapsedGens[gen] ?? gen !== defaultOpenGen;

        return (
          <div key={gen} className="space-y-2">
            {/* Generation Section Header */}
            <div className="flex items-center justify-between border-b border-border/60 pb-1.5">
              <button
                type="button"
                onClick={() => toggleGen(gen)}
                aria-expanded={!isCollapsed}
                className="flex min-h-6 items-center gap-2 text-left hover:text-foreground transition-colors group"
              >
                {isCollapsed ? (
                  <ChevronRight className="size-4 text-muted-foreground group-hover:text-foreground" />
                ) : (
                  <ChevronDown className="size-4 text-muted-foreground group-hover:text-foreground" />
                )}
                <span className="font-heading text-sm font-semibold">
                  Generation {gen + 1}
                </span>
                <span className="font-mono text-xs text-muted-foreground">
                  ({cands.length} {cands.length === 1 ? "candidate" : "candidates"})
                </span>
                {gen === defaultOpenGen && winnerId && cands.some((c) => c.id === winnerId) && (
                  <span className="text-xs font-medium text-muted-foreground">· has the winner</span>
                )}
              </button>
            </div>

            {/* Candidates Grid */}
            {!isCollapsed && (
              <div className="grid gap-x-3 gap-y-3 sm:grid-cols-2 xl:grid-cols-3">
                {cands.map((cand) => (
                  <CandidateCard
                    key={cand.id}
                    candidate={cand}
                    isWinner={cand.id === winnerId}
                    parentLabel={cand.parent_id ? labelById.get(cand.parent_id) ?? "unknown parent" : undefined}
                    onClick={() => onSelectCandidate && onSelectCandidate(cand)}
                  />
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
