import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  Controls,
  Background,
  BackgroundVariant,
  Handle,
  Position,
  useReactFlow,
  type Node,
  type BuiltInEdge,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Crown, AlertTriangle, Layers, Loader2, XCircle, ArrowUp, ArrowDown, MousePointerClick, Sparkles } from "lucide-react";
import { formatFitness } from "./format";
import { SCORE_ROLE_COPY } from "@/lib/evidence";
import type { RewardCandidate } from "./forge-data";

/* ------------------------------------------------------------------ */
/* Layout constants                                                    */
/* ------------------------------------------------------------------ */

const NODE_W = 232;
const NODE_H = 184;
const GAP_X = 24;
const ROW_H = 232;
const LABEL_W = 96;
const LABEL_GAP = 16;
/** Below this zoom card text is illegible; wider trees pan horizontally instead of shrinking. */
const MIN_FIT_ZOOM = 0.8;
const FIT_PAD = 16;

const PENDING_STATUSES = new Set(["draft", "validating", "queued", "training"]);
const FAILED_STATUSES = new Set(["invalid", "failed"]);

/* ------------------------------------------------------------------ */
/* Node types                                                          */
/* ------------------------------------------------------------------ */

type CandidateNodeData = {
  candidate: RewardCandidate;
  isWinner: boolean;
  onWinnerPath: boolean;
  /** Proposed from scratch in a later generation (no parent), so it has no incoming line. */
  isFreshIdea: boolean;
  highFlags: RewardCandidate["flags"];
  /** 0..1 position of this score within the run's range (direction-aware). */
  scoreFraction: number | null;
  /** Score change vs the parent candidate, and whether that change is an improvement. */
  delta: { value: number; improved: boolean } | null;
  dimmed: boolean;
  onSelect: (cand: RewardCandidate) => void;
  onHover: (id: string | null) => void;
};

type GenLabelData = {
  generation: number;
  count: number;
  best: number | null;
};

type CandidateFlowNodeType = Node<CandidateNodeData, "candidate">;
type GenLabelNodeType = Node<GenLabelData, "genLabel">;
type TreeNode = CandidateFlowNodeType | GenLabelNodeType;

const hiddenHandle = "!size-1 !min-h-0 !min-w-0 !border-0 !bg-transparent";

function CandidateFlowNode({ data }: NodeProps<CandidateFlowNodeType>) {
  const { candidate, isWinner, onWinnerPath, isFreshIdea, highFlags, scoreFraction, delta, dimmed, onSelect, onHover } = data;
  const hasFlags = highFlags.length > 0;
  const hasScore = candidate.score !== null && candidate.score !== undefined;
  const isPending = PENDING_STATUSES.has(candidate.status);
  const isFailed = FAILED_STATUSES.has(candidate.status);

  const tone = isWinner
    ? "border-amber-500/80 bg-amber-50 ring-2 ring-amber-400/40 dark:bg-amber-500/10"
    : hasFlags
      ? "border-destructive/60 bg-destructive/[0.06]"
      : isFailed
        ? "border-dashed border-destructive/40 bg-card"
        : isPending
          ? "border-dashed border-border bg-card/80"
          : onWinnerPath
            ? "border-amber-400/50 bg-card"
            : "border-border bg-card";

  const barColor = isWinner ? "bg-amber-500" : hasFlags ? "bg-destructive/70" : "bg-primary/70";
  const flagTitle = highFlags.map((f) => `${f.code}: ${f.evidence}`).join("\n");

  return (
    <>
      <Handle type="target" position={Position.Top} className={hiddenHandle} isConnectable={false} />
      <button
        type="button"
        onClick={() => onSelect(candidate)}
        onFocus={() => onHover(candidate.id)}
        onBlur={() => onHover(null)}
        aria-label={`${candidate.label}, generation ${candidate.generation + 1}${
          hasScore ? `, score ${formatFitness(candidate.score)}` : `, ${candidate.status}`
        }${isWinner ? ", winner" : ""}${hasFlags ? ", reward hacking flag" : ""}. Open details.`}
        style={{ width: NODE_W, height: NODE_H }}
        className={`nodrag nopan flex flex-col rounded-xl border p-3 text-left shadow-sm transition-[opacity,box-shadow,transform,border-color] duration-200 hover:-translate-y-0.5 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${tone} ${
          dimmed ? "opacity-35" : "opacity-100"
        }`}
      >
        {/* Title + status marker */}
        <div className="flex items-start justify-between gap-2">
          <h4 className="min-w-0 flex-1 line-clamp-2 font-heading text-xs font-semibold leading-snug text-foreground" title={candidate.label}>
            {candidate.label}
          </h4>
          {isWinner ? (
            <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-amber-500/15 px-1.5 py-0.5 text-[0.6875rem] font-semibold text-amber-700 dark:text-amber-300">
              <Crown className="size-3 fill-amber-400 text-amber-500" aria-hidden /> Winner
            </span>
          ) : hasFlags ? (
            <span
              className="inline-flex shrink-0 items-center gap-1 rounded-full bg-destructive/15 px-1.5 py-0.5 text-[0.6875rem] font-semibold text-destructive"
              title={flagTitle}
            >
              <AlertTriangle className="size-3" aria-hidden /> Flagged
            </span>
          ) : null}
        </div>

        {isFreshIdea && (
          <span
            className="mt-1 inline-flex w-fit items-center gap-1 rounded-full border border-border bg-muted/60 px-1.5 py-px text-[0.6875rem] font-medium text-muted-foreground"
            title="Proposed from scratch this generation rather than refined from an earlier candidate"
          >
            <Sparkles className="size-2.5" aria-hidden /> New idea
          </span>
        )}
        <p className="mt-1 line-clamp-2 text-[0.6875rem] leading-relaxed text-muted-foreground" title={candidate.strategy}>
          {candidate.strategy}
        </p>

        {/* Score block */}
        <div className="mt-auto space-y-1.5">
          {hasScore && (
            <span className="block text-[0.6875rem] text-muted-foreground" title={SCORE_ROLE_COPY.search.tooltip}>
              {SCORE_ROLE_COPY.search.label}
            </span>
          )}
          <div className="flex items-end justify-between gap-2">
            {hasScore ? (
              <div className="flex items-baseline gap-1.5">
                <span
                  className={`font-mono text-base font-bold tabular-nums leading-none ${
                    isWinner ? "text-amber-600 dark:text-amber-300" : hasFlags ? "text-destructive" : "text-foreground"
                  }`}
                >
                  {formatFitness(candidate.score)}
                </span>
                {delta && (
                  <span
                    className={`inline-flex items-center font-mono text-[0.6875rem] tabular-nums ${
                      delta.improved ? "text-success" : "text-destructive"
                    }`}
                    title="Change vs the candidate it was refined from"
                  >
                    {delta.improved ? <ArrowUp className="size-3" aria-hidden /> : <ArrowDown className="size-3" aria-hidden />}
                    {formatFitness(Math.abs(delta.value))}
                  </span>
                )}
              </div>
            ) : isPending ? (
              <span className="inline-flex items-center gap-1 text-[0.6875rem] capitalize text-muted-foreground">
                <Loader2 className="size-3 animate-spin" aria-hidden /> {candidate.status}…
              </span>
            ) : isFailed ? (
              <span className="inline-flex items-center gap-1 text-[0.6875rem] capitalize text-destructive" title={candidate.failure_reason ?? undefined}>
                <XCircle className="size-3" aria-hidden /> {candidate.status}
              </span>
            ) : (
              <span className="text-[0.6875rem] capitalize text-muted-foreground">{candidate.status}</span>
            )}
            <span className="inline-flex items-center gap-1 font-mono text-[0.6875rem] text-muted-foreground">
              <Layers className="size-3" aria-hidden /> {candidate.terms?.length ?? 0} terms
            </span>
          </div>
          {/* Relative score bar: where this candidate sits in the run's score range */}
          <div className="h-1 w-full overflow-hidden rounded-full bg-muted" aria-hidden>
            {scoreFraction !== null && (
              <div
                className={`h-full rounded-full transition-[width] duration-500 ${barColor}`}
                style={{ width: `${Math.max(4, scoreFraction * 100)}%` }}
              />
            )}
          </div>
        </div>
      </button>
      <Handle type="source" position={Position.Bottom} className={hiddenHandle} isConnectable={false} />
    </>
  );
}

function GenLabelNode({ data }: NodeProps<GenLabelNodeType>) {
  return (
    <div style={{ width: LABEL_W, height: NODE_H }} className="flex flex-col justify-center border-r-2 border-border/70 pr-3 text-right">
      <div className="text-[0.6875rem] font-semibold text-muted-foreground">Generation</div>
      <div className="font-heading text-2xl font-semibold leading-tight text-foreground">{data.generation + 1}</div>
      <div className="mt-1 text-[0.6875rem] text-muted-foreground">
        {data.count} candidate{data.count === 1 ? "" : "s"}
      </div>
      {data.best !== null && (
        <div className="font-mono text-[0.6875rem] text-muted-foreground" title={`Best ${SCORE_ROLE_COPY.search.label.toLowerCase()} in this generation`}>
          best <span className="font-semibold text-foreground">{formatFitness(data.best)}</span>
        </div>
      )}
    </div>
  );
}

const nodeTypes = {
  candidate: CandidateFlowNode,
  genLabel: GenLabelNode,
};

/* ------------------------------------------------------------------ */
/* Layout: tidy tree, rows = generations, children centred under parent */
/* ------------------------------------------------------------------ */

type Layout = {
  positions: Map<string, { x: number; y: number }>;
  parentOf: Map<string, string>;
  childrenOf: Map<string, string[]>;
  generations: number[];
  minX: number;
  maxX: number;
};

function computeLayout(candidates: RewardCandidate[]): Layout {
  const byId = new Map(candidates.map((c) => [c.id, c]));
  const parentOf = new Map<string, string>();
  const childrenOf = new Map<string, string[]>();

  for (const c of candidates) {
    if (c.parent_id && byId.has(c.parent_id) && c.parent_id !== c.id) {
      parentOf.set(c.id, c.parent_id);
      const list = childrenOf.get(c.parent_id) ?? [];
      list.push(c.id);
      childrenOf.set(c.parent_id, list);
    }
  }

  const roots = candidates
    .filter((c) => !parentOf.has(c.id))
    .sort((a, b) => (a.generation ?? 0) - (b.generation ?? 0));

  // Subtree widths (guard against malformed cycles with a visited set).
  const width = new Map<string, number>();
  const measure = (id: string, seen: Set<string>): number => {
    if (seen.has(id)) return NODE_W;
    seen.add(id);
    const kids = childrenOf.get(id) ?? [];
    const kidsW = kids.reduce((s, k) => s + measure(k, seen), 0) + Math.max(0, kids.length - 1) * GAP_X;
    const w = Math.max(NODE_W, kidsW);
    width.set(id, w);
    return w;
  };

  const positions = new Map<string, { x: number; y: number }>();
  const place = (id: string, left: number, seen: Set<string>) => {
    if (seen.has(id)) return;
    seen.add(id);
    const w = width.get(id) ?? NODE_W;
    const gen = byId.get(id)?.generation ?? 0;
    positions.set(id, { x: left + (w - NODE_W) / 2, y: gen * ROW_H });
    const kids = childrenOf.get(id) ?? [];
    const kidsW = kids.reduce((s, k) => s + (width.get(k) ?? NODE_W), 0) + Math.max(0, kids.length - 1) * GAP_X;
    let cursor = left + (w - kidsW) / 2;
    for (const k of kids) {
      place(k, cursor, seen);
      cursor += (width.get(k) ?? NODE_W) + GAP_X;
    }
  };

  const measured = new Set<string>();
  const placed = new Set<string>();
  let cursor = 0;
  const firstGen = roots[0]?.generation ?? 0;
  // A childless "new idea" proposed in a later generation has no line to draw, so it can sit in
  // any free slot of its own row instead of opening a new column (keeps the tree compact).
  const isLooseIdea = (r: RewardCandidate) => (r.generation ?? 0) > firstGen && !(childrenOf.get(r.id)?.length);
  for (const r of roots) {
    if (isLooseIdea(r)) continue;
    const w = measure(r.id, measured);
    place(r.id, cursor, placed);
    cursor += w + GAP_X;
  }
  for (const r of roots) {
    if (!isLooseIdea(r)) continue;
    const y = (r.generation ?? 0) * ROW_H;
    const taken = Array.from(positions.values())
      .filter((p) => p.y === y)
      .map((p) => p.x)
      .sort((a, b) => a - b);
    const free = (x: number) => taken.every((tx) => x + NODE_W + GAP_X <= tx || x >= tx + NODE_W + GAP_X);
    const slot = [0, ...taken.map((tx) => tx + NODE_W + GAP_X)].filter((x) => x + NODE_W <= cursor - GAP_X && free(x)).sort((a, b) => a - b)[0];
    if (slot !== undefined) {
      positions.set(r.id, { x: slot, y });
      placed.add(r.id);
    } else {
      measure(r.id, measured);
      place(r.id, cursor, placed);
      cursor += NODE_W + GAP_X;
    }
  }
  // Anything unreachable (cycle members) gets appended so nothing silently disappears.
  for (const c of candidates) {
    if (!positions.has(c.id)) {
      positions.set(c.id, { x: cursor, y: (c.generation ?? 0) * ROW_H });
      cursor += NODE_W + GAP_X;
    }
  }

  const xs = Array.from(positions.values()).map((p) => p.x);
  const generations = Array.from(new Set(candidates.map((c) => c.generation ?? 0))).sort((a, b) => a - b);
  return {
    positions,
    parentOf,
    childrenOf,
    generations,
    minX: Math.min(...xs),
    maxX: Math.max(...xs) + NODE_W,
  };
}

/* ------------------------------------------------------------------ */
/* Component                                                           */
/* ------------------------------------------------------------------ */

interface EvolutionTreeProps {
  candidates: RewardCandidate[];
  winnerId?: string | null;
  direction?: "maximize" | "minimize";
  onSelectCandidate: (candidate: RewardCandidate) => void;
}

const highFlagsOf = (c: RewardCandidate) => (c.flags || []).filter((f) => f.severity === "high");
const isScored = (c: RewardCandidate) => c.status === "evaluated" && typeof c.score === "number" && Number.isFinite(c.score);

function TreeCanvas({ candidates, winnerId, direction = "maximize", onSelectCandidate }: EvolutionTreeProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const { setViewport } = useReactFlow();
  const wrapRef = useRef<HTMLDivElement>(null);
  const [wrapWidth, setWrapWidth] = useState(0);
  const [flowReady, setFlowReady] = useState(false);

  const better = useCallback(
    (a: number, b: number) => (direction === "maximize" ? a > b : a < b),
    [direction],
  );

  const effectiveWinnerId = useMemo(() => {
    if (winnerId) return winnerId;
    const evaluated = candidates.filter(isScored);
    if (evaluated.length === 0) return null;
    const clean = evaluated.filter((c) => highFlagsOf(c).length === 0);
    const pool = clean.length > 0 ? clean : evaluated;
    return pool.reduce((best, c) => (better(c.score!, best.score!) ? c : best)).id;
  }, [candidates, winnerId, better]);

  const layout = useMemo(() => computeLayout(candidates), [candidates]);

  // Ancestors of the winner, inclusive: the "path that won".
  const winnerPath = useMemo(() => {
    const path = new Set<string>();
    let cur = effectiveWinnerId;
    while (cur && !path.has(cur)) {
      path.add(cur);
      cur = layout.parentOf.get(cur) ?? null;
    }
    return path;
  }, [effectiveWinnerId, layout]);

  // Hovered node's full lineage: ancestors + descendants.
  const related = useMemo(() => {
    if (!hoveredId) return null;
    const set = new Set<string>([hoveredId]);
    let cur = layout.parentOf.get(hoveredId);
    while (cur && !set.has(cur)) {
      set.add(cur);
      cur = layout.parentOf.get(cur);
    }
    const stack = [...(layout.childrenOf.get(hoveredId) ?? [])];
    while (stack.length) {
      const id = stack.pop()!;
      if (set.has(id)) continue;
      set.add(id);
      stack.push(...(layout.childrenOf.get(id) ?? []));
    }
    return set;
  }, [hoveredId, layout]);

  const { nodes, edges } = useMemo(() => {
    const byId = new Map(candidates.map((c) => [c.id, c]));
    const scores = candidates.filter(isScored).map((c) => c.score!);
    const lo = scores.length ? Math.min(...scores) : 0;
    const hi = scores.length ? Math.max(...scores) : 0;
    const fraction = (s: number) => {
      if (hi === lo) return 1;
      const f = (s - lo) / (hi - lo);
      return direction === "maximize" ? f : 1 - f;
    };

    const flowNodes: TreeNode[] = [];
    const flowEdges: BuiltInEdge[] = [];

    for (const gen of layout.generations) {
      const inGen = candidates.filter((c) => (c.generation ?? 0) === gen);
      const scored = inGen.filter(isScored).map((c) => c.score!);
      const best = scored.length ? scored.reduce((b, s) => (better(s, b) ? s : b)) : null;
      flowNodes.push({
        id: `gen-label-${gen}`,
        type: "genLabel",
        position: { x: layout.minX - LABEL_W - LABEL_GAP, y: gen * ROW_H },
        data: { generation: gen, count: inGen.length, best },
        draggable: false,
        selectable: false,
        focusable: false,
      });
    }

    for (const cand of candidates) {
      const parentId = layout.parentOf.get(cand.id);
      const parent = parentId ? byId.get(parentId) : undefined;
      const delta =
        parent && isScored(parent) && isScored(cand)
          ? { value: cand.score! - parent.score!, improved: better(cand.score!, parent.score!) }
          : null;
      const highFlags = highFlagsOf(cand);

      flowNodes.push({
        id: cand.id,
        type: "candidate",
        position: layout.positions.get(cand.id)!,
        data: {
          candidate: cand,
          isWinner: cand.id === effectiveWinnerId,
          onWinnerPath: winnerPath.has(cand.id),
          isFreshIdea: !parentId && (cand.generation ?? 0) > (layout.generations[0] ?? 0),
          highFlags,
          scoreFraction: isScored(cand) ? fraction(cand.score!) : null,
          delta: delta && delta.value !== 0 ? delta : null,
          dimmed: related !== null && !related.has(cand.id),
          onSelect: onSelectCandidate,
          onHover: setHoveredId,
        },
        draggable: false,
        focusable: false,
      });

      if (parentId) {
        const onPath = winnerPath.has(cand.id);
        const flagged = highFlags.length > 0;
        const inFocus = related === null || (related.has(cand.id) && related.has(parentId));
        flowEdges.push({
          id: `edge-${parentId}-${cand.id}`,
          source: parentId,
          target: cand.id,
          type: "smoothstep",
          pathOptions: { borderRadius: 14 },
          animated: cand.status === "training",
          focusable: false,
          style: {
            stroke: onPath ? "hsl(var(--warning))" : flagged ? "hsl(var(--destructive) / 0.7)" : "hsl(var(--muted-foreground) / 0.45)",
            strokeWidth: onPath ? 2.5 : 1.5,
            strokeDasharray: flagged && !onPath ? "5 4" : undefined,
            opacity: inFocus ? 1 : 0.15,
            transition: "opacity 200ms ease",
          },
          zIndex: onPath ? 1 : 0,
        });
      }
    }

    return { nodes: flowNodes, edges: flowEdges };
  }, [candidates, layout, effectiveWinnerId, winnerPath, related, direction, better, onSelectCandidate]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWrapWidth(el.clientWidth));
    setWrapWidth(el.clientWidth);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Frame the tree at a readable zoom (>= MIN_FIT_ZOOM). Wider trees start left-aligned and pan.
  // Re-runs when a live run adds candidates.
  useEffect(() => {
    if (!flowReady || wrapWidth === 0) return;
    const left = layout.minX - LABEL_W - LABEL_GAP;
    const contentW = layout.maxX - left;
    const zoom = Math.min(1, Math.max(MIN_FIT_ZOOM, (wrapWidth - FIT_PAD * 2) / contentW));
    const scaledW = contentW * zoom;
    let x: number;
    if (scaledW + FIT_PAD * 2 <= wrapWidth) {
      x = (wrapWidth - scaledW) / 2 - left * zoom;
    } else {
      // Too wide to fit: start left-aligned, but slide just far enough that the winner is fully in view.
      x = FIT_PAD - left * zoom;
      const winnerPos = effectiveWinnerId ? layout.positions.get(effectiveWinnerId) : undefined;
      if (winnerPos) {
        const winnerRight = (winnerPos.x + NODE_W) * zoom + x;
        if (winnerRight > wrapWidth - FIT_PAD) x -= winnerRight - (wrapWidth - FIT_PAD);
      }
    }
    setViewport({ x, y: FIT_PAD, zoom }, { duration: 300 });
  }, [flowReady, wrapWidth, candidates.length, layout, effectiveWinnerId, setViewport]);

  // Size for zoom 1 (the max fit zoom) plus a strip at the bottom so zoom controls never cover cards.
  const CONTROLS_STRIP = 44;
  const height = Math.min(760, Math.max(320, layout.generations.length * ROW_H - (ROW_H - NODE_H) + FIT_PAD * 2 + CONTROLS_STRIP));

  return (
    <div ref={wrapRef} style={{ height }} className="relative w-full">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onInit={() => setFlowReady(true)}
        minZoom={0.3}
        maxZoom={1.5}
        // Hover handlers here (not on the card) also make React Flow give nodes pointer events,
        // which it otherwise disables when nodes are neither draggable nor selectable.
        onNodeMouseEnter={(_, node) => setHoveredId(node.type === "candidate" ? node.id : null)}
        onNodeMouseLeave={() => setHoveredId(null)}
        nodesDraggable={false}
        nodesConnectable={false}
        nodesFocusable={false}
        edgesFocusable={false}
        elementsSelectable={false}
        zoomOnScroll={false}
        zoomOnDoubleClick={false}
        panOnScroll={false}
        preventScrolling={false}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="hsl(var(--border))" />
        <Controls showInteractive={false} position="bottom-right" aria-label="Tree zoom controls" className="!shadow-sm [&>button]:!border-border [&>button]:!bg-card [&>button]:!fill-foreground" />
      </ReactFlow>
    </div>
  );
}

function Legend() {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[0.6875rem] text-muted-foreground">
      <span className="inline-flex items-center gap-1.5">
        <svg width="22" height="6" aria-hidden>
          <line x1="0" y1="3" x2="22" y2="3" stroke="hsl(var(--warning))" strokeWidth="2.5" />
        </svg>
        Path to winner
      </span>
      <span className="inline-flex items-center gap-1.5">
        <svg width="22" height="6" aria-hidden>
          <line x1="0" y1="3" x2="22" y2="3" stroke="hsl(var(--muted-foreground) / 0.6)" strokeWidth="1.5" />
        </svg>
        Refined from
      </span>
      <span className="inline-flex items-center gap-1.5">
        <svg width="22" height="6" aria-hidden>
          <line x1="0" y1="3" x2="22" y2="3" stroke="hsl(var(--destructive))" strokeWidth="1.5" strokeDasharray="5 4" />
        </svg>
        Hacking flag
      </span>
      <span className="inline-flex items-center gap-1.5">
        <ArrowUp className="size-3 text-success" aria-hidden />
        <ArrowDown className="-ml-1.5 size-3 text-destructive" aria-hidden />
        vs parent
      </span>
    </div>
  );
}

export function EvolutionTree(props: EvolutionTreeProps) {
  const { candidates = [] } = props;

  if (candidates.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-border p-12 text-center text-xs text-muted-foreground">
        No candidates yet. The tree fills in as each generation is proposed.
      </div>
    );
  }

  return (
    <section
      aria-label="Reward evolution tree"
      className="overflow-hidden rounded-xl border border-border bg-card/60"
    >
      <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-border/70 bg-card px-4 py-2.5">
        <p className="inline-flex items-center gap-1.5 text-[0.6875rem] text-muted-foreground">
          <MousePointerClick className="size-3.5" aria-hidden />
          Each row is a generation. Hover a card to trace its lineage, click for details, drag to pan.
        </p>
        <Legend />
      </header>
      <ReactFlowProvider>
        <TreeCanvas {...props} candidates={candidates} />
      </ReactFlowProvider>
    </section>
  );
}

export default EvolutionTree;
