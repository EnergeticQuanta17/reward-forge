import { useMemo, useCallback } from "react";
import {
  ReactFlow,
  Controls,
  Background,
  BackgroundVariant,
  MiniMap,
  Handle,
  Position,
  type Node,
  type Edge,
  type NodeProps,
  MarkerType,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Crown, AlertTriangle, Layers, Award } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import type { RewardCandidate } from "./forge-data";

type CandidateNodeData = {
  candidate: RewardCandidate;
  isWinner: boolean;
  hasFlags: boolean;
  onSelect: (cand: RewardCandidate) => void;
};

type CustomCandidateNode = Node<CandidateNodeData, "candidate">;

function CandidateFlowNode({ data }: NodeProps<CustomCandidateNode>) {
  const { candidate, isWinner, hasFlags, onSelect } = data;
  const isEvaluated = candidate.status === "evaluated" && candidate.score !== null;

  return (
    <div
      onClick={() => onSelect(candidate)}
      className={`group relative min-w-[210px] max-w-[240px] cursor-pointer rounded-xl border p-3.5 shadow-sm transition-all duration-200 hover:scale-[1.02] hover:shadow-md ${
        isWinner
          ? "border-amber-500/80 bg-amber-500/10 shadow-amber-500/10 ring-2 ring-amber-500/30"
          : hasFlags
          ? "border-destructive/80 bg-destructive/10 ring-1 ring-destructive/40"
          : isEvaluated
          ? "border-primary/40 bg-card hover:border-primary/80"
          : "border-border bg-card/70 opacity-80"
      }`}
    >
      <Handle
        type="target"
        position={Position.Top}
        className="size-2 bg-muted-foreground border-border"
        isConnectable={false}
      />

      {/* Header with Winner Crown / Flags / Gen Badge */}
      <div className="flex items-center justify-between gap-2 pb-1.5 border-b border-border/40">
        <Badge
          variant="outline"
          className="font-mono text-[0.62rem] py-0 px-1.5 bg-muted/60"
        >
          Gen {candidate.generation}
        </Badge>

        <div className="flex items-center gap-1">
          {hasFlags && (
            <span
              className="inline-flex items-center gap-0.5 rounded bg-destructive/20 px-1 py-0.5 text-[0.6rem] font-bold text-destructive uppercase"
              title="Reward hacking flag raised"
            >
              <AlertTriangle className="size-2.5" /> Flag
            </span>
          )}
          {isWinner && (
            <span
              className="inline-flex items-center gap-0.5 rounded bg-amber-500/20 px-1.5 py-0.5 text-[0.65rem] font-bold text-amber-400 uppercase"
              title="Top Discovered Policy Candidate"
            >
              <Crown className="size-3 fill-amber-400 text-amber-400" /> Winner
            </span>
          )}
        </div>
      </div>

      {/* Candidate Label & Strategy */}
      <div className="mt-2 space-y-1">
        <h4 className="font-heading text-xs font-semibold text-foreground truncate" title={candidate.label}>
          {candidate.label}
        </h4>
        <p className="text-[0.68rem] text-muted-foreground line-clamp-1 italic" title={candidate.strategy}>
          {candidate.strategy}
        </p>
      </div>

      {/* Score & Terms Summary */}
      <div className="mt-2.5 flex items-center justify-between text-xs pt-1.5 border-t border-border/40">
        <span className="text-[0.68rem] text-muted-foreground flex items-center gap-1 font-mono">
          <Layers className="size-3" /> {candidate.terms?.length ?? 0} terms
        </span>
        <div className="font-mono text-xs font-bold text-right">
          {candidate.score !== null && candidate.score !== undefined ? (
            <span className={isWinner ? "text-amber-400 font-extrabold" : "text-primary"}>
              {candidate.score.toFixed(2)}
            </span>
          ) : (
            <span className="text-muted-foreground text-[0.68rem] capitalize font-normal">
              {candidate.status}
            </span>
          )}
        </div>
      </div>

      <Handle
        type="source"
        position={Position.Bottom}
        className="size-2 bg-muted-foreground border-border"
        isConnectable={false}
      />
    </div>
  );
}

const nodeTypes = {
  candidate: CandidateFlowNode,
};

interface EvolutionTreeProps {
  candidates: RewardCandidate[];
  winnerId?: string | null;
  direction?: "maximize" | "minimize";
  onSelectCandidate: (candidate: RewardCandidate) => void;
}

export function EvolutionTree({
  candidates = [],
  winnerId,
  direction = "maximize",
  onSelectCandidate,
}: EvolutionTreeProps) {
  // Compute winner if not explicitly provided
  const effectiveWinnerId = useMemo(() => {
    if (winnerId) return winnerId;
    const evaluated = candidates.filter((c) => c.status === "evaluated" && c.score !== null);
    if (evaluated.length === 0) return null;
    const clean = evaluated.filter((c) => !c.flags || c.flags.length === 0);
    const pool = clean.length > 0 ? clean : evaluated;
    const sorted = [...pool].sort((a, b) => {
      const sa = a.score ?? -Infinity;
      const sb = b.score ?? -Infinity;
      return direction === "maximize" ? sb - sa : sa - sb;
    });
    return sorted[0]?.id ?? null;
  }, [candidates, winnerId, direction]);

  const { nodes, edges } = useMemo(() => {
    // Group candidates by generation
    const byGen = new Map<number, RewardCandidate[]>();
    candidates.forEach((cand) => {
      const g = cand.generation ?? 0;
      if (!byGen.has(g)) byGen.set(g, []);
      byGen.get(g)!.push(cand);
    });

    const generations = Array.from(byGen.keys()).sort((a, b) => a - b);
    const flowNodes: CustomCandidateNode[] = [];
    const flowEdges: Edge[] = [];
    const candMap = new Map<string, RewardCandidate>();
    candidates.forEach((c) => candMap.set(c.id, c));

    // Layout configuration
    const NODE_WIDTH = 230;
    const GAP_X = 50;
    const GAP_Y = 170;

    generations.forEach((gen, genIdx) => {
      const genCandidates = byGen.get(gen) || [];
      const totalWidth = genCandidates.length * (NODE_WIDTH + GAP_X) - GAP_X;
      const startX = -totalWidth / 2;

      genCandidates.forEach((cand, idx) => {
        const x = startX + idx * (NODE_WIDTH + GAP_X);
        const y = genIdx * GAP_Y + 40;

        const isWinner = cand.id === effectiveWinnerId;
        const hasFlags = Boolean(cand.flags && cand.flags.length > 0);

        flowNodes.push({
          id: cand.id,
          type: "candidate",
          position: { x, y },
          data: {
            candidate: cand,
            isWinner,
            hasFlags,
            onSelect: onSelectCandidate,
          },
        });

        // Edge handling: if cand.parent_id is set
        if (cand.parent_id && candMap.has(cand.parent_id)) {
          flowEdges.push({
            id: `edge-${cand.parent_id}-${cand.id}`,
            source: cand.parent_id,
            target: cand.id,
            type: "smoothstep",
            animated: cand.status === "training",
            style: {
              stroke: isWinner
                ? "hsl(var(--warning))"
                : hasFlags
                ? "hsl(var(--destructive))"
                : "hsl(var(--primary) / 0.5)",
              strokeWidth: isWinner ? 2.5 : 1.5,
            },
            markerEnd: {
              type: MarkerType.ArrowClosed,
              color: isWinner
                ? "hsl(var(--warning))"
                : hasFlags
                ? "hsl(var(--destructive))"
                : "hsl(var(--muted-foreground))",
            },
          });
        } else if (gen > 0) {
          // If no explicit parent_id, link to previous generation's top or matching index candidate
          const prevGenCandidates = byGen.get(gen - 1) || [];
          if (prevGenCandidates.length > 0) {
            const parent = prevGenCandidates[Math.min(idx, prevGenCandidates.length - 1)];
            flowEdges.push({
              id: `edge-${parent.id}-${cand.id}`,
              source: parent.id,
              target: cand.id,
              type: "smoothstep",
              style: {
                stroke: "hsl(var(--border))",
                strokeWidth: 1.2,
                strokeDasharray: "4 4",
              },
              markerEnd: {
                type: MarkerType.ArrowClosed,
                color: "hsl(var(--muted-foreground))",
              },
            });
          }
        }
      });
    });

    return { nodes: flowNodes, edges: flowEdges };
  }, [candidates, effectiveWinnerId, onSelectCandidate]);

  if (candidates.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-border p-12 text-center text-xs text-muted-foreground">
        No candidate tree generated yet.
      </div>
    );
  }

  return (
    <div className="h-[520px] w-full rounded-xl border border-border bg-card/60 relative overflow-hidden">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.2 }}
        minZoom={0.2}
        maxZoom={1.5}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={16} size={1} color="hsl(var(--border))" />
        <Controls className="bg-card border-border text-foreground fill-foreground" />
        <MiniMap
          nodeColor={(node) => {
            const n = node as unknown as CustomCandidateNode;
            if (n.data?.isWinner) return "hsl(var(--warning))";
            if (n.data?.hasFlags) return "hsl(var(--destructive))";
            return "hsl(var(--primary))";
          }}
          className="bg-card border border-border rounded-lg"
          zoomable
          pannable
        />
      </ReactFlow>
    </div>
  );
}

export default EvolutionTree;
