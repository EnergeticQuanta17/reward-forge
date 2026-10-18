import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Background, BackgroundVariant, BaseEdge, EdgeLabelRenderer, getSmoothStepPath, Controls, Handle, MiniMap, Position, ReactFlow, ReactFlowProvider, useNodesState, useReactFlow, type Edge, type EdgeProps, type Node, type NodeProps, type NodeChange, type CoordinateExtent, MarkerType } from "@xyflow/react";
import { ChevronDown, ChevronRight, Crosshair, Download, Expand, GitBranch, LayoutGrid, Route, GripHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { LineageNode, LineageTree } from "./experiment-lineage-data";
import { formatValue } from "./experiment-lineage-data";
import LineageTransitionDialog from "./LineageTransitionDialog";
import { parameterName } from "./lineage-parameter-name";
import "@xyflow/react/dist/style.css";

type ExperimentGraphNode = Node<{ card: ReactNode; name: string; horizontal: boolean; childCount: number; collapsed: boolean; toggle: () => void; muted: boolean }, "experiment">;
function ExperimentNode({ data }: NodeProps<ExperimentGraphNode>) {
  return <div className={`lineage-graph-node ${data.muted ? "is-muted" : ""}`}>
    <div className="lineage-node-drag" title="Drag to arrange this experiment"><GripHorizontal size={16} /></div>
    <Handle type="target" position={data.horizontal ? Position.Left : Position.Top} isConnectable={false} />
    <div className="nodrag nopan">{data.card}</div>
    {data.childCount > 0 && <button className="lineage-collapse nodrag nopan" onClick={data.toggle} aria-label={`${data.collapsed ? "Expand" : "Collapse"} descendants of ${data.name}`} title={`${data.childCount} direct descendants`}>
      {data.collapsed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}{data.childCount}
    </button>}
    <Handle type="source" position={data.horizontal ? Position.Right : Position.Bottom} isConnectable={false} />
  </div>;
}
const nodeTypes = { experiment: ExperimentNode };
type ChangeEdge = Edge<{ caption: string; description: string; inspect: (trigger?: HTMLButtonElement) => void }, "change">;
function LineageChangeEdge(props: EdgeProps<ChangeEdge>) {
  const [path, x, y] = getSmoothStepPath(props);
  const vertical = props.targetPosition === Position.Top;
  return <>
    <BaseEdge id={props.id} path={path} markerEnd={props.markerEnd} style={props.style} interactionWidth={28} />
    <EdgeLabelRenderer><button className="lineage-edge-label nodrag nopan" style={{ maxWidth: vertical ? 236 : 96, transform: `translate(-50%, -50%) translate(${vertical ? props.targetX : x}px, ${vertical ? props.targetY - 18 : y}px)` }} aria-label={props.data?.description} title={props.data?.description} onClick={event => { event.stopPropagation(); props.data?.inspect(event.currentTarget); }}>{props.data?.caption}</button></EdgeLabelRenderer>
  </>;
}
const edgeTypes = { change: LineageChangeEdge };

type Props = { tree: LineageTree; visibleIds: Set<string>; selectedId: string | null; query: string; renderCard: (node: LineageNode) => ReactNode; onSelect: (id: string) => void };

function Graph({ tree, visibleIds, selectedId, query, renderCard, onSelect }: Props) {
  const flow = useReactFlow<ExperimentGraphNode>();
  const viewportRef = useRef<HTMLDivElement>(null);
  const [canvasSize, setCanvasSize] = useState({ width: 800, height: 600 });
  const [family, setFamily] = useState("");
  const [horizontal, setHorizontal] = useState(false);
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [pathOnly, setPathOnly] = useState(false);
  const [layoutVersion, setLayoutVersion] = useState(0);
  const [expanded, setExpanded] = useState(false);
  const [transition, setTransition] = useState<{ parentId: string; childId: string } | null>(null);
  const edgeTrigger = useRef<HTMLButtonElement | null>(null);
  const byId = useMemo(() => new Map(tree.nodes.map(n => [n.id, n])), [tree.nodes]);
  const roots = tree.nodes.filter(n => !n.parent_id || !byId.has(n.parent_id));
  const children = useMemo(() => {
    const map = new Map<string, LineageNode[]>();
    tree.nodes.forEach(n => { if (n.parent_id) map.set(n.parent_id, [...(map.get(n.parent_id) ?? []), n]); });
    return map;
  }, [tree.nodes]);
  const rootOf = (id: string | null) => {
    let node = id ? byId.get(id) : undefined;
    const seen = new Set<string>();
    while (node?.parent_id && byId.has(node.parent_id) && !seen.has(node.id)) { seen.add(node.id); node = byId.get(node.parent_id); }
    return node?.id;
  };
  const selectedRoot = rootOf(selectedId);
  const effectiveFamily = family || selectedRoot || roots[0]?.id;
  const ancestors = new Set<string>();
  let ancestor = selectedId ? byId.get(selectedId) : undefined;
  while (ancestor && !ancestors.has(ancestor.id)) { ancestors.add(ancestor.id); ancestor = ancestor.parent_id ? byId.get(ancestor.parent_id) : undefined; }
  const matchingRoots = roots.filter(n => visibleIds.has(n.id));
  // Searching across all families keeps a result's complete ancestor chain visible.
  const displayedRoots = query.trim() || effectiveFamily === "all" ? matchingRoots : matchingRoots.filter(n => n.id === effectiveFamily);
  const activeCount = roots.filter(n => children.has(n.id)).length;
  const toggle = (id: string) => setCollapsed(current => { const next = new Set(current); if (next.has(id)) next.delete(id); else next.add(id); return next; });
  const graphNodes: ExperimentGraphNode[] = [];
  const graphEdges: Edge[] = [];
  let cursor = 0;
  const placed = new Set<string>();
  const walk = (node: LineageNode, depth: number): number => {
    if (placed.has(node.id)) return cursor;
    placed.add(node.id);
    const descendants = !query.trim() && collapsed.has(node.id) ? [] : (children.get(node.id) ?? []).filter(n => visibleIds.has(n.id) && !placed.has(n.id));
    const positions = descendants.map(child => {
      const position = walk(child, depth + 1);
      const change = child.change_set[0];
      const onPath = ancestors.has(node.id) && ancestors.has(child.id);
      graphEdges.push({ id: `${node.id}-${child.id}`, source: node.id, target: child.id, type: "change", data: {
        caption: change ? `${parameterName(change.path)}: ${formatValue(change.before)} → ${formatValue(change.after)}${child.change_set.length > 1 ? ` · +${child.change_set.length - 1}` : ""}` : "Inspect transition",
        description: `Inspect changes from ${node.name} to ${child.name}`,
        inspect: (trigger?: HTMLButtonElement) => { edgeTrigger.current = trigger ?? null; setTransition({ parentId: node.id, childId: child.id }); },
      }, animated: child.status === "running", style: { stroke: onPath ? "hsl(var(--primary))" : child.relation === "ablation" ? "hsl(var(--warning))" : "hsl(var(--muted-foreground))", strokeWidth: onPath ? 2.5 : 1.5, opacity: pathOnly && !onPath ? .15 : .8 }, markerEnd: { type: MarkerType.ArrowClosed, color: onPath ? "hsl(var(--primary))" : "hsl(var(--muted-foreground))" } });
      return position;
    });
    const transverse = positions.length ? (positions[0] + positions[positions.length - 1]) / 2 : cursor++;
    graphNodes.push({ id: node.id, type: "experiment", dragHandle: ".lineage-node-drag", position: horizontal ? { x: depth * 376, y: transverse * 292 } : { x: transverse * 304, y: depth * 320 }, data: { card: renderCard(node), name: node.name, horizontal, childCount: children.get(node.id)?.length ?? 0, collapsed: collapsed.has(node.id), toggle: () => toggle(node.id), muted: pathOnly && !ancestors.has(node.id) }, selected: node.id === selectedId });
    return transverse;
  };
  displayedRoots.forEach(root => { walk(root, 0); cursor += .5; });
  const [nodes, setNodes, applyNodeChanges] = useNodesState<ExperimentGraphNode>([]);
  // A finite world prevents both the main canvas and minimap from panning into empty space.
  const worldExtent: CoordinateExtent = [
    [Math.min(0, ...graphNodes.map(n => n.position.x)) - 24, Math.min(0, ...graphNodes.map(n => n.position.y)) - 32],
    [Math.max(268, ...graphNodes.map(n => n.position.x + 268)) + 24, Math.max(244, ...graphNodes.map(n => n.position.y + 244)) + 24],
  ];
  const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));
  const onNodesChange = (changes: NodeChange<ExperimentGraphNode>[]) => {
    const viewport = flow.getViewport();
    const size = viewportRef.current?.getBoundingClientRect();
    applyNodeChanges(changes.map(change => {
      if (change.type !== "position" || !change.position || !size) return change;
      // A dragged card, including its grip, stays inside the visible canvas.
      const minX = Math.max(worldExtent[0][0], (12 - viewport.x) / viewport.zoom);
      const minY = Math.max(worldExtent[0][1], (24 - viewport.y) / viewport.zoom);
      const maxX = Math.min(worldExtent[1][0] - 268, (size.width - 12 - viewport.x) / viewport.zoom - 268);
      const maxY = Math.min(worldExtent[1][1] - 244, (size.height - 24 - viewport.y) / viewport.zoom - 244);
      return { ...change, position: { x: clamp(change.position.x, minX, Math.max(minX, maxX)), y: clamp(change.position.y, minY, Math.max(minY, maxY)) } };
    }));
  };
  const constrainViewport = () => {
    const viewport = flow.getViewport();
    const size = viewportRef.current?.getBoundingClientRect();
    if (!size) return;
    const x1 = -worldExtent[0][0] * viewport.zoom;
    const x2 = size.width - worldExtent[1][0] * viewport.zoom;
    const y1 = -worldExtent[0][1] * viewport.zoom;
    const y2 = size.height - worldExtent[1][1] * viewport.zoom;
    const x = clamp(viewport.x, Math.min(x1, x2), Math.max(x1, x2));
    const y = clamp(viewport.y, Math.min(y1, y2), Math.max(y1, y2));
    if (Math.abs(x - viewport.x) > .5 || Math.abs(y - viewport.y) > .5) void flow.setViewport({ ...viewport, x, y });
  };
  // Preserve manually arranged positions until the topology or layout is changed.
  const topology = graphNodes.map(n => `${n.id}:${byId.get(n.id)?.parent_id ?? "root"}`).sort().join("|");
  useEffect(() => {
    setNodes(graphNodes);
    const timer = window.setTimeout(() => { void flow.fitView({ padding: .18, duration: 250, minZoom: .15, maxZoom: 1 }); }, 80);
    return () => window.clearTimeout(timer);
    // Layout changes and visibility changes reset positions; selection does not.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topology, horizontal, layoutVersion]);
  useEffect(() => {
    if (!viewportRef.current) return;
    let timer: number;
    const observer = new ResizeObserver(entries => {
      const { width, height } = entries[0].contentRect;
      setCanvasSize({ width, height });
      window.clearTimeout(timer);
      timer = window.setTimeout(() => { void flow.fitView({ padding: .18, duration: 200, minZoom: .15, maxZoom: 1 }); }, 100);
    });
    observer.observe(viewportRef.current);
    return () => { observer.disconnect(); window.clearTimeout(timer); };
  }, [flow]);
  useEffect(() => {
    if (!expanded) return;
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape" && !event.defaultPrevented && !transition) setExpanded(false); };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [expanded, transition]);

  const exportTree = () => {
    const ids = new Set(graphNodes.map(n => n.id));
    const url = URL.createObjectURL(new Blob([JSON.stringify({ nodes: tree.nodes.filter(n => ids.has(n.id)), studies: tree.studies.filter(s => ids.has(s.baseline_node_id)) }, null, 2)], { type: "application/json" }));
    const link = document.createElement("a"); link.href = url; link.download = "experiment-lineage.json"; link.click(); URL.revokeObjectURL(url);
  };
  const transitionParent = transition ? byId.get(transition.parentId) : undefined;
  const transitionChild = transition ? byId.get(transition.childId) : undefined;
  return <section className={`lineage-graph ${expanded ? "is-expanded" : ""}`} aria-label="Experiment ancestry tree">
    <header className="lineage-graph-header"><div><span className="policy-eyebrow"><GitBranch size={13} /> Research tree</span><h2>{effectiveFamily === "all" || query.trim() ? "Experiment forest" : byId.get(effectiveFamily ?? "")?.name}</h2></div><span>{graphNodes.length} experiments · {graphEdges.length} connections</span></header>
    <div className="lineage-graph-tools">
      <label className="lineage-family-picker"><span>Research family</span><select aria-label="Research family" value={effectiveFamily ?? "all"} onChange={e => { const id = e.target.value; setFamily(id); if (id !== "all") onSelect(id); setPathOnly(false); }}><option value="all">All families ({roots.length})</option>{roots.map(n => <option key={n.id} value={n.id}>{n.name} · {n.id.slice(-6)} · {children.has(n.id) ? "active tree" : "independent root"}</option>)}</select></label>
      <div className="lineage-graph-actions">
        <Button size="sm" variant="outline" onClick={() => setHorizontal(v => !v)} aria-label="Switch tree orientation"><LayoutGrid />{horizontal ? "Left → right" : "Top → down"}</Button>
        <Button size="sm" variant={pathOnly ? "secondary" : "outline"} onClick={() => setPathOnly(v => !v)} aria-pressed={pathOnly} title="Highlight the selected experiment's path from its root"><Route />Ancestry</Button>
        <Button size="sm" variant="outline" onClick={() => { const selected = nodes.find(n => n.id === selectedId); if (selected) void flow.fitView({ nodes: [selected], padding: .6, maxZoom: 1, duration: 300 }); }} aria-label="Focus selected experiment"><Crosshair /></Button>
        <Button size="sm" variant="outline" onClick={() => { setCollapsed(new Set()); setLayoutVersion(v => v + 1); }} aria-label="Reset tree layout">Auto layout</Button>
        <Button size="sm" variant="outline" onClick={exportTree} aria-label="Export lineage JSON"><Download /></Button>
        <Button size="sm" variant="outline" onClick={() => { setExpanded(v => !v); window.setTimeout(() => { void flow.fitView({ duration: 250, maxZoom: 1 }); }, 100); }} aria-label={expanded ? "Exit expanded canvas" : "Expand canvas"}><Expand /></Button>
      </div>
    </div>
    <div className="lineage-root-scope"><strong>Showing {displayedRoots.length} of {roots.length} workspace roots</strong><span>Click a connection or its parameter label to inspect what changed.</span></div>
    <div ref={viewportRef} tabIndex={-1} className="lineage-graph-viewport">
      <ReactFlow<ExperimentGraphNode> nodes={nodes.map(n => { const current = graphNodes.find(g => g.id === n.id); return current ? { ...n, data: current.data, selected: current.selected } : n; })} edges={graphEdges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} onEdgeClick={(_, edge) => { edgeTrigger.current = null; setTransition({ parentId: edge.source, childId: edge.target }); }} onNodesChange={onNodesChange} fitView minZoom={.15} maxZoom={Math.min(1.6, (canvasSize.width - 24) / 268, (canvasSize.height - 48) / 244)} nodeExtent={worldExtent} translateExtent={worldExtent} autoPanOnNodeDrag={false} onMoveEnd={constrainViewport} nodesConnectable={false} edgesReconnectable={false} deleteKeyCode={null} panOnScroll zoomOnDoubleClick={false} onNodeClick={(_, n) => onSelect(n.id)} aria-label="Interactive experiment tree" >
        <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="hsl(var(--muted-foreground) / .22)" />
        <Controls position="top-left" showInteractive={false} />
        <MiniMap style={{ width: canvasSize.width < 480 ? 105 : 160, height: canvasSize.width < 480 ? 76 : 110 }} maskStrokeColor="hsl(var(--primary))" maskStrokeWidth={2} pannable zoomable nodeColor={n => n.selected ? "hsl(var(--primary))" : "hsl(var(--muted-foreground) / .5)"} maskColor="hsl(var(--background) / .75)" />
      </ReactFlow>
      {!graphNodes.length && <div className="lineage-graph-empty">No experiments match “{query}”. Try another search.</div>}
    </div>
    <footer className="lineage-graph-footer"><span><i /> Branch <i className="is-ablation" /> Ablation</span><span>Drag to arrange · Scroll to pan · Pinch or Ctrl + scroll to zoom</span><span>{activeCount} active {activeCount === 1 ? "family" : "families"}</span></footer>
    {transitionParent && transitionChild && <LineageTransitionDialog parent={transitionParent} child={transitionChild} study={tree.studies.find(s => s.id === transitionChild.ablation_study_id)} onClose={() => setTransition(null)} onInspectChild={() => { onSelect(transitionChild.id); setTransition(null); }} restoreFocus={() => { if (edgeTrigger.current?.isConnected) edgeTrigger.current.focus(); else viewportRef.current?.focus(); }} />}
  </section>;
}
export default function ExperimentLineageGraph(props: Props) { return <ReactFlowProvider><Graph {...props} /></ReactFlowProvider>; }
