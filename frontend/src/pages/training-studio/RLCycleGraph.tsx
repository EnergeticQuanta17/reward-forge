import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { BaseEdge, EdgeLabelRenderer, getSmoothStepPath, Handle, MarkerType, Position, ReactFlow, useNodesState, type Edge, type EdgeProps, type CoordinateExtent, type Node, type NodeProps, type ReactFlowInstance } from "@xyflow/react";
import { ArrowRight, BrainCircuit, ChevronRight, CircleHelp, Gamepad2, Layers, Maximize2, Plus, Minus, Play, RotateCcw, Search, SlidersHorizontal, Sparkles, Target, Trophy, Settings, Waves, X, type LucideIcon } from "lucide-react";
import { LoopEdgeInspector, type EdgeInspection } from "./LoopEdgeInspector";
import { LoopRewardEditor } from "./LoopRewardEditor";
import { useTheme } from "next-themes";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { EnvironmentPluginModal, type PluginInfo } from "@/components/studio/EnvironmentPluginModal";
import { useTrainingState } from "@/context/TrainingContext";
import observationCatalog from "@/config/reward-observation-catalog.json";
import { Area, AreaChart, ResponsiveContainer, Tooltip as ChartTooltip } from "recharts";
import catalog from "@/config/environment-algorithm-compatibility.json";
import { getAllAlgorithms, getHyperparameters, validateHyperparameter, type AlgorithmId } from "@/utils/algorithmConfig";
import type { StudioPhase } from "./studio-state";
import "@xyflow/react/dist/style.css";
import "./rl-cycle-graph.css";

type Part = "policy" | "environment" | "observation" | "reward" | "learner" | "hyperparameters";
type CycleData = { title: string; eyebrow: string; value: string; detail: string; icon: LucideIcon; tone: string; active: boolean; configure: () => void; expanded?: boolean; visual?: string; settings?: () => void; signals?: string[]; rewards?: number[] };
type CycleNode = Node<CycleData, "cycle">;
const parts: Record<Part, { title: string; eyebrow: string; icon: LucideIcon; tone: string; position: { x: number; y: number } }> = {
  policy: { title: "Policy", eyebrow: "01 / DECIDE", icon: BrainCircuit, tone: "violet", position: { x: 80, y: 170 } },
  environment: { title: "Environment", eyebrow: "02 / INTERACT", icon: Gamepad2, tone: "teal", position: { x: 650, y: 170 } },
  observation: { title: "Observation", eyebrow: "03 / PERCEIVE", icon: Waves, tone: "blue", position: { x: 400, y: 380 } },
  reward: { title: "Reward", eyebrow: "04 / MEASURE", icon: Trophy, tone: "amber", position: { x: 650, y: 590 } },
  learner: { title: "Learn", eyebrow: "05 / IMPROVE", icon: Settings, tone: "violet", position: { x: 80, y: 590 } },
  hyperparameters: { title: "Hyperparameters", eyebrow: "CONTROL / TUNE", icon: SlidersHorizontal, tone: "pink", position: { x: 80, y: -100 } },
};
const walkthrough: Array<{ part: Part; title: string; text: string }> = [
  { part: "policy", title: "Policy chooses an action", text: "The policy uses the current observation to choose an action. The arrows illustrate the interaction cycle." },
  { part: "environment", title: "Environment takes a step", text: "The world applies the action and advances its state. Click Environment to change the task and inspect its spaces." },
  { part: "observation", title: "A new observation comes back", text: "The next observation goes back to the policy so it can choose the next action." },
  { part: "reward", title: "Reward measures the outcome", text: "The environment returns a scalar reward. The learner uses it with experience to improve future decisions." },
  { part: "learner", title: "The learner updates the policy", text: "Your chosen algorithm learns from transitions or rollouts. Hyperparameters control how it learns." },
];

const CycleCard = memo(function CycleCard({ data }: NodeProps<CycleNode>) {
  const Icon = data.icon;
  return <div className={`cycle-node cycle-node--${data.tone} ${data.active ? "is-active" : ""} ${data.expanded ? "is-expanded" : ""}`}>
    {([Position.Left, Position.Right, Position.Top, Position.Bottom] as const).map((position) => <span key={position}><Handle type="target" position={position} id={`in-${position}`} /><Handle type="source" position={position} id={`out-${position}`} /></span>)}
    {data.title === "Policy" && <><Handle type="target" position={data.expanded ? Position.Top : Position.Bottom} id="in-perception" style={{ left: "70%" }} /><Handle type="target" position={Position.Bottom} id="in-update" style={{ left: "50%" }} /></>}
    {data.title === "Environment" && <Handle type="source" position={data.expanded ? Position.Left : Position.Bottom} id="out-feedback" style={data.expanded ? { top: "80%" } : { left: "80%" }} />}
    {data.title === "Reward" && <Handle type="target" position={Position.Top} id="in-feedback" style={{ left: "80%" }} />}
    {data.title === "Learn" && <><Handle type="target" position={Position.Top} id="in-reward" style={{ left: "80%" }} /><Handle type="target" position={Position.Top} id="in-transition" style={{ left: "80%" }} /><Handle type="target" position={Position.Right} id="in-experience" style={{ top: "70%" }} /></>}
    {data.title === "Observation" && <><Handle type="source" position={data.expanded ? Position.Right : Position.Top} id="out-perception" style={data.expanded ? { top: "20%" } : { left: "20%" }} /><Handle type="source" position={Position.Left} id="out-experience" style={{ top: "70%" }} /></>}
    <div className="cycle-node__drag"><Icon size={25} /><button type="button" aria-label={`Configure ${data.title}`} onClick={data.configure}>{data.title}</button><ChevronRight size={17} /></div>
    <button type="button" className="cycle-node__body nodrag" onClick={data.configure} tabIndex={-1}><strong>{data.value}</strong>{data.expanded && <small>{data.detail}</small>}</button>
    {data.expanded && data.visual && <div className="loop-node__visual"><img src={data.visual} alt={data.title === "Policy" ? "Illustration of a policy network" : "Illustration of the walker environment"} /><span>Illustration</span></div>}
    {data.expanded && !data.visual && data.title !== "Reward" && <div className="loop-node__visual loop-node__contract">
      {data.title === "Learn" && Boolean(data.rewards?.length) ? <><ResponsiveContainer width="100%" height={100}><AreaChart data={data.rewards?.map((reward, index) => ({ episode: index + 1, reward }))}><ChartTooltip contentStyle={{ background: "#162231", borderColor: "#46526a", fontSize: 11 }} /><Area dataKey="reward" stroke="#7c3aed" fill="#7c3aed" fillOpacity={.12} isAnimationActive={false} /></AreaChart></ResponsiveContainer><small>Recorded episode rewards</small></> : data.title === "Observation" && Boolean(data.signals?.length) ? <div className="loop-signal-list">{data.signals?.slice(0, 5).map((signal) => <div key={signal}><i />{signal}</div>)}</div> : <><Icon size={28} /><span>Collect experience → update policy</span><small>Training metrics appear after your run starts</small></>}
    </div>}
    {data.settings && <button type="button" className="loop-node__settings nodrag" aria-label="Configure Hyperparameters" onClick={(event) => { event.stopPropagation(); data.settings?.(); }}><SlidersHorizontal size={17} />{data.expanded && "Training settings"}</button>}
  </div>;
});
const nodeTypes = { cycle: CycleCard };

// Round orthogonal corners while keeping each flow in its own lane.
function roundedRoute(points: Array<{ x: number; y: number }>) {
  let path = `M ${points[0].x},${points[0].y}`;
  for (let index = 1; index < points.length - 1; index++) {
    const before = points[index - 1], corner = points[index], after = points[index + 1];
    const incoming = Math.hypot(corner.x - before.x, corner.y - before.y);
    const outgoing = Math.hypot(after.x - corner.x, after.y - corner.y);
    const radius = Math.min(16, incoming / 2, outgoing / 2);
    if (!incoming || !outgoing) continue;
    path += ` L ${corner.x + (before.x - corner.x) * radius / incoming},${corner.y + (before.y - corner.y) * radius / incoming}`;
    path += ` Q ${corner.x},${corner.y} ${corner.x + (after.x - corner.x) * radius / outgoing},${corner.y + (after.y - corner.y) * radius / outgoing}`;
  }
  const end = points[points.length - 1];
  return `${path} L ${end.x},${end.y}`;
}
function CycleEdge(props: EdgeProps) {
  const { sourceX, sourceY, targetX, targetY, data } = props;
  let [path, labelX, labelY] = getSmoothStepPath({ ...props, borderRadius: 16 });
  if (props.id === "perception" && data?.expanded) {
    path = roundedRoute([{ x: sourceX, y: sourceY }, { x: Number(data.railX), y: sourceY }, { x: Number(data.railX), y: Number(data.railY) }, { x: targetX, y: Number(data.railY) }, { x: targetX, y: targetY }]);
    labelX = (Number(data.railX) + targetX) / 2;
    labelY = Number(data.railY);
  } else if (props.id === "feedback" && data?.expanded) {
    path = roundedRoute([{ x: sourceX, y: sourceY }, { x: targetX, y: sourceY }, { x: targetX, y: targetY }]);
    labelX = targetX;
    labelY = (sourceY + targetY) / 2;
  } else if (props.id === "experience" && data?.expanded) {
    labelX = (sourceX + targetX) / 2;
    labelY = (sourceY + targetY) / 2;
  }
  const inspect = data?.inspect as ((id: string, x: number, y: number, pinned: boolean) => void) | undefined;
  return <><BaseEdge {...props} label={undefined} path={path} labelX={labelX} labelY={labelY} interactionWidth={28} />
    {(props.label || data?.inspectLabel) && <EdgeLabelRenderer><button type="button" className="loop-edge-label nodrag nopan" style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`, color: props.style?.stroke, borderColor: props.style?.stroke }} aria-label={`Inspect ${props.label || data?.inspectLabel} data`}
      onClick={event => { event.stopPropagation(); inspect?.(props.id, event.clientX, event.clientY, true); }}
      onFocus={event => { const rect = event.currentTarget.getBoundingClientRect(); inspect?.(props.id, rect.left, rect.bottom, true); }}
      onMouseLeave={() => (data?.leaveInspection as (() => void) | undefined)?.()} onMouseEnter={event => inspect?.(props.id, event.clientX, event.clientY, false)}>{props.label || "ⓘ"}</button></EdgeLabelRenderer>}
    </>;

}
const edgeTypes = { cycle: CycleEdge };

function makeNodes(expanded = false, compact = false): CycleNode[] {
  const positions = compact ? { policy: [10, 10], environment: [185, 10], observation: [98, 150], reward: [185, 290], learner: [10, 290] } : expanded
    ? { policy: [20, 20], environment: [490, 20], observation: [490, 450], reward: [295, 290], learner: [20, 450] }
    : { policy: [20, 20], environment: [520, 20], observation: [270, 215], reward: [520, 405], learner: [20, 405] };
  return Object.entries(positions).map(([id, [x, y]]) => ({ id, type: "cycle", position: { x, y }, dragHandle: ".cycle-node__drag", data: { ...parts[id as Part], value: "", detail: "", active: false, configure: () => {} } }));
}

const wire = (id: string, source: Part, target: Part, label: string, color: string, from = "right", to = "left", dashed = false): Edge => ({ id, source, target, sourceHandle: `out-${from}`, targetHandle: `in-${to}`, label, type: "cycle", animated: false, style: { stroke: color, strokeWidth: 2, ...(dashed ? { strokeDasharray: "5 5" } : {}) }, markerEnd: { type: MarkerType.ArrowClosed, color, width: 18, height: 18 }, labelStyle: { fill: color, fontSize: 12, fontWeight: 600 }, labelBgStyle: { fill: "var(--cycle-surface)", fillOpacity: 1, stroke: color, strokeWidth: 1 }, labelBgPadding: [16, 8], labelBgBorderRadius: 18 });
const connections: Edge[] = [
  wire("action", "policy", "environment", "Action", "#7c3aed"),
  wire("next-observation", "environment", "observation", "Observe", "#0284c7", "bottom", "right"),
  wire("perception", "observation", "policy", "Observe", "#0284c7", "left", "bottom"),
  wire("feedback", "environment", "reward", "Reward", "#b77913", "right", "right"),
  wire("experience", "reward", "learner", "Reward", "#b77913", "left", "right"),
  wire("transition", "observation", "learner", "Experience", "#0284c7", "bottom", "top"),
  wire("update", "learner", "policy", "Update", "#7c3aed", "top", "left"),
];

export interface RLCycleGraphProps {
  episodes: number; target: number | null; phase: StudioPhase; connected: boolean;
  hyperparameters: Record<string, number>; rewardName: string | null;
  onEpisodesChange: (value: number) => void; onTargetChange: (value: number | null) => void;
  onParameterChange: (name: string, value: number) => void; onResetParameters: () => void;
  onStart: () => void; onOpenRewards: () => void; onPreview?: () => void; hasModel?: boolean; onRewardApplied?: (id: string, name: string) => void;
}

export function RLCycleGraph(props: RLCycleGraphProps) {
  const { state, selectEnvironment, selectAlgorithm } = useTrainingState();
  const canvasRef = useRef<HTMLDivElement>(null);
  const [inspection, setInspection] = useState<EdgeInspection | null>(null);
  const inspectionRef = useRef<EdgeInspection | null>(null);
  const leaveTimer = useRef<ReturnType<typeof setTimeout>>();
  const keepInspection = useCallback(() => { clearTimeout(leaveTimer.current); }, []);
  const closeInspection = useCallback(() => { clearTimeout(leaveTimer.current); inspectionRef.current = null; setInspection(null); }, []);
  const inspectEdge = useCallback((id: string, x: number, y: number, pinned = false) => {
    clearTimeout(leaveTimer.current);
    if (inspectionRef.current?.pinned && !pinned) return;
    const next = { id, x, y, pinned };
    inspectionRef.current = next;
    setInspection(next);
  }, []);
  const leaveInspection = useCallback(() => {
    if (inspectionRef.current?.pinned) return;
    clearTimeout(leaveTimer.current);
    leaveTimer.current = setTimeout(() => { if (!inspectionRef.current?.pinned) closeInspection(); }, 350);
  }, [closeInspection]);
  useEffect(() => () => clearTimeout(leaveTimer.current), []);

  const [compactCanvas, setCompactCanvas] = useState(false);
  useEffect(() => {
    const element = canvasRef.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setCompactCanvas(entry.contentRect.width < 560));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const [active, setActive] = useState<Part | null>(null);
  const { resolvedTheme } = useTheme();
  const [expanded, setExpanded] = useState(false);
  const [preview, setPreview] = useState(false);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("All");
  const [tour, setTour] = useState(-1);
  const [pluginOpen, setPluginOpen] = useState(false);
  const [plugins, setPlugins] = useState<Record<string, PluginInfo>>(() => {
    try { return JSON.parse(sessionStorage.getItem("rl-cycle-environments") ?? "{}"); } catch { return {}; }
  });
  const [nodes, setNodes, onNodesChange] = useNodesState<CycleNode>(makeNodes());
  const flow = useRef<ReactFlowInstance<CycleNode, Edge> | null>(null);
  const environments = catalog.environments as Record<string, typeof catalog.environments["CartPole-v1"]>;
  const environment = environments[state.selectedEnvironment];
  const plugin = plugins[state.selectedEnvironment];
  const algorithmId = state.selectedAlgorithm as AlgorithmId;
  const algorithms = getAllAlgorithms();
  const parameters = getHyperparameters(algorithmId) ?? {};
  const locked = ["starting", "training", "paused", "reconnecting"].includes(props.phase) || state.isTraining || state.demo.isDemoActive;
  const validation = Object.entries(parameters).flatMap(([key, config]) => {
    const result = validateHyperparameter(algorithmId, key, props.hyperparameters[key] ?? config.default);
    return result.valid ? [] : [`${config.displayName}: ${result.error}`];
  });
  const budgetValid = Number.isInteger(props.episodes) && props.episodes >= 1 && props.episodes <= 10000;
  const targetValid = props.target === null || (Number.isFinite(props.target) && props.target >= 0);
  const compatible = environment ? Boolean(environment.compatibleAlgorithms[algorithmId]?.compatible) : plugin ? plugin.compatible_algorithms.includes(algorithmId) : true;
  const canStart = props.connected && !locked && budgetValid && targetValid && compatible && validation.length === 0;
  const values: Record<Part, [string, string]> = {
    policy: [`${state.selectedAlgorithm} · MLP`, "π(a | o) · choose the next action"],
    environment: [state.selectedEnvironment, environment ? `${environment.category} · ${environment.actionSpace.description}` : "Custom environment · inspect or replace"],
    observation: [environment?.observationSpace ?? plugin?.observation_space ?? "Environment-defined", "The input your policy sees"],
    reward: [props.rewardName ?? "Environment reward", "Feedback for the learning algorithm"],
    learner: [`${state.selectedAlgorithm} update`, algorithms[algorithmId]?.category ?? "Learning from experience"],
    hyperparameters: [`${Object.keys(parameters).length} learning settings`, `α ${props.hyperparameters.learning_rate ?? "—"} · γ ${props.hyperparameters.gamma ?? "—"}`],
  };
  const focus = (part: Part) => { setActive(part); setExpanded(true); setTour(-1); };
  const renderedNodes = nodes.map((node) => ({ ...node, data: { ...node.data, value: values[node.id as Part][0], detail: values[node.id as Part][1], expanded: expanded && !compactCanvas, visual: node.id === "policy" ? "/loop-assets/policy.png" : node.id === "environment" ? state.selectedEnvironment.startsWith("BipedalWalker") ? "/loop-assets/walker.png" : `/environment-previews/${state.selectedEnvironment}_preview.webp` : undefined, active: active === node.id, signals: (observationCatalog as Record<string, { name: string }[]>)[state.selectedEnvironment]?.map((signal) => signal.name), rewards: state.metrics.episodeRewards, settings: node.id === "learner" ? () => focus("hyperparameters") : undefined, configure: () => focus(node.id as Part) } }));
  // Bound the viewport to the current diagram, including its outer feedback rail.
  // When it fits, background dragging stays centered; zoomed views can pan within it.
  const panBounds = useMemo<CoordinateExtent>(() => {
    const detailed = expanded && !compactCanvas;
    const bounds = nodes.map((node) => ({
      x: node.position.x, y: node.position.y,
      width: node.measured?.width ?? (compactCanvas ? 145 : detailed ? node.id === "reward" ? 175 : ["environment", "observation"].includes(node.id) ? 280 : 245 : 240),
      height: node.measured?.height ?? (compactCanvas ? 88 : detailed ? node.id === "reward" ? 110 : node.id === "learner" ? 245 : 220 : 98),
    }));
    return [
      [Math.min(...bounds.map((node) => node.x)) - 50, Math.min(...bounds.map((node) => node.y)) - 50],
      [Math.max(...bounds.map((node) => node.x + node.width)) + 50, Math.max(...bounds.map((node) => node.y + node.height)) + 50],
    ];
  }, [nodes, expanded, compactCanvas]);
  const inspectorOpen = Boolean(active);
  useEffect(() => {
    setNodes(makeNodes(expanded, compactCanvas));
    const timer = setTimeout(() => void flow.current?.fitView({ padding: 0.12, maxZoom: 1, minZoom: 0.65, duration: 250 }), 100);
    return () => clearTimeout(timer);
  }, [expanded, inspectorOpen, compactCanvas, setNodes]);
  const edges = useMemo(() => {
    const detailed = expanded && !compactCanvas;
    const railX = Math.max(...nodes.map((node) => node.position.x + (node.measured?.width ?? (node.id === "environment" || node.id === "observation" ? 280 : 245)))) + 30;
    const railY = Math.min(...nodes.map((node) => node.position.y)) - 30;
    return connections.filter((edge) => expanded || edge.id !== "transition").map((edge) => ({
      ...edge, ariaLabel: `Inspect ${edge.label} data: ${parts[edge.source as Part].title} to ${parts[edge.target as Part].title}`, focusable: true,
      data: { expanded: detailed, railX, railY, inspect: inspectEdge, leaveInspection, inspectLabel: edge.label }, animated: false,
      style: { ...edge.style, opacity: 1 },
      ...(compactCanvas || (detailed && edge.id === "perception") ? { label: undefined } : {}),
      ...(edge.id === "next-observation" ? { sourceHandle: "out-bottom", targetHandle: "in-top" }
        : edge.id === "feedback" ? { sourceHandle: "out-feedback", targetHandle: "in-feedback" }
        : edge.id === "experience" && detailed ? { sourceHandle: "out-bottom", targetHandle: "in-reward" }
        : edge.id === "update" ? { sourceHandle: "out-top", targetHandle: "in-update" }
        : edge.id === "perception" ? { sourceHandle: "out-perception", targetHandle: "in-perception" }
        : edge.id === "transition" ? { sourceHandle: detailed ? "out-experience" : "out-bottom", targetHandle: detailed ? "in-experience" : "in-transition" } : {}),
    }));
  }, [expanded, compactCanvas, nodes, inspectEdge, leaveInspection]);
  const categories = ["All", ...new Set(Object.values(environments).map((env) => env.category))];
  const filtered = Object.entries(environments).filter(([id, env]) => (category === "All" || env.category === category) && `${id} ${env.name} ${env.description}`.toLowerCase().includes(query.toLowerCase()));
  const resetLayout = () => { setNodes(makeNodes(expanded, compactCanvas)); requestAnimationFrame(() => void flow.current?.fitView({ padding: 0.12, minZoom: 0.65, maxZoom: 1, duration: 300 })); };
  const nextStep = () => { const next = (tour + 1) % walkthrough.length; setTour(next); setActive(walkthrough[next].part); setExpanded(true); };

  return <section className={`rl-cycle ${compactCanvas ? "is-compact-canvas" : ""}`} aria-label="RL loop experiment setup">

    <LoopEdgeInspector inspection={inspection} environment={state.selectedEnvironment} sessionId={state.sessionId} onClose={closeInspection} onPin={() => {
      if (!inspectionRef.current) return;
      const next = { ...inspectionRef.current, pinned: !inspectionRef.current.pinned };
      inspectionRef.current = next; setInspection(next);
    }} onEnter={keepInspection} onLeave={leaveInspection} />
    <div className={`cycle-workspace ${active ? "has-inspector" : ""}`}>
      <div className="loop-main"><div className="cycle-heading"><div><span className="cycle-eyebrow">VISUAL SETUP</span><h2>Build the learning loop</h2><p>Choose a component to configure. Hover an arrow to inspect run data.</p></div><div className="loop-tools"><Button onClick={props.onStart} disabled={!canStart}><Play size={14} />Start training</Button><button type="button" onClick={() => { setExpanded(!expanded); if (expanded) setActive(null); }}><Layers size={17} />{expanded ? "Collapse all" : "Expand all"}</button><button type="button" onClick={() => void flow.current?.fitView({ padding: 0.12, maxZoom: 1, minZoom: 0.65, duration: 250 })}><Maximize2 size={17} />Fit view</button><button type="button" aria-label="Zoom in" title="Zoom in" onClick={() => void flow.current?.zoomIn({ duration: 150 })}><Plus size={16} /></button><button type="button" aria-label="Zoom out" title="Zoom out" onClick={() => void flow.current?.zoomOut({ duration: 150 })}><Minus size={16} /></button><button type="button" aria-label="Arrange" title="Reset node positions" onClick={resetLayout}><RotateCcw size={17} /></button></div></div>
      <div className="loop-mobile-parts" aria-label="Choose a loop component">{(["policy", "environment", "observation", "reward", "learner"] as Part[]).map((part) => <button type="button" key={part} onClick={() => focus(part)}>{parts[part].title}</button>)}</div>
      <div className="cycle-canvas" ref={canvasRef} aria-label="Interactive reinforcement learning loop">
        <div className="cycle-flow-surface"><ReactFlow<CycleNode, Edge> onEdgeMouseEnter={(event, edge) => inspectEdge(edge.id, event.clientX, event.clientY)} onEdgeMouseLeave={leaveInspection} onEdgeClick={(event, edge) => inspectEdge(edge.id, event.clientX, event.clientY, true)} style={{ height: "100%" }} nodes={renderedNodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} onNodesChange={(changes) => { onNodesChange(changes); if (changes.some((change) => change.type === "dimensions")) requestAnimationFrame(() => requestAnimationFrame(() => void flow.current?.fitView({ padding: 0.12, minZoom: 0.65, maxZoom: 1, duration: 150 }))); }} onInit={(instance) => { flow.current = instance; }} onNodeClick={(_, node) => focus(node.id as Part)} fitView fitViewOptions={{ padding: 0.12, maxZoom: 1, minZoom: 0.65 }} minZoom={0.65} maxZoom={1.6} translateExtent={panBounds} proOptions={{ hideAttribution: true }} nodesConnectable={false} edgesReconnectable={false} deleteKeyCode={null} colorMode={resolvedTheme === "dark" ? "dark" : "light"} zoomOnScroll={false} zoomOnPinch={false} zoomOnDoubleClick={false} panOnScroll={false} preventScrolling={false} ariaLabelConfig={{ "node.a11yDescription.default": "Select a component to configure it. Drag its header to reposition." }}>

        </ReactFlow></div>
        <div className="cycle-canvas__footer"><button type="button" aria-label="Next cycle step" onClick={nextStep}><CircleHelp size={15} />Explore cycle</button><span>{props.connected ? "Backend connected" : "Backend offline"}</span></div>
      </div></div>
      {active && <aside className="cycle-inspector" aria-label={`${parts[active].title} inspector`}>
        <div className="cycle-inspector__heading"><span className={`cycle-inspector__icon cycle-node--${parts[active].tone}`}>{(() => { const Icon = parts[active].icon; return <Icon size={23} />; })()}</span><div><span>{parts[active].title.toUpperCase()}</span><h3>{active === "environment" ? "Choose your world" : active === "reward" ? "Shape the reward" : active === "hyperparameters" ? "Training settings" : parts[active].title}</h3></div><button type="button" aria-label="Close inspector" onClick={() => setActive(null)}><X size={20} /></button></div>
        {locked && <p className="cycle-notice">Settings are locked during a run or rollout. Stop it before changing the experiment.</p>}
        <div className="cycle-inspector__content">
          {(active === "learner" || active === "hyperparameters") && <div className="cycle-run-bar"><div><span className="cycle-eyebrow">NEXT TRAINING RUN</span><strong>{state.selectedEnvironment} <ArrowRight size={14} /> {state.selectedAlgorithm}</strong></div><div className="cycle-run-field"><Label htmlFor="cycle-episodes">Episode budget</Label><Input id="cycle-episodes" type="number" min={1} max={10000} disabled={locked} value={Number.isFinite(props.episodes) ? props.episodes : ""} aria-invalid={!budgetValid} onChange={(event) => props.onEpisodesChange(event.target.value === "" ? NaN : Number(event.target.value))} /></div><div className="cycle-run-field"><Label htmlFor="cycle-target">Success target (optional)</Label><Input id="cycle-target" type="number" min={0} disabled={locked} placeholder="Not set" value={props.target === null || !Number.isFinite(props.target) ? "" : props.target} aria-invalid={!targetValid} onChange={(event) => props.onTargetChange(event.target.value === "" ? null : Number(event.target.value))} /></div></div>}

          {active === "environment" && <>
            <div className="cycle-env-preview"><img src={`/environment-previews/${state.selectedEnvironment}_preview.webp`} alt={`${state.selectedEnvironment} environment preview`} onError={(event) => { event.currentTarget.style.display = "none"; }} key={state.selectedEnvironment} /><Gamepad2 className="cycle-env-preview__fallback" size={40} /><span>{state.selectedEnvironment}</span></div>
            <div aria-label="Environment details" className="cycle-details"><p>{environment?.description ?? plugin?.description ?? "A custom environment is selected. Open the editor to inspect its implementation."}</p><dl><div><dt>Action space</dt><dd>{environment?.actionSpace.description ?? plugin?.action_space ?? "Custom"}</dd></div><div><dt>Observations</dt><dd>{environment?.observationSpace ?? plugin?.observation_space ?? "Custom"}</dd></div><div><dt>Episode limit</dt><dd>{environment ? `${environment.maxEpisodeSteps} steps` : plugin ? `${plugin.max_episode_steps} steps` : "Custom"}</dd></div></dl>{environment && <a href={environment.documentationUrl} target="_blank" rel="noreferrer">Environment documentation <ArrowRight size={13} /></a>}</div>
            <Label htmlFor="cycle-env-search">Switch environment</Label><div className="cycle-search"><Search size={15} /><Input id="cycle-env-search" aria-label="Search environments" placeholder="Search worlds…" value={query} onChange={(event) => setQuery(event.target.value)} /></div>
            <label className="cycle-filter">Category<select aria-label="Environment category" value={category} onChange={(event) => setCategory(event.target.value)}>{categories.map((item) => <option key={item}>{item}</option>)}</select></label>
            <div className="cycle-options" aria-label="Environment choices">{filtered.map(([id, env]) => <button key={id} type="button" disabled={locked} aria-label={`Select ${id}`} aria-pressed={state.selectedEnvironment === id} onClick={() => selectEnvironment(id)}><span><strong>{env.name}</strong><small>{env.actionSpace.type} · {env.difficulty}</small></span><span>{id === state.selectedEnvironment ? "Selected" : "Choose"}</span></button>)}{filtered.length === 0 && <p>No environments match. Try another search or category.</p>}</div>
            <Button variant="outline" disabled={locked} onClick={() => setPluginOpen(true)} className="w-full"><Sparkles size={15} /> Create custom environment</Button><p className="cycle-help">Use Paste & Play to edit the world's dynamics, reward, and episode limit, then validate and load it into this graph.</p>
          </>}
          {(active === "policy" || active === "learner") && <><p className="cycle-help">The policy chooses actions; the learning algorithm trains it. Choose a compatible learner for this world's action space.</p><div className="cycle-options">{Object.entries(algorithms).map(([id, algorithm]) => { const compatibility = environment?.compatibleAlgorithms[id as AlgorithmId]; const supported = environment ? Boolean(compatibility?.compatible) : plugin ? plugin.compatible_algorithms.includes(id) : true; return <button key={id} type="button" aria-label={`Select ${id}`} aria-pressed={state.selectedAlgorithm === id} disabled={locked || !supported} title={compatibility?.reason} onClick={() => selectAlgorithm(id)}><span><strong>{id} · {algorithm.name}</strong><small>{supported ? algorithm.category : compatibility?.reason ?? "Incompatible action space"}</small></span><ChevronRight size={15} /></button>; })}</div><div className="cycle-details"><h4>{algorithms[algorithmId]?.name ?? state.selectedAlgorithm}</h4><p>{algorithms[algorithmId]?.description}</p></div><Button variant="outline" onClick={() => focus("hyperparameters")}><SlidersHorizontal size={15} /> Tune hyperparameters</Button><Button variant="ghost" asChild><Link to="/policies">Browse evaluated policies <ArrowRight size={14} /></Link></Button><p className="cycle-help">New runs train a new policy. Evaluated checkpoints are available in the Policy Library.</p></>}
          {active === "hyperparameters" && <><p className="cycle-help">Tune {state.selectedAlgorithm}. Changes apply to your next run and are shared with Classic mode.</p><div className="cycle-parameter-list">{Object.entries(parameters).map(([key, parameter]) => { const value = props.hyperparameters[key] ?? parameter.default; const valid = validateHyperparameter(algorithmId, key, value).valid; return <div key={`${algorithmId}-${key}`} className="cycle-parameter"><Label htmlFor={`cycle-param-${key}`}>{parameter.label}</Label><Input id={`cycle-param-${key}`} type="number" min={parameter.min} max={parameter.max} step={parameter.step} disabled={locked} aria-invalid={!valid} value={Number.isFinite(value) ? value : ""} onChange={(event) => props.onParameterChange(key, event.target.value === "" ? NaN : Number(event.target.value))} /><p>{parameter.description}</p><small>{parameter.min}–{parameter.max} · default {parameter.default}</small></div>; })}</div><Button variant="outline" disabled={locked} onClick={props.onResetParameters} aria-label="Reset hyperparameters"><RotateCcw size={14} /> Reset to {state.selectedAlgorithm} defaults</Button></>}
          {active === "observation" && <><div className="cycle-signal"><Waves size={32} /><strong>{environment?.observationSpace ?? plugin?.observation_space ?? "Environment-defined"}</strong><span>oₜ → π(a | oₜ)</span></div><p className="cycle-help">The observation is what the policy can perceive, which can differ from the full state of the world.</p><div className="cycle-details"><h4>Input contract</h4><p>{environment?.description}</p><p>Next observation returns after every environment step. Termination or truncation starts a new episode.</p></div><Button variant="outline" onClick={() => focus("environment")}>Inspect environment <ArrowRight size={14} /></Button></>}
          {active === "reward" && <LoopRewardEditor key={state.selectedEnvironment} environment={state.selectedEnvironment} locked={locked} onApplied={props.onRewardApplied} onOpenLibrary={props.onOpenRewards} />}
        </div>
      </aside>}
    </div>
    {tour >= 0 && <div className="cycle-walkthrough" aria-label="Cycle walkthrough"><CircleHelp size={18} /><div><strong>{walkthrough[tour].title}</strong><p>{walkthrough[tour].text}</p></div><button type="button" aria-label="Close walkthrough" onClick={() => setTour(-1)}><X size={17} /></button></div>}
    <div className="loop-rollout"><button type="button" className="loop-rollout__toggle" aria-label="Preview rollout" aria-expanded={preview} onClick={() => setPreview(!preview)}><span className="loop-rollout__play"><Play size={23} /></span><span><strong>Preview rollout</strong>{preview && <small>Watch your agent interact with the environment.</small>}</span><ChevronRight className={preview ? "is-open" : ""} size={21} /></button>{preview && <div className="loop-rollout__content">{props.hasModel ? <Button onClick={props.onPreview} disabled={locked}><Play size={15} />Watch trained policy</Button> : <p>Train a policy to preview its rollout.</p>}</div>}</div>
    {(!budgetValid || !targetValid || validation.length > 0 || !compatible) && <div className="cycle-validation" role="alert">{!budgetValid && <p>Enter a whole number from 1 to 10,000 episodes.</p>}{!targetValid && <p>Enter a non-negative reward, or leave the target unset.</p>}{!compatible && <p>Choose an algorithm compatible with this environment.</p>}{validation.map((error) => <p key={error}>{error}</p>)}</div>}
    <EnvironmentPluginModal open={pluginOpen} onOpenChange={setPluginOpen} onLoaded={(loaded) => {
      const next = { ...plugins, [loaded.id]: loaded };
      setPlugins(next);
      try { sessionStorage.setItem("rl-cycle-environments", JSON.stringify(next)); } catch { /* The current inspector still has the metadata. */ }
    }} />
  </section>;
}
