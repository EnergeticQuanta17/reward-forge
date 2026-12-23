import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleDot,
  Code2,
  Cpu,
  Database,
  FileChartColumn,
  FileText,
  FlaskConical,
  GitBranch,
  Network,
  HardDrive,
  Pause,
  PackageCheck,
  Play,
  RotateCcw,
  Save,
  Search,
  Server,
  ShieldCheck,
  Square,
  Terminal,
  TriangleAlert,
  Wifi,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip as ChartTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Button } from "@/components/ui/button";
import { useToast } from "@/hooks/use-toast";
import { useTrainingState } from "@/context/TrainingContext";
import { useWebSocket } from "@/context/WebSocketContext";
import { cn } from "@/lib/utils";
import {
  compareRows,
  initialRunFleet,
  initialTimeline,
  lifecycleStages,
  rewardSeries,
  validationChecks,
  type LifecycleStage,
  type RunRecord,
  type TimelineEvent,
  type TimelineKind,
} from "./research-workspace-data";
import "./research-workspace.css";
import { formatChangePath, formatValue, getLineageNode, type LineageNode } from "./experiment-lineage-data";

const statusLabel: Record<RunRecord["status"], string> = {
  running: "Running",
  paused: "Paused",
  queued: "Queued",
  failed: "Failed",
  completed: "Completed",
  stopped: "Stopped",
};

const timelineIcon: Record<TimelineKind, typeof CircleDot> = {
  Config: GitBranch,
  Checkpoint: Save,
  Evaluation: ShieldCheck,
  Incident: AlertTriangle,
};

const timelineFilters: Array<"All" | TimelineKind> = ["All", "Config", "Checkpoint", "Evaluation", "Incident"];

const formatMetric = (value: number | null, digits = 1) => value === null ? "—" : value.toFixed(digits);

function StatusPill({ status }: { status: RunRecord["status"] }) {
  return <span className={cn("research-status", `research-status--${status}`)}>{statusLabel[status]}</span>;
}

function ProvenanceItem({ label, value, healthy = false }: { label: string; value: string; healthy?: boolean }) {
  return (
    <div className="research-provenance__item">
      <span>{label}</span>
      <strong>{value}</strong>
      {healthy ? <CheckCircle2 aria-label="Verified" /> : null}
    </div>
  );
}

function StageNavigation({ active, onChange }: { active: LifecycleStage; onChange: (stage: LifecycleStage) => void }) {
  return (
    <nav className="research-stages" aria-label="Experiment lifecycle">
      {lifecycleStages.map((stage, index) => (
        <button
          key={stage.label}
          type="button"
          className={cn("research-stage", active === stage.label && "is-active")}
          onClick={() => onChange(stage.label)}
          aria-label={`${stage.label}: ${stage.description}`}
          aria-current={active === stage.label ? "step" : undefined}
        >
          <span className="research-stage__index">{index + 1}</span>
          <span>
            <strong>{stage.label}</strong>
            <small>{stage.description}</small>
          </span>
        </button>
      ))}
    </nav>
  );
}

function RunFleet({ runs, selectedSeed, onSelect }: { runs: RunRecord[]; selectedSeed: number; onSelect: (seed: number) => void }) {
  const [query, setQuery] = useState("");
  const normalizedQuery = query.trim().toLowerCase();
  const visibleRuns = normalizedQuery
    ? runs.filter((run) => String(run.seed).includes(normalizedQuery) || statusLabel[run.status].toLowerCase().includes(normalizedQuery))
    : runs;

  return (
    <section className="research-panel run-fleet" aria-labelledby="run-fleet-title">
      <div className="research-panel__heading">
        <div>
          <span className="research-eyebrow">5 planned seeds</span>
          <h2 id="run-fleet-title">Run fleet</h2>
        </div>
        <label className="research-search">
          <Search />
          <span className="sr-only">Search runs</span>
          <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search runs" />
        </label>
      </div>
      <div className="research-table-scroll">
        <table className="research-table">
          <thead>
            <tr>
              <th>Seed</th>
              <th>Status</th>
              <th>Progress</th>
              <th>Steps</th>
              <th>Episodes</th>
              <th>Return · mean</th>
              <th>Length · mean</th>
              <th>Loss · TD</th>
              <th>Started</th>
            </tr>
          </thead>
          <tbody>
            {visibleRuns.length === 0 ? (
              <tr>
                <td className="research-table-empty" colSpan={9}>No runs match this search.</td>
              </tr>
            ) : null}
            {visibleRuns.map((run) => (
              <tr key={run.seed} className={selectedSeed === run.seed ? "is-selected" : undefined}>
                <td>
                  <button type="button" className="seed-selector" onClick={() => onSelect(run.seed)} aria-label={`Select seed ${run.seed}`}>
                    {run.seed}
                  </button>
                </td>
                <td><StatusPill status={run.status} /></td>
                <td>
                  {run.progress > 0 ? (
                    <div className="run-progress" aria-label={`${run.progress}% complete`}>
                      <span><i style={{ width: `${run.progress}%` }} /></span>
                      <strong>{run.progress}%</strong>
                    </div>
                  ) : "—"}
                </td>
                <td className="research-mono">{run.steps ? `${run.steps.toLocaleString()} / 100,000` : "0 / 100,000"}</td>
                <td className="research-mono">{run.episodes || "—"}</td>
                <td className="research-mono">{formatMetric(run.meanReturn)}</td>
                <td className="research-mono">{formatMetric(run.meanLength)}</td>
                <td className="research-mono">{run.loss === null ? "—" : run.loss.toExponential(1)}</td>
                <td className="research-mono">{run.started}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="run-legend" aria-label="Run status legend">
        {(["running", "queued", "failed", "completed", "stopped"] as const).map((status) => (
          <span key={status}><i className={`legend-dot legend-dot--${status}`} />{statusLabel[status]}</span>
        ))}
      </div>
    </section>
  );
}

function EnvironmentPreview() {
  return (
    <section className="research-panel environment-panel" aria-labelledby="environment-title">
      <div className="research-panel__heading research-panel__heading--compact">
        <div>
          <span className="research-eyebrow">Live environment</span>
          <h2 id="environment-title">CartPole-v1</h2>
        </div>
        <span className="live-indicator"><i />60 FPS</span>
      </div>
      <div className="environment-preview">
        <img src="/environment-previews/CartPole-v1_preview.webp" alt="CartPole agent balancing the pole during the selected run" />
      </div>
      <div className="environment-controls">
        <Button variant="ghost" size="sm"><RotateCcw /> Reset view</Button>
        <Button variant="ghost" size="sm">Episode 312 <ChevronDown /></Button>
        <Button variant="ghost" size="sm">Human render <ChevronDown /></Button>
      </div>
    </section>
  );
}

function RewardChart() {
  return (
    <section className="research-panel reward-panel" aria-labelledby="reward-title">
      <div className="research-panel__heading research-panel__heading--compact">
        <div>
          <span className="research-eyebrow">Evaluation telemetry</span>
          <h2 id="reward-title">Episode return <small>mean ± 95% CI</small></h2>
        </div>
        <span className="chart-control">Smoothing · 10</span>
      </div>
      <div className="reward-chart" aria-label="Mean episode return chart with confidence interval and pass gate">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={rewardSeries} margin={{ top: 12, right: 14, left: -12, bottom: 0 }}>
            <defs>
              <linearGradient id="confidence-fill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#38bdf8" stopOpacity={0.25} />
                <stop offset="100%" stopColor="#38bdf8" stopOpacity={0.03} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="currentColor" strokeOpacity={0.09} vertical={false} />
            <XAxis dataKey="steps" tickFormatter={(value) => value === 0 ? "0" : `${value / 1000}k`} tickLine={false} axisLine={false} fontSize={11} />
            <YAxis domain={[0, 300]} tickLine={false} axisLine={false} fontSize={11} />
            <ChartTooltip
              contentStyle={{ background: "hsl(var(--popover))", border: "1px solid hsl(var(--border))", borderRadius: 8, fontSize: 12 }}
              labelFormatter={(value) => `${Number(value).toLocaleString()} steps`}
            />
            <ReferenceLine y={195} stroke="#a78bfa" strokeDasharray="5 5" label={{ value: "pass gate 195", fill: "#a78bfa", fontSize: 10, position: "insideTopLeft" }} />
            <Area type="monotone" dataKey="confidence" stroke="none" fill="url(#confidence-fill)" isAnimationActive={false} />
            <Line type="monotone" dataKey="mean" stroke="#38bdf8" strokeWidth={2.2} dot={false} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="metric-strip">
        <div><span>Steps</span><strong>58,240</strong><small>58% of 100k</small></div>
        <div><span>Episodes</span><strong>312</strong><small>current seed</small></div>
        <div><span>Return · mean</span><strong>92.4</strong><small>±17.1 · 95% CI</small></div>
        <div><span>Length · mean</span><strong>92.1</strong><small>−63.1% since incident</small></div>
        <div><span>Loss · TD</span><strong>3.2e−3</strong><small>stable</small></div>
      </div>
    </section>
  );
}

function TelemetryStrip() {
  const metrics = [
    ["Steps / sec", "786"],
    ["TD error · mean", "3.2e−3"],
    ["Q value · mean", "12.8"],
    ["Epsilon", "0.05"],
    ["Replay size", "98,742"],
    ["Grad norm", "1.27"],
  ];

  return (
    <section className="research-panel telemetry-strip" aria-label="Live training telemetry">
      <div className="telemetry-title"><Activity />Telemetry <span>live</span></div>
      {metrics.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}
      <div className="telemetry-device"><i />GPU <strong>62%</strong></div>
    </section>
  );
}

function EventTimeline({ events, filter, onFilter }: { events: TimelineEvent[]; filter: "All" | TimelineKind; onFilter: (filter: "All" | TimelineKind) => void }) {
  const visibleEvents = filter === "All" ? events : events.filter((event) => event.kind === filter);

  return (
    <section className="research-panel event-panel" aria-labelledby="event-title">
      <div className="research-panel__heading">
        <div>
          <span className="research-eyebrow">Cause and effect</span>
          <h2 id="event-title">Event timeline</h2>
        </div>
        <div className="timeline-filters" aria-label="Timeline filters">
          {timelineFilters.map((item) => (
            <button type="button" key={item} className={filter === item ? "is-active" : undefined} onClick={() => onFilter(item)}>{item}</button>
          ))}
        </div>
      </div>
      <div className="timeline-track">
        {visibleEvents.map((event) => {
          const Icon = timelineIcon[event.kind];
          return (
            <article key={event.id} className={`timeline-event timeline-event--${event.kind.toLowerCase()}`}>
              <time>{event.time}</time>
              <span className="timeline-event__marker"><Icon /></span>
              <strong>{event.title}</strong>
              <span>{event.detail}</span>
              <small>{event.meta}</small>
            </article>
          );
        })}
      </div>
    </section>
  );
}

function RunInspector({
  selectedRun,
  onTogglePause,
  onStop,
  onCheckpoint,
  diagnosticOpen,
  onInvestigate,
  connected,
}: {
  selectedRun: RunRecord;
  onTogglePause: () => void;
  onStop: () => void;
  onCheckpoint: () => void;
  diagnosticOpen: boolean;
  onInvestigate: () => void;
  connected: boolean;
}) {
  const paused = selectedRun.status === "paused";
  const canControl = selectedRun.status === "running" || selectedRun.status === "paused";

  return (
    <aside className="research-inspector" aria-label="Selected run inspector">
      <section className="research-panel inspector-card run-control-card">
        <div className="research-panel__heading research-panel__heading--compact">
          <div>
            <span className="research-eyebrow">Selected execution</span>
            <h2>Run control · Seed {selectedRun.seed}</h2>
          </div>
          <span data-testid="selected-run-status"><StatusPill status={selectedRun.status} /></span>
        </div>
        <Button className="w-full" onClick={onTogglePause} disabled={!canControl}>
          {paused ? <Play /> : <Pause />}{paused ? "Resume run" : "Pause run"}
        </Button>
        <div className="run-control-secondary">
          <Button variant="outline" size="sm" onClick={onStop} disabled={!canControl}><Square /> Stop safely</Button>
          <Button variant="outline" size="sm" onClick={onCheckpoint} disabled={!canControl}><Save /> Checkpoint now</Button>
        </div>
        <p>Pause keeps the current optimizer, replay buffer, and environment state available for a clean resume.</p>
      </section>

      <section className="research-panel inspector-card anomaly-card">
        <div className="anomaly-card__title">
          <span><TriangleAlert />Anomaly detected</span>
          <strong>High</strong>
        </div>
        <h3>Reward plateau and episode-length drop</h3>
        <p>Detected after the target-network frequency changed at step 50,000.</p>
        <ul>
          <li>Reward mean down 22.6%</li>
          <li>Episode length down 63.1%</li>
          <li>Training loss continues to fall</li>
        </ul>
        <Button variant="outline" className="anomaly-action" onClick={onInvestigate}>Investigate anomaly <ArrowRight /></Button>
        {diagnosticOpen ? (
          <div className="diagnostic-evidence">
            <h4>Diagnostic evidence</h4>
            <p><strong>C-value distribution shifted</strong> toward overestimated actions immediately after the config change.</p>
            <p className="diagnostic-next">Compare checkpoint 40k against 55k, then fork Seed 2 with the earlier target-update frequency.</p>
          </div>
        ) : (
          <p className="diagnostic-preview"><strong>Suggested diagnostic</strong>C-value distribution shift · inspect Q-value overestimation</p>
        )}
      </section>

      <section className="research-panel inspector-card health-card">
        <div className="research-panel__heading research-panel__heading--compact">
          <div><span className="research-eyebrow">Execution layer</span><h2>Compute and health</h2></div>
          <span className={connected ? "health-state is-online" : "health-state"}>{connected ? "Connected" : "Local mode"}</span>
        </div>
        <div className="health-row"><Cpu /><span>Local machine</span><strong>CPU 18%</strong><small>RAM 42%</small></div>
        <div className="health-row"><HardDrive /><span>GPU · RTX 3090</span><strong>Util 62%</strong><small>Mem 48%</small></div>
        <div className="health-row"><Server /><span>Worker process</span><strong>Running</strong><small>pid 2441</small></div>
        <div className="health-row"><Wifi /><span>Metric stream</span><strong>{connected ? "Live" : "Preview"}</strong><small>120 msg/s</small></div>
      </section>

      <section className="research-panel inspector-card evidence-card">
        <div className="research-panel__heading research-panel__heading--compact">
          <div><span className="research-eyebrow">Scientific result</span><h2>Evidence</h2></div>
          <span className="evidence-update">3 / 5 seeds</span>
        </div>
        <div className="evidence-primary">
          <div><span>Mean episode return · 95% CI</span><strong>92.4 <small>±17.1</small></strong></div>
          <div><span>Pass gate · ≥195</span><strong className="evidence-fail">Not passed</strong></div>
        </div>
        <div className="evidence-outcome">
          <div><span>Coverage</span><strong>60%</strong></div>
          <div><span>Conclusion</span><strong>Inconclusive</strong></div>
        </div>
        <nav className="evidence-links" aria-label="Evidence artifacts">
          <Link to="/past-experiments"><Terminal />Logs</Link>
          <Link to="/past-experiments"><Save />Checkpoints</Link>
          <Link to="/reward-policy"><Code2 />Config</Link>
          <Link to="/explainable-rl"><FileChartColumn />Repro report</Link>
        </nav>
        <p className="success-criterion">Success criterion: mean return ≥ 195 within 100k steps across five seeds.</p>
      </section>
    </aside>
  );
}

function RunStage({
  runs,
  selectedSeed,
  onSelect,
  onTogglePause,
  onStop,
  onCheckpoint,
  timeline,
  filter,
  onFilter,
  diagnosticOpen,
  onInvestigate,
  connected,
}: {
  runs: RunRecord[];
  selectedSeed: number;
  onSelect: (seed: number) => void;
  onTogglePause: () => void;
  onStop: () => void;
  onCheckpoint: () => void;
  timeline: TimelineEvent[];
  filter: "All" | TimelineKind;
  onFilter: (filter: "All" | TimelineKind) => void;
  diagnosticOpen: boolean;
  onInvestigate: () => void;
  connected: boolean;
}) {
  const selectedRun = runs.find((run) => run.seed === selectedSeed) ?? runs[0];

  return (
    <div className="research-run-layout">
      <main className="research-run-main">
        <RunFleet runs={runs} selectedSeed={selectedSeed} onSelect={onSelect} />
        <div className="research-observation-grid">
          <EnvironmentPreview />
          <RewardChart />
        </div>
        <TelemetryStrip />
        <EventTimeline events={timeline} filter={filter} onFilter={onFilter} />
      </main>
      <RunInspector
        selectedRun={selectedRun}
        onTogglePause={onTogglePause}
        onStop={onStop}
        onCheckpoint={onCheckpoint}
        diagnosticOpen={diagnosticOpen}
        onInvestigate={onInvestigate}
        connected={connected}
      />
    </div>
  );
}

function ConfigureStage() {
  const resources = [
    { eyebrow: "Environment", title: "CartPole-v1", detail: "Gymnasium 1.1.0 · discrete actions", to: "/environments", icon: Database },
    { eyebrow: "Algorithm", title: "DQN · vanilla", detail: "Stable-Baselines3 adapter · v0.2.1", to: "/algorithms", icon: FlaskConical },
    { eyebrow: "Reward", title: "Balance duration", detail: "rlstudio-reward · v0.1.0", to: "/reward-policy", icon: Activity },
  ];
  return (
    <section className="stage-workspace" aria-labelledby="configure-title">
      <div className="stage-heading"><span className="research-eyebrow">Stage 1 · Define the experiment</span><h2 id="configure-title">Configure the claim, not just the job</h2><p>Every choice is versioned so the same experiment can be reproduced from UI, config, or code.</p></div>
      <div className="configuration-grid">
        {resources.map(({ eyebrow, title, detail, to, icon: Icon }) => (
          <article className="research-panel configuration-card" key={eyebrow}>
            <Icon />
            <span>{eyebrow}</span>
            <h3>{title}</h3>
            <p>{detail}</p>
            <Button asChild variant="outline" size="sm"><Link to={to}>Review {eyebrow.toLowerCase()} <ArrowRight /></Link></Button>
          </article>
        ))}
      </div>
      <article className="research-panel experiment-contract">
        <div><span>Hypothesis</span><strong>Slower target updates improve stability without reducing sample efficiency.</strong></div>
        <div><span>Independent variable</span><strong>target_update_interval · 10 → 50</strong></div>
        <div><span>Primary metric</span><strong>Mean episode return at 100k steps</strong></div>
        <div><span>Success gate</span><strong>≥195 return across five seeds</strong></div>
      </article>
    </section>
  );
}

function ValidateStage() {
  return (
    <section className="stage-workspace" aria-labelledby="validate-title">
      <div className="stage-heading"><span className="research-eyebrow">Stage 2 · Catch invalid assumptions</span><h2 id="validate-title">Validate before compute</h2><p>Preflight checks protect expensive runs from incompatible spaces, missing lineage, and ambiguous evaluation budgets.</p></div>
      <div className="research-panel validation-list">
        {validationChecks.map((check) => (
          <article key={check.label}><span className="validation-icon"><Check /></span><div><h3>{check.label}</h3><p>{check.detail}</p></div><strong>Passed</strong></article>
        ))}
      </div>
      <div className="validation-summary"><CheckCircle2 /><div><strong>5 checks passed</strong><span>This experiment is ready to enter the local run queue.</span></div><Button onClick={() => undefined}>Queue five seeds</Button></div>
    </section>
  );
}

function EvaluateStage() {
  return (
    <section className="stage-workspace" aria-labelledby="evaluate-title">
      <div className="stage-heading"><span className="research-eyebrow">Stage 4 · Test the success gate</span><h2 id="evaluate-title">Evaluate the evidence</h2><p>A completed process is not automatically a successful experiment. Evidence remains provisional until the planned seed budget is complete.</p></div>
      <div className="evaluation-grid">
        <article className="research-panel evaluation-result">
          <span className="research-eyebrow">Primary endpoint</span>
          <h3>Mean return at 100k steps</h3>
          <strong>92.4 <small>±17.1 · 95% CI</small></strong>
          <div className="gate-meter"><span style={{ width: "47%" }} /></div>
          <p>Current evidence is below the ≥195 pass gate. Two queued seeds still prevent a final conclusion.</p>
        </article>
        <article className="research-panel conclusion-card">
          <span className="research-eyebrow">Gate decision</span>
          <TriangleAlert />
          <h3>Inconclusive</h3>
          <p>Do not promote this configuration. Complete the remaining seeds and investigate the post-50k plateau first.</p>
          <Button variant="outline" onClick={() => undefined}>Open evaluation protocol <FileText /></Button>
        </article>
      </div>
      <article className="research-panel lifecycle-separation">
        <div><span>Lifecycle status</span><strong>3 seeds running · 2 queued</strong><small>What the execution system is doing</small></div>
        <ArrowRight />
        <div><span>Evaluation outcome</span><strong>Gate not passed · inconclusive</strong><small>What the evidence currently supports</small></div>
      </article>
      <article className="research-panel promotion-readiness">
        <div className="promotion-readiness__icon"><PackageCheck /></div>
        <div className="promotion-readiness__copy">
          <span className="research-eyebrow">Policy artifact</span>
          <h3>Promotion readiness</h3>
          <p>A checkpoint becomes reusable only after its declared evidence contract is complete.</p>
        </div>
        <ul className="promotion-readiness__requirements">
          <li><TriangleAlert /><span><strong>Evaluation gate has not passed</strong><small>Current decision: inconclusive</small></span></li>
          <li><TriangleAlert /><span><strong>2 seeds remaining</strong><small>3 of 5 planned seeds complete</small></span></li>
        </ul>
        <div className="promotion-readiness__actions">
          <Button disabled><PackageCheck />Promote to policy</Button>
          <Button asChild variant="outline"><Link to="/policies">Open Policy Library <ArrowRight /></Link></Button>
        </div>
      </article>
    </section>
  );
}

function CompareStage() {
  return (
    <section className="stage-workspace" aria-labelledby="compare-title">
      <div className="stage-heading"><span className="research-eyebrow">Stage 5 · Contrast seeds and variants</span><h2 id="compare-title">Compare seeds and variants</h2><p>Separate repeatable effects from noisy runs before changing the experiment configuration.</p></div>
      <div className="research-panel compare-summary">
        <div><span>Selected variant</span><strong>target_update_interval = 50</strong></div>
        <div><span>Baseline</span><strong>target_update_interval = 10</strong></div>
        <div><span>Current effect</span><strong className="negative-effect">−22.6% mean return</strong></div>
        <div><span>Confidence</span><strong>Low · 3 / 5 seeds</strong></div>
      </div>
      <div className="research-panel research-table-scroll">
        <table className="research-table compare-table">
          <thead><tr><th>Seed</th><th>Steps</th><th>Return · 95% CI</th><th>Plateau</th><th>Evidence state</th></tr></thead>
          <tbody>{compareRows.map((row) => <tr key={row.seed}><td className="research-mono">{row.seed}</td><td>{row.steps}</td><td>{row.return}</td><td>{row.plateau}</td><td>{row.outcome}</td></tr>)}</tbody>
        </table>
      </div>
    </section>
  );
}

export default function ResearchWorkspace() {
  const { state, pauseTraining, resumeTraining } = useTrainingState();
  const { connectionState } = useWebSocket();
  const { toast } = useToast();
  const [searchParams] = useSearchParams();
  const [activeStage, setActiveStage] = useState<LifecycleStage>("Run");
  const [selectedSeed, setSelectedSeed] = useState(2);
  const [runs, setRuns] = useState<RunRecord[]>(initialRunFleet);
  const [timeline, setTimeline] = useState<TimelineEvent[]>(initialTimeline);
  const [timelineFilter, setTimelineFilter] = useState<"All" | TimelineKind>("All");
  const [diagnosticOpen, setDiagnosticOpen] = useState(false);
  const [lineageDraft, setLineageDraft] = useState<(LineageNode & { ancestor_ids?: string[] }) | null>(null);

  const lineageDraftId = searchParams.get("lineageDraft");
  useEffect(() => {
    if (!lineageDraftId) {
      setLineageDraft(null);
      return;
    }
    const controller = new AbortController();
    getLineageNode(lineageDraftId, controller.signal).then(setLineageDraft).catch(() => setLineageDraft(null));
    return () => controller.abort();
  }, [lineageDraftId]);

  const selectedRun = useMemo(() => runs.find((run) => run.seed === selectedSeed) ?? runs[0], [runs, selectedSeed]);

  const handleTogglePause = () => {
    if (selectedRun.status !== "running" && selectedRun.status !== "paused") return;
    const willPause = selectedRun.status !== "paused";
    setRuns((current) => current.map((run) => run.seed === selectedSeed ? { ...run, status: willPause ? "paused" : "running" } : run));
    if (state.isTraining) {
      if (willPause) pauseTraining();
      else resumeTraining();
    }
    toast({ title: willPause ? `Seed ${selectedSeed} paused` : `Seed ${selectedSeed} resumed`, description: willPause ? "Optimizer and environment state are preserved." : "Metric streaming has resumed." });
  };

  const handleStop = () => {
    if (selectedRun.status !== "running" && selectedRun.status !== "paused") return;
    setRuns((current) => current.map((run) => run.seed === selectedSeed ? { ...run, status: "stopped" } : run));
    toast({ title: `Seed ${selectedSeed} stopped safely`, description: "The latest checkpoint and run evidence remain available." });
  };

  const handleCheckpoint = () => {
    const checkpoint: TimelineEvent = {
      id: `checkpoint-${Date.now()}`,
      kind: "Checkpoint",
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      title: "Checkpoint",
      detail: `Seed ${selectedSeed} · Step ${selectedRun.steps.toLocaleString()}`,
      meta: `seed_${selectedSeed}_${selectedRun.steps}.pt`,
    };
    setTimeline((current) => [...current, checkpoint]);
    toast({ title: "Checkpoint recorded", description: checkpoint.meta });
  };

  const canControlSelectedRun = selectedRun.status === "running" || selectedRun.status === "paused";
  const forkPolicyId = searchParams.get("forkPolicy");

  return (
    <div className="research-workspace">
      <header className="experiment-spine">
        <div className="experiment-title-row">
          <div className="experiment-title">
            <div className="experiment-title__line">
              <h1>CartPole target-network ablation</h1>
              <span className="version-chip">v1.2</span>
              <span className="validated-chip"><CheckCircle2 />Validated</span>
              <span className="dirty-state"><i />Dirty</span>
            </div>
            <p><strong>Hypothesis:</strong> Slower target updates improve stability without reducing sample efficiency.</p>
          </div>
          <div className="experiment-actions">
            <Button onClick={handleTogglePause} disabled={!canControlSelectedRun}>{selectedRun.status === "paused" ? <Play /> : <Pause />}{selectedRun.status === "paused" ? "Resume run" : "Pause run"}</Button>
            <Button variant="outline" onClick={handleCheckpoint} disabled={!canControlSelectedRun}><Save />Checkpoint now</Button>
          </div>
        </div>

        {forkPolicyId ? (
          <section className="fork-origin" aria-labelledby="fork-origin-title">
            <span className="fork-origin__icon"><GitBranch /></span>
            <div>
              <span className="research-eyebrow">Lineage attached</span>
              <h2 id="fork-origin-title">Draft fork from policy</h2>
              <p><code>{forkPolicyId}</code> · Evaluation evidence starts fresh for this fork.</p>
            </div>
            <Button asChild variant="outline" size="sm"><Link to={`/policies/${forkPolicyId}`}>Open source policy <ArrowRight /></Link></Button>
          </section>
        ) : null}

        {lineageDraft ? (
          <section className="lineage-origin" aria-labelledby="lineage-origin-title">
            <span className="lineage-origin__icon"><Network /></span>
            <div className="lineage-origin__copy">
              <span className="research-eyebrow">Experiment ancestry attached</span>
              <h2 id="lineage-origin-title">Draft branch from lineage</h2>
              <p>{lineageDraft.hypothesis}</p>
              <div className="lineage-origin__refs"><span>Parent {lineageDraft.parent_id}</span><span>Root {lineageDraft.root_id}</span><code>{lineageDraft.config_hash}</code></div>
            </div>
            <div className="lineage-origin__changes">
              {lineageDraft.change_set.map((change) => <span key={change.path}><small>{formatChangePath(change.path)}</small><strong>{formatValue(change.before)} → {formatValue(change.after)}</strong></span>)}
            </div>
            <Button asChild variant="outline" size="sm"><Link to={`/experiments/lineage?node=${lineageDraft.id}`}>Open in lineage <ArrowRight /></Link></Button>
          </section>
        ) : null}

        <div className="experiment-status-grid">
          <div className="status-definition"><span>Lifecycle status</span><strong><i className="status-dot--live" />{statusLabel[selectedRun.status]}</strong></div>
          <div className="status-definition"><span>Evaluation outcome</span><strong className="status-definition--warning"><TriangleAlert />Gate not passed</strong></div>
          <ProvenanceItem label="Seeds" value="3 / 5 complete" />
          <ProvenanceItem label="Config hash" value="a1b2c3d" />
          <ProvenanceItem label="Git revision" value="a7c9e2d" healthy />
          <ProvenanceItem label="Environment" value={`${state.selectedEnvironment} · Gym 1.1.0`} healthy />
          <ProvenanceItem label="Algorithm" value={`${state.selectedAlgorithm} · v0.2.1`} healthy />
          <ProvenanceItem label="Reward" value="balance-v0.1.0" healthy />
        </div>

        <StageNavigation active={activeStage} onChange={setActiveStage} />
      </header>

      {activeStage === "Configure" ? <ConfigureStage /> : null}
      {activeStage === "Validate" ? <ValidateStage /> : null}
      {activeStage === "Run" ? (
        <RunStage
          runs={runs}
          selectedSeed={selectedSeed}
          onSelect={setSelectedSeed}
          onTogglePause={handleTogglePause}
          onStop={handleStop}
          onCheckpoint={handleCheckpoint}
          timeline={timeline}
          filter={timelineFilter}
          onFilter={setTimelineFilter}
          diagnosticOpen={diagnosticOpen}
          onInvestigate={() => setDiagnosticOpen((open) => !open)}
          connected={connectionState.isConnected}
        />
      ) : null}
      {activeStage === "Evaluate" ? <EvaluateStage /> : null}
      {activeStage === "Compare" ? <CompareStage /> : null}
    </div>
  );
}
