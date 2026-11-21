import { useEffect, useMemo, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import {
  Activity, AlertTriangle, ArrowLeft, ArrowRight, Boxes, CircleAlert, Copy, Film, Gauge, GitBranch,
  GitFork, Network, RefreshCw, Ruler, Sparkles, Target, Timer,
} from "lucide-react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useDocumentTitle } from "@/hooks/use-document-title";
import { MetricTile, PageHeader, SectionCard, StatusBadge, type StudioStatus } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { backendAsset } from "@/lib/backend";
import { formatChangePath, formatValue, getLineageNode, type LineageNode, type LineageStatus } from "./experiment-lineage-data";
import { listProjects, type ResearchProject } from "./project-data";
import "./research-catalog.css";

type NodeSummary = {
  id: string;
  name: string;
  relation?: string | null;
  status: LineageStatus;
  evaluation?: LineageNode["evaluation"];
  forge_score?: number | null;
};

type RewardTerm = { name: string; expression: string; weight: number; intent?: string };

type ForgeCandidate = {
  id: string;
  label: string;
  generation: number;
  status: string;
  failure_reason?: string | null;
  score: number | null;
  base_reward_mode: string;
  terms: RewardTerm[];
  promoted_policy_id: string | null;
  evaluation: {
    fitness_mean: number | null;
    fitness_std: number | null;
    env_return_mean: number | null;
    shaped_return_mean: number | null;
    episode_length_mean: number | null;
    termination_rate: number | null;
    seed_count: number | null;
    video_url: string | null;
    keyframe_urls: string[];
    evaluated_at: string | null;
  } | null;
  success_rate: number | null;
  term_share: Record<string, number>;
  train_curve: Array<{ episode: number; fitness?: number; shaped_return?: number; length?: number }>;
  flags: Array<{ code: string; severity: "warn" | "high"; evidence: string }>;
};

type ForgeProvenance = {
  forge_id: string;
  goal: string;
  status: string;
  preset: string;
  role: "root" | "candidate" | "other";
  fitness: { description: string; direction: string; success_threshold: number | null } | null;
  candidate_count: number;
  candidate: ForgeCandidate | null;
};

type ExperimentRecord = LineageNode & {
  ancestor_ids?: string[];
  child_ids?: string[];
  parent?: NodeSummary | null;
  children?: NodeSummary[];
  forge?: ForgeProvenance | null;
};

const STUDIO_STATUS: Record<string, StudioStatus> = {
  draft: "draft", queued: "queued", running: "running", completed: "completed", failed: "failed", stopped: "paused", missing: "offline",
};

function toStudioStatus(status: string | null | undefined): StudioStatus {
  return STUDIO_STATUS[status ?? ""] ?? "draft";
}

function statusLabel(status: string | null | undefined): string | undefined {
  return status === "stopped" ? "Stopped" : status === "missing" ? "Missing" : undefined;
}

function fmt(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Math.abs(value) >= 1000 ? value.toLocaleString(undefined, { maximumFractionDigits: 0 }) : value.toFixed(digits);
}

function fmtDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function humanize(value: string): string {
  return value.replace(/_/g, " ");
}

function sentence(value: string): string {
  const text = humanize(value).replace(/\bvlm\b/gi, "VLM");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function relationLabel(node: ExperimentRecord): string {
  if (node.forge?.role === "candidate") return `Reward Forge candidate · generation ${(node.forge.candidate?.generation ?? 0) + 1}`;
  if (node.forge?.role === "root") return "Reward Forge run";
  if (node.legacy) return "Imported run";
  return node.relation === "root" ? "Root experiment" : node.relation === "fork" ? "Branch" : "Ablation variant";
}

function SummaryRow({ item, current = false }: { item: NodeSummary; current?: boolean }) {
  const score = item.forge_score ?? item.evaluation?.estimate ?? null;
  const body = <>
    <span className="min-w-0 flex-1">
      <span className="block truncate text-sm font-medium text-foreground" title={item.name}>{item.name}</span>
      <span className="mt-0.5 block truncate font-mono text-[11px] text-muted-foreground" title={item.id}>{item.id}</span>
    </span>
    <span className="flex shrink-0 flex-col items-end gap-1">
      <StatusBadge status={toStudioStatus(item.status)} label={statusLabel(item.status)} />
      {score !== null ? <span className="font-mono text-[11px] text-muted-foreground">{item.forge_score != null ? "fitness" : "score"} {fmt(score)}</span> : null}
    </span>
  </>;
  if (current) return <div aria-current="page" className="flex items-center gap-3 rounded-lg border border-primary/40 bg-primary/5 px-3 py-2.5">{body}</div>;
  return <Link to={`/experiments/${item.id}`} className="flex items-center gap-3 rounded-lg border border-border px-3 py-2.5 transition-colors hover:border-primary/40 hover:bg-muted/40">{body}</Link>;
}

function DetailRow({ label, children }: { label: string; children: React.ReactNode }) {
  return <div className="flex flex-col gap-0.5 border-b border-border/60 py-2.5 last:border-0 sm:flex-row sm:items-baseline sm:justify-between sm:gap-4">
    <dt className="shrink-0 text-xs text-muted-foreground">{label}</dt>
    <dd className="min-w-0 break-all font-mono text-xs text-foreground sm:text-right">{children}</dd>
  </div>;
}

function TrainingCurve({ points, threshold }: { points: ForgeCandidate["train_curve"]; threshold: number | null }) {
  const data = points.filter((point) => typeof point.fitness === "number");
  if (data.length < 2) return <p className="text-sm text-muted-foreground">Not enough training episodes were recorded to draw a curve.</p>;
  return <div className="h-56 w-full" role="img" aria-label={`Training fitness over ${data.length} sampled episodes`}>
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: -8 }}>
        <CartesianGrid stroke="hsl(var(--border))" strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="episode" tick={{ fontSize: 11, fill: "hsl(var(--muted-foreground))" }} tickLine={false} axisLine={{ stroke: "hsl(var(--border))" }} />
        <YAxis tick={{ fontSize: 11, fill: "hsl(var(--muted-foreground))" }} tickLine={false} axisLine={false} width={44} />
        <Tooltip
          contentStyle={{ background: "hsl(var(--popover))", border: "1px solid hsl(var(--border))", borderRadius: 8, fontSize: 12, color: "hsl(var(--popover-foreground))" }}
          labelFormatter={(episode) => `Episode ${episode}`}
          formatter={(value: number) => [fmt(value, 3), "Fitness"]}
        />
        {threshold !== null ? <ReferenceLine y={threshold} stroke="hsl(var(--muted-foreground))" strokeDasharray="4 4" label={{ value: `goal ${threshold}`, position: "insideTopRight", fontSize: 10, fill: "hsl(var(--muted-foreground))" }} /> : null}
        <Line type="monotone" dataKey="fitness" stroke="hsl(var(--primary))" strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  </div>;
}

function RewardTerms({ terms, share }: { terms: RewardTerm[]; share: Record<string, number> }) {
  return <div className="space-y-2.5">
    {terms.map((term) => {
      const portion = share[term.name];
      return <div key={term.name} className="rounded-lg border border-border p-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="font-mono text-sm font-semibold text-foreground">{term.name}</span>
          <span className="font-mono text-xs text-muted-foreground">weight {term.weight}</span>
        </div>
        {term.intent ? <p className="mt-1 text-sm text-muted-foreground">{term.intent}</p> : null}
        <code className="mt-2 block overflow-x-auto whitespace-pre rounded-md bg-muted/50 px-2.5 py-1.5 font-mono text-[11px] text-foreground">{term.expression}</code>
        {typeof portion === "number" ? <div className="mt-2.5 flex items-center gap-2.5">
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted" aria-hidden="true"><div className="h-full rounded-full bg-primary" style={{ width: `${Math.min(100, Math.max(0, portion * 100))}%` }} /></div>
          <span className="w-28 shrink-0 text-right text-[11px] text-muted-foreground">{(portion * 100).toFixed(1)}% of reward</span>
        </div> : null}
      </div>;
    })}
  </div>;
}

function ConfigChanges({ node }: { node: ExperimentRecord }) {
  if (!node.change_set.length) {
    return <p className="text-sm text-muted-foreground">{node.relation === "root" ? "This is the control configuration. Branches record what they change relative to it." : "No configuration changes were recorded."}</p>;
  }
  return <div className="space-y-2">
    {node.change_set.map((change) => {
      const complex = typeof change.before === "object" && change.before !== null || typeof change.after === "object" && change.after !== null;
      return <div key={change.path} className="rounded-lg border border-border p-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-sm font-medium capitalize text-foreground">{formatChangePath(change.path)}</span>
          <code className="font-mono text-[0.6875rem] text-muted-foreground">{change.path}</code>
        </div>
        {complex ? <details className="mt-1.5 text-xs text-muted-foreground"><summary className="cursor-pointer select-none">Structured value changed — show</summary><pre className="mt-2 max-h-64 overflow-auto rounded-md bg-muted/50 p-2 font-mono text-[11px] text-foreground">{JSON.stringify({ before: change.before, after: change.after }, null, 2)}</pre></details>
          : <p className="mt-1 font-mono text-sm text-foreground"><span className="text-muted-foreground">{formatValue(change.before)}</span> → {formatValue(change.after)}</p>}
      </div>;
    })}
  </div>;
}

export default function ExperimentDetail() {
  const { nodeId } = useParams<{ nodeId: string }>();
  const location = useLocation();
  const assignmentError = (location.state as { assignmentError?: string } | null)?.assignmentError;
  const [node, setNode] = useState<ExperimentRecord | null>(null);
  const [projects, setProjects] = useState<ResearchProject[]>([]);
  const [state, setState] = useState<"loading" | "ready" | "missing" | "offline">("loading");
  const [reloadKey, setReloadKey] = useState(0);
  const [copied, setCopied] = useState(false);
  useDocumentTitle(node?.name ?? "Experiment");

  useEffect(() => {
    if (!nodeId) { setState("missing"); return; }
    const controller = new AbortController();
    setState("loading");
    Promise.all([getLineageNode(nodeId, controller.signal), listProjects(controller.signal).catch(() => [] as ResearchProject[])])
      .then(([item, savedProjects]) => { setNode(item as ExperimentRecord); setProjects(savedProjects); setState("ready"); })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setState(error instanceof Error && /not found|404/i.test(error.message) ? "missing" : "offline");
      });
    return () => controller.abort();
  }, [nodeId, reloadKey]);

  const project = projects.find((item) => item.root_ids.includes(node?.root_id ?? ""));
  const forge = node?.forge ?? null;
  const candidate = forge?.candidate ?? null;
  const evaluation = candidate?.evaluation ?? null;
  const threshold = forge?.fitness?.success_threshold ?? null;
  const configJson = useMemo(() => (node ? JSON.stringify(node.config_snapshot, null, 2) : ""), [node]);
  const children = node?.children ?? (node?.child_ids ?? []).map((id) => ({ id, name: id, status: "draft" as LineageStatus }));

  const copyConfig = () => {
    navigator.clipboard?.writeText(configJson).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); }).catch(() => undefined);
  };

  return <div className="studio-page research-catalog">
    <Link className="catalog-back" to="/experiments"><ArrowLeft />All experiments</Link>
    {state === "loading" ? <div className="catalog-state" role="status"><RefreshCw className="size-4 animate-spin" />Loading experiment…</div> : null}
    {state === "missing" ? <div className="catalog-empty"><CircleAlert /><h1 className="text-lg font-semibold text-foreground">Experiment not found</h1><p>This experiment may have been removed, or its link is incorrect.</p><Button asChild><Link to="/experiments">Back to experiments</Link></Button></div> : null}
    {state === "offline" ? <div className="catalog-state catalog-state--error" role="alert"><CircleAlert /><div><strong>Experiment unavailable</strong><p>The backend did not respond. Reconnect it to inspect this experiment.</p></div><Button variant="outline" size="sm" onClick={() => setReloadKey((key) => key + 1)}><RefreshCw />Retry</Button></div> : null}
    {state === "ready" && node ? <div className="space-y-5">
      {assignmentError ? <div className="catalog-state catalog-state--error" role="alert"><CircleAlert /><div><strong>Draft saved, but project assignment failed</strong><p>{assignmentError}</p></div></div> : null}

      <PageHeader
        eyebrow={relationLabel(node)}
        title={node.name}
        description={forge?.role === "root" && node.hypothesis === forge.goal ? `Reward Forge search over ${forge.candidate_count} reward candidate${forge.candidate_count === 1 ? "" : "s"} for “${forge.goal}” (${forge.preset} preset).` : node.hypothesis}
        meta={<>
          <StatusBadge status={toStudioStatus(node.status)} label={statusLabel(node.status)} />
          <span className="catalog-pill">{node.environment_id}</span>
          <span className="catalog-pill">{node.algorithm_id}</span>
          <span className="catalog-pill">{project ? `Project · ${project.name}` : "No project"}</span>
          <span className="text-xs text-muted-foreground">Created {fmtDate(node.created_at)}</span>
        </>}
        actions={<>
          <Button asChild variant="outline"><Link to={`/experiments/lineage?node=${node.id}`}><Network />View lineage</Link></Button>
          {forge ? null : <Button asChild><Link to={`/experiments/lineage?node=${node.id}&action=branch`}><GitBranch />Branch</Link></Button>}
        </>}
      />

      {forge ? <section aria-label="Provenance" className="flex flex-col gap-3 rounded-xl border border-primary/30 bg-primary/5 p-4 sm:flex-row sm:items-center">
        <div className="grid size-9 shrink-0 place-items-center rounded-lg bg-primary/10 text-primary"><Sparkles className="size-4" /></div>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium text-foreground">{forge.role === "root" ? "Created by a Reward Forge run" : "Reward designed and trained by Reward Forge"}</p>
          <p className="mt-0.5 text-sm text-muted-foreground">Goal: “{forge.goal}” · run {forge.status} · {forge.candidate_count} candidate{forge.candidate_count === 1 ? "" : "s"}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button asChild variant="outline" size="sm"><Link to={`/forge/${forge.forge_id}`}>Open forge run<ArrowRight /></Link></Button>
          {candidate?.promoted_policy_id ? <Button asChild size="sm"><Link to={`/policies/${candidate.promoted_policy_id}`}>Open promoted policy<ArrowRight /></Link></Button> : null}
        </div>
      </section> : null}

      {candidate ? <section aria-label="Evaluation metrics" className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricTile icon={Target} tone={evaluation?.fitness_mean != null && threshold !== null ? (evaluation.fitness_mean >= threshold ? "success" : "warning") : "primary"} label="Goal fitness (mean)"
          value={evaluation?.fitness_mean != null ? <>{fmt(evaluation.fitness_mean)}{evaluation.fitness_std != null ? <span className="ml-1 text-sm font-normal text-muted-foreground">± {fmt(evaluation.fitness_std)}</span> : null}</> : "—"}
          detail={threshold !== null ? `Success threshold ${threshold}` : undefined} />
        <MetricTile icon={Gauge} tone="info" label="Success rate" value={candidate.success_rate != null ? `${Math.round(candidate.success_rate * 100)}%` : "—"} detail={evaluation?.seed_count ? `${evaluation.seed_count} evaluation seeds` : undefined} />
        <MetricTile icon={Activity} label="Native env return" value={fmt(evaluation?.env_return_mean, 1)} detail={evaluation?.shaped_return_mean != null ? `Shaped return ${fmt(evaluation.shaped_return_mean, 1)}` : undefined} />
        <MetricTile icon={Timer} label="Episode length" value={fmt(evaluation?.episode_length_mean, 0)} detail={evaluation?.termination_rate != null ? `${Math.round(evaluation.termination_rate * 100)}% terminated early` : undefined} />
      </section> : node.evaluation ? <section aria-label="Evaluation metrics" className="grid gap-3 sm:grid-cols-3">
        <MetricTile icon={Target} tone="primary" label={sentence(node.evaluation.primary_metric)} value={fmt(node.evaluation.estimate, 1)} />
        <MetricTile icon={Ruler} tone={node.evaluation.gate_decision === "passed" ? "success" : node.evaluation.gate_decision === "failed" ? "danger" : "neutral"} label="Gate decision" value={<span className="capitalize">{humanize(node.evaluation.gate_decision)}</span>} />
        <MetricTile icon={Boxes} label="Evaluation seeds" value={node.evaluation.seed_count ?? "—"} />
      </section> : null}

      {candidate?.failure_reason ? <div className="catalog-state catalog-state--error" role="alert"><CircleAlert /><div><strong>Candidate failed</strong><p>{candidate.failure_reason}</p></div></div> : null}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-5">
          {candidate ? <>
            {evaluation?.video_url ? <SectionCard title="Evaluation rollout" description="Recorded from the trained policy during forge evaluation.">
              <video className="aspect-video w-full rounded-lg bg-black" src={backendAsset(evaluation.video_url)} controls muted playsInline preload="metadata" />
              {evaluation.keyframe_urls.length ? <div className="mt-3 grid grid-cols-3 gap-2 sm:grid-cols-6">
                {evaluation.keyframe_urls.map((url, index) => <img key={url} src={backendAsset(url)} alt={`Keyframe ${index + 1}`} loading="lazy" className="aspect-video w-full rounded-md border border-border object-cover" />)}
              </div> : null}
            </SectionCard> : <SectionCard title="Evaluation rollout"><div className="flex items-center gap-3 text-sm text-muted-foreground"><Film className="size-4" />No rollout video was recorded for this candidate.</div></SectionCard>}

            <SectionCard title="Training curve" description={forge?.fitness?.description ? `Fitness: ${forge.fitness.description}` : "Goal fitness per sampled training episode."}>
              <TrainingCurve points={candidate.train_curve} threshold={threshold} />
            </SectionCard>

            <SectionCard title="Reward design" description={`${candidate.terms.length} term${candidate.terms.length === 1 ? "" : "s"} · ${candidate.base_reward_mode === "replace" ? "replaces" : "adds to"} the native reward`}>
              <RewardTerms terms={candidate.terms} share={candidate.term_share} />
            </SectionCard>

            {candidate.flags.length ? <SectionCard title="Diagnostics flags" description="Raised automatically during evaluation.">
              <ul className="space-y-2.5">
                {candidate.flags.map((flag) => <li key={flag.code} className={`flex gap-3 rounded-lg border p-3 ${flag.severity === "high" ? "border-destructive/30 bg-destructive/5" : "border-warning/30 bg-warning/5"}`}>
                  <AlertTriangle className={`mt-0.5 size-4 shrink-0 ${flag.severity === "high" ? "text-destructive" : "text-warning"}`} aria-hidden="true" />
                  <div className="min-w-0"><p className="text-sm font-medium text-foreground">{sentence(flag.code)} <span className="ml-1 text-[11px] font-normal uppercase tracking-wide text-muted-foreground">{flag.severity === "high" ? "high" : "warning"}</span></p><p className="mt-0.5 text-sm text-muted-foreground">{flag.evidence}</p></div>
                </li>)}
              </ul>
            </SectionCard> : null}
          </> : forge?.role === "root" ? <SectionCard title="Success contract" description="Every candidate in this run was trained and judged against this fitness definition.">
            {forge.fitness ? <dl><DetailRow label="Fitness">{forge.fitness.description}</DetailRow><DetailRow label="Direction">{forge.fitness.direction}</DetailRow><DetailRow label="Success threshold">{forge.fitness.success_threshold ?? "—"}</DetailRow><DetailRow label="Preset">{forge.preset}</DetailRow></dl> : <p className="text-sm text-muted-foreground">No fitness contract was saved for this run.</p>}
          </SectionCard> : <>
            <SectionCard title="What changed" description={node.parent ? `Relative to ${node.parent.name}` : undefined}>
              <ConfigChanges node={node} />
            </SectionCard>
            {!node.evaluation ? <SectionCard title="Evaluation"><p className="text-sm text-muted-foreground">{node.status === "draft" ? "This draft is saved. Training has not started, so there is nothing to evaluate yet." : "No evaluation has been recorded for this experiment."}</p></SectionCard> : null}
          </>}

          <SectionCard title="Saved configuration" description="The exact snapshot used for this experiment." action={<Button variant="outline" size="sm" onClick={copyConfig}><Copy />{copied ? "Copied" : "Copy JSON"}</Button>}>
            <details>
              <summary className="cursor-pointer select-none text-sm text-primary">Show configuration ({Object.keys(node.config_snapshot ?? {}).length} top-level keys)</summary>
              <pre className="mt-3 max-h-[480px] overflow-auto rounded-lg border border-border bg-background p-4 font-mono text-[11px] leading-relaxed text-foreground">{configJson}</pre>
            </details>
          </SectionCard>
        </div>

        <aside className="min-w-0 space-y-5">
          <SectionCard title="Lineage" contentClassName="space-y-4 p-4">
            <div>
              <p className="studio-kicker mb-2">Parent</p>
              {node.parent ? <SummaryRow item={node.parent} /> : node.parent_id ? <Link className="text-sm text-primary" to={`/experiments/${node.parent_id}`}>{node.parent_id}</Link> : <p className="text-sm text-muted-foreground">None — this is a root experiment.</p>}
            </div>
            <div>
              <p className="studio-kicker mb-2">This experiment</p>
              <SummaryRow current item={{ id: node.id, name: node.name, status: node.status, evaluation: node.evaluation, forge_score: candidate?.score ?? null }} />
            </div>
            <div>
              <p className="studio-kicker mb-2">Children ({children.length})</p>
              {children.length ? <div className="space-y-2">{children.map((child) => <SummaryRow key={child.id} item={child} />)}</div> : <p className="text-sm text-muted-foreground">No branches yet.</p>}
            </div>
            <Link to={`/experiments/lineage?node=${node.id}`} className="inline-flex items-center gap-1.5 text-xs font-semibold text-primary"><GitFork className="size-3.5" />Open full lineage graph<ArrowRight className="size-3.5" /></Link>
          </SectionCard>

          <SectionCard title="Run record" contentClassName="p-4">
            <dl>
              <DetailRow label="Experiment id">{node.id}</DetailRow>
              <DetailRow label="Config hash">{node.config_hash}</DetailRow>
              <DetailRow label="Root">{node.root_id}</DetailRow>
              {candidate ? <DetailRow label="Forge candidate">{candidate.id}</DetailRow> : null}
              {node.session_id ? <DetailRow label="Training session">{node.session_id}</DetailRow> : null}
              {evaluation?.evaluated_at ? <DetailRow label="Evaluated">{fmtDate(evaluation.evaluated_at)}</DetailRow> : null}
              <DetailRow label="Last updated">{fmtDate(node.updated_at)}</DetailRow>
            </dl>
            <div className="mt-3 flex flex-col gap-2">
              {node.session_id ? <Link className="inline-flex items-center gap-1.5 text-xs font-semibold text-primary" to={`/past-experiments/${node.session_id}`}>Open training session<ArrowRight className="size-3.5" /></Link> : null}
              {node.source_policy_id ? <Link className="inline-flex items-center gap-1.5 text-xs font-semibold text-primary" to={`/policies/${node.source_policy_id}`}>Open source policy<ArrowRight className="size-3.5" /></Link> : null}
              {!node.session_id && !node.source_policy_id && !forge ? <p className="text-xs text-muted-foreground">No training session or policy is linked yet.</p> : null}
            </div>
          </SectionCard>
        </aside>
      </div>
    </div> : null}
  </div>;
}
