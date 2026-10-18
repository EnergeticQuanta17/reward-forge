import { useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { ArrowLeft, ArrowRight, CircleAlert, GitBranch, Network, RefreshCw } from "lucide-react";
import { PageHeader } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { formatChangePath, formatValue, getLineageNode, type LineageNode } from "./experiment-lineage-data";
import { listProjects, type ResearchProject } from "./project-data";
import "./research-catalog.css";

export default function ExperimentDetail() {
  const { nodeId } = useParams<{ nodeId: string }>();
  const location = useLocation();
  const assignmentError = (location.state as { assignmentError?: string } | null)?.assignmentError;
  const [node, setNode] = useState<LineageNode | null>(null);
  const [projects, setProjects] = useState<ResearchProject[]>([]);
  const [state, setState] = useState<"loading" | "ready" | "missing" | "offline">("loading");

  useEffect(() => {
    if (!nodeId) { setState("missing"); return; }
    const controller = new AbortController();
    setState("loading");
    Promise.all([getLineageNode(nodeId, controller.signal), listProjects(controller.signal)])
      .then(([item, savedProjects]) => { setNode(item); setProjects(savedProjects); setState("ready"); })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setState(error instanceof Error && /not found|404/i.test(error.message) ? "missing" : "offline");
      });
    return () => controller.abort();
  }, [nodeId]);

  const project = projects.find((item) => item.root_ids.includes(node?.root_id ?? ""));

  return <main className="studio-page research-catalog">
    <Link className="catalog-back" to="/experiments"><ArrowLeft />All experiments</Link>
    {state === "loading" ? <div className="catalog-state"><RefreshCw className="animate-spin" />Loading experiment…</div> : null}
    {state === "missing" ? <div className="catalog-empty"><CircleAlert /><h1>Experiment not found</h1><p>This experiment may have been removed, or its link is incorrect.</p><Button asChild><Link to="/experiments">Back to experiments</Link></Button></div> : null}
    {state === "offline" ? <div className="catalog-state catalog-state--error"><CircleAlert /><div><strong>Experiment unavailable</strong><p>Reconnect the backend to inspect its saved configuration and evidence.</p></div></div> : null}
    {state === "ready" && node ? <>
      {assignmentError ? <div className="catalog-state catalog-state--error" role="alert"><CircleAlert /><div><strong>Draft saved, but project assignment failed</strong><p>{assignmentError}</p></div></div> : null}
      <PageHeader eyebrow={`${node.relation === "root" ? "Root experiment" : node.relation === "fork" ? "Branch" : "Ablation variant"} · ${node.status}`} title={node.name} description={node.hypothesis} meta={<><span className="catalog-pill">{node.environment_id}</span><span className="catalog-pill">{node.algorithm_id}</span><span className="catalog-pill">{project?.name ?? "Unassigned"}</span></>} actions={<><Button asChild variant="outline"><Link to={`/experiments/lineage?node=${node.id}`}><Network />View lineage</Link></Button><Button asChild><Link to={`/experiments/lineage?node=${node.id}&action=branch`}><GitBranch />Branch</Link></Button></>} />
      <section className="catalog-summary" aria-label="Experiment provenance"><div><span>Status</span><strong>{node.status}</strong></div><div><span>Evaluation</span><strong>{node.evaluation?.estimate != null ? node.evaluation.estimate.toFixed(1) : "—"}</strong></div><div><span>Configuration</span><strong className="catalog-summary__hash">{node.config_hash}</strong></div><div><span>Root</span><strong className="catalog-summary__hash">{node.root_id}</strong></div></section>
      <div className="catalog-detail-grid"><section className="catalog-detail-panel"><span className="catalog-eyebrow">Scientific intent</span><h2>What changed</h2>{node.change_set.length ? <div className="catalog-changes">{node.change_set.map((change) => <div key={change.path}><span>{formatChangePath(change.path)}</span><strong>{formatValue(change.before)} → {formatValue(change.after)}</strong><code>{change.path}</code></div>)}</div> : <p>This experiment establishes the control configuration for its descendants.</p>}{node.parent_id ? <Link to={`/experiments/${node.parent_id}`}>Open parent experiment <ArrowRight /></Link> : null}</section><section className="catalog-detail-panel"><span className="catalog-eyebrow">Evidence and source</span><h2>Run record</h2><p>{node.evaluation ? `${node.evaluation.primary_metric.replaceAll("_", " ")}: ${node.evaluation.estimate ?? "unavailable"}. Gate: ${node.evaluation.gate_decision}.` : "No evaluation has been recorded for this experiment."}</p>{node.session_id ? <Link to={`/past-experiments/${node.session_id}`}>Open saved run <ArrowRight /></Link> : null}{node.source_policy_id ? <Link to={`/policies/${node.source_policy_id}`}>Open source policy <ArrowRight /></Link> : null}{node.status === "draft" ? <p className="catalog-detail-note">This draft is saved. Training has not started.</p> : null}</section></div>
      <section className="catalog-detail-panel"><span className="catalog-eyebrow">Reproducibility</span><h2>Saved configuration</h2><pre className="catalog-config">{JSON.stringify(node.config_snapshot, null, 2)}</pre></section>
    </> : null}
  </main>;
}
