import { StudyEvidence } from "@/components/runs/StudyEvidence";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  Beaker,
  CheckCircle2,
  CircleAlert,
  GitBranch,
  GitCompareArrows,
  Network,
  Plus,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import {
  AblationStudy,
  createAblationStudy,
  createLineageBranch,
  formatChangePath,
  formatValue,
  getLineageTree,
  LineageNode,
  LineageTree,
} from "./experiment-lineage-data";
import ExperimentLineageGraph from "./ExperimentLineageGraph";
import LineageExperimentResults from "./LineageExperimentResults";
import "./experiment-lineage.css";

type LoadState = "loading" | "ready" | "offline";

function relationLabel(node: LineageNode): string {
  if (node.relation === "root") return node.legacy ? "Legacy root" : "Root experiment";
  if (node.relation === "ablation") return "Ablation variant";
  return "Fork";
}

function getTrainingConfig(node: LineageNode) {
  const training = (node.config_snapshot.training ?? {}) as Record<string, unknown>;
  return {
    training,
    hyperparameters: (training.hyperparameters ?? {}) as Record<string, unknown>,
  };
}

function LineageCard({ node, study, selected, compared, compareDisabled, onSelect, onCompare }: {
  node: LineageNode;
  study?: AblationStudy;
  selected: boolean;
  compared: boolean;
  compareDisabled: boolean;
  onSelect: (button: HTMLButtonElement) => void;
  onCompare: (checked: boolean) => void;
}) {
  return (
    <article className={`lineage-node lineage-node--${node.status} ${selected ? "is-selected" : ""}`}>
      <button type="button" className="lineage-node__select" onClick={(event) => onSelect(event.currentTarget)} aria-pressed={selected} aria-label={`Select ${node.name}, ${relationLabel(node)}`}>
        <div className="lineage-node__topline">
          <span className="lineage-node__relation">{node.relation === "ablation" ? <Beaker /> : <GitBranch />}{relationLabel(node)}</span>
          <span className={`lineage-status lineage-status--${node.status}`}>{node.status}</span>
        </div>
        {study ? <span className="lineage-node__study">{study.name}</span> : null}
        <strong>{node.name}</strong>
        <small>{node.environment_id} · {node.algorithm_id}</small>
        <p className="lineage-node__hypothesis">{node.hypothesis}</p>
        <div className="lineage-node__delta" title={node.change_set.map(c => `${c.path}: ${formatValue(c.before)} → ${formatValue(c.after)}`).join("\n")}>{node.change_set.length ? `${formatChangePath(node.change_set[0].path)}: ${formatValue(node.change_set[0].before)} → ${formatValue(node.change_set[0].after)}${node.change_set.length > 1 ? ` +${node.change_set.length - 1}` : ""}` : "Baseline configuration"}</div>
        <div className="lineage-node__result">
          <span>{node.evaluation?.estimate != null ? node.evaluation.estimate.toFixed(1) : "—"}</span>
          <small>{node.evaluation ? node.evaluation.primary_metric.replaceAll("_", " ") : "Not evaluated"}</small>
        </div>
      </button>
      <label className={`lineage-node__compare ${compared ? "is-compared" : ""}`} onClick={event => event.stopPropagation()} title={compareDisabled ? "Remove a selected experiment before adding another (maximum 4)." : "Tick to include this experiment in comparison"}>
        <input type="checkbox" disabled={compareDisabled} checked={compared} onChange={(event) => onCompare(event.target.checked)} aria-label={`Compare ${node.name}`} />
        Compare
        {node.evaluation?.seed_count ? <span>{node.evaluation.seed_count} seeds · {node.evaluation.gate_decision}</span> : <span>No evaluation gate</span>}
      </label>
    </article>
  );
}

function Inspector({ node, study, parent, onBranch, onAblate }: { node: LineageNode; study?: AblationStudy; parent?: LineageNode; onBranch: () => void; onAblate: () => void }) {
  return (
    <aside className="lineage-inspector" aria-label="Selected experiment details">
      <div className="lineage-inspector__heading">
        <span className="policy-eyebrow">Selected experiment</span>
        <h2>{node.name}</h2>
        <span className={`lineage-status lineage-status--${node.status}`}>{node.status}</span>
        <p>{node.hypothesis}</p>
      </div>
      <LineageExperimentResults key={node.id} node={node} />
      <div className="lineage-inspector__identity">
        <span><small>Relationship</small><strong>{relationLabel(node)}</strong></span>
        <span><small>Configuration</small><strong>{node.config_hash}</strong></span>
        <span><small>Runtime</small><strong>{node.environment_id} · {node.algorithm_id}</strong></span>
      </div>
      {node.status === "draft" ? <div className="lineage-draft-note"><CircleAlert />Draft — no compute started</div> : null}
      {parent ? <section className="lineage-inspector__section"><h3>Parent experiment</h3><Link className="lineage-parent-link" to={`/experiments/lineage?node=${encodeURIComponent(parent.id)}`}><GitBranch size={14} />{parent.name}<ArrowRight size={14} /></Link></section> : null}
      {node.evaluation ? <section className="lineage-inspector__section"><h3>Recorded evidence</h3><p className="lineage-evidence-value">{node.evaluation.estimate != null ? node.evaluation.estimate.toFixed(1) : "No estimate"}<small>{node.evaluation.primary_metric.replaceAll("_", " ")}</small></p><p className="lineage-muted">Gate: {node.evaluation.gate_decision} · {node.evaluation.seed_count != null ? `${node.evaluation.seed_count} evaluation seeds` : "Seed count unavailable"}</p></section> : null}
      <section className="lineage-inspector__section">
        <h3>What changed</h3>
        {node.change_set.length ? node.change_set.map((change) => (
          <div className="lineage-change" key={change.path}>
            <span>{formatChangePath(change.path)}</span>
            <strong>{formatValue(change.before)} → {formatValue(change.after)}</strong>
            <code>{change.path}</code>
          </div>
        )) : <p className="lineage-muted">This node establishes the root configuration.</p>}
      </section>
      {study ? (
        <section className="lineage-inspector__section">
          <h3>Ablation controls</h3>
          <p className="lineage-muted">Only <strong>{study.parameter_path}</strong> changes. {study.fixed_controls.join(", ")} remain fixed.</p>
        </section>
      ) : null}
      <div className="lineage-inspector__actions">
        <Button onClick={onBranch}><GitBranch />Branch experiment</Button>
        <Button variant="outline" onClick={onAblate}><Beaker />Create ablation</Button>
        {node.status === "draft" ? <Button asChild variant="outline"><Link to={`/experiments/${node.id}`}>Open draft <ArrowRight /></Link></Button> : null}
        {node.session_id ? <Button asChild variant="ghost"><Link to={`/past-experiments/${node.session_id}`}>Open run <ArrowRight /></Link></Button> : null}
      </div>
    </aside>
  );
}

export default function ExperimentLineage() {
  const [searchParams] = useSearchParams();
  const deepLinkHandled = useRef(false);
  const [tree, setTree] = useState<LineageTree>({ nodes: [], studies: [] });
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const detailsTrigger = useRef<HTMLButtonElement | null>(null);
  const [comparisonOpen, setComparisonOpen] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [branchOpen, setBranchOpen] = useState(false);
  const [branchName, setBranchName] = useState("");
  const [branchHypothesis, setBranchHypothesis] = useState("");
  const [branchLearningRate, setBranchLearningRate] = useState("0.0001");
  const [branchGamma, setBranchGamma] = useState("0.99");
  const [branchSteps, setBranchSteps] = useState("50000");
  const [branchTargetUpdate, setBranchTargetUpdate] = useState("50");
  const [branchError, setBranchError] = useState("");
  const [branchSaving, setBranchSaving] = useState(false);
  const [ablationOpen, setAblationOpen] = useState(false);
  const [ablationName, setAblationName] = useState("Target update ablation");
  const [ablationHypothesis, setAblationHypothesis] = useState("Target update cadence changes stability while all evaluation controls remain fixed.");
  const [ablationPath, setAblationPath] = useState("training.hyperparameters.target_update_interval");
  const [ablationValues, setAblationValues] = useState("10, 100, 200");
  const [ablationError, setAblationError] = useState("");
  const [ablationSaving, setAblationSaving] = useState(false);

  const load = useCallback(() => {
    const controller = new AbortController();
    setLoadState("loading");
    getLineageTree(controller.signal)
      .then((result) => {
        setTree(result);
        const requestedNode = searchParams.get("node");
        const parentIds = new Set(result.nodes.map((node) => node.parent_id).filter(Boolean));
        const firstFamilyRoot = result.nodes.find((node) => !node.parent_id && parentIds.has(node.id));
        setSelectedId((current) => requestedNode && result.nodes.some((node) => node.id === requestedNode) ? requestedNode : current && result.nodes.some((node) => node.id === current) ? current : firstFamilyRoot?.id ?? result.nodes[0]?.id ?? null);
        setLoadState("ready");
      })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setLoadState("offline");
      });
    return controller;
  }, [searchParams]);

  useEffect(() => {
    const controller = load();
    return () => controller.abort();
  }, [load]);

  const byId = useMemo(() => new Map(tree.nodes.map((node) => [node.id, node])), [tree.nodes]);
  const studyById = useMemo(() => new Map(tree.studies.map((study) => [study.id, study])), [tree.studies]);
  const visibleIds = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    if (!normalized) return new Set(tree.nodes.map((node) => node.id));
    const visible = new Set<string>();
    tree.nodes.forEach((node) => {
      if (!`${node.name} ${node.hypothesis} ${node.status} ${node.environment_id} ${node.algorithm_id}`.toLowerCase().includes(normalized)) return;
      let current: LineageNode | undefined = node;
      while (current && !visible.has(current.id)) {
        visible.add(current.id);
        current = current.parent_id ? byId.get(current.parent_id) : undefined;
      }
    });
    return visible;
  }, [byId, query, tree.nodes]);
  const selected = selectedId ? byId.get(selectedId) ?? null : null;
  const compared = compareIds.map((id) => byId.get(id)).filter((node): node is LineageNode => Boolean(node));

  const setCompared = (nodeId: string, checked: boolean) => {
    setCompareIds(current => checked ? current.includes(nodeId) || current.length >= 4 ? current : [...current, nodeId] : current.filter(id => id !== nodeId));
  };

  const renderCard = (node: LineageNode) => <LineageCard
    key={node.id}
    node={node}
    study={node.ablation_study_id ? studyById.get(node.ablation_study_id) : undefined}
    selected={node.id === selectedId}
    compared={compareIds.includes(node.id)}
    compareDisabled={compareIds.length >= 4 && !compareIds.includes(node.id)}
    onSelect={(button) => {
      detailsTrigger.current = button;
      setSelectedId(node.id);
      setDetailsOpen(window.matchMedia("(max-width: 760px)").matches);
    }}
    onCompare={(checked) => setCompared(node.id, checked)}
  />;

  const openBranch = useCallback(() => {
    if (!selected) return;
    setDetailsOpen(false);
    const { training, hyperparameters } = getTrainingConfig(selected);
    setBranchName(`${selected.name} branch`);
    setBranchHypothesis(`Changing one control from ${selected.name} should improve the declared evaluation outcome.`);
    setBranchLearningRate(String(hyperparameters.learning_rate ?? 0.0001));
    setBranchGamma(String(hyperparameters.gamma ?? 0.99));
    setBranchSteps(String(training.total_timesteps ?? 50_000));
    setBranchTargetUpdate(String(hyperparameters.target_update_interval ?? 50));
    setBranchError("");
    setBranchOpen(true);
  }, [selected]);

  const openAblation = () => {
    setDetailsOpen(false);
    setAblationError("");
    setAblationOpen(true);
  };

  const branchConfig = selected ? (() => {
    const config = JSON.parse(JSON.stringify(selected.config_snapshot)) as Record<string, unknown>;
    const training = (config.training ?? {}) as Record<string, unknown>;
    const hyperparameters = (training.hyperparameters ?? {}) as Record<string, unknown>;
    training.total_timesteps = Number(branchSteps);
    hyperparameters.learning_rate = Number(branchLearningRate);
    hyperparameters.gamma = Number(branchGamma);
    hyperparameters.target_update_interval = Number(branchTargetUpdate);
    training.hyperparameters = hyperparameters;
    config.training = training;
    return config;
  })() : null;

  const branchPreview = selected && branchConfig ? [
    { label: "Learning rate", before: getTrainingConfig(selected).hyperparameters.learning_rate, after: branchLearningRate },
    { label: "Discount factor gamma", before: getTrainingConfig(selected).hyperparameters.gamma, after: branchGamma },
    { label: "Training budget", before: getTrainingConfig(selected).training.total_timesteps, after: branchSteps },
    { label: "Target update frequency", before: getTrainingConfig(selected).hyperparameters.target_update_interval, after: branchTargetUpdate },
  ].filter((item) => String(item.before) !== String(item.after)) : [];

  const submitBranch = async () => {
    if (!selected || !branchConfig) return;
    setBranchSaving(true);
    setBranchError("");
    try {
      const created = await createLineageBranch(selected.id, { name: branchName, hypothesis: branchHypothesis, config_snapshot: branchConfig });
      setTree((current) => ({ ...current, nodes: [...current.nodes, created] }));
      setSelectedId(created.id);
      setQuery("");
      setBranchOpen(false);
    } catch (error) {
      setBranchError(error instanceof Error ? error.message : "The branch could not be created.");
    } finally {
      setBranchSaving(false);
    }
  };

  const parsedAblationValues = ablationValues.split(",").map((value) => value.trim()).filter(Boolean).map((value) => Number(value));

  const submitAblation = async () => {
    if (!selected) return;
    setAblationSaving(true);
    setAblationError("");
    try {
      await createAblationStudy({
        name: ablationName,
        hypothesis: ablationHypothesis,
        baseline_node_id: selected.id,
        parameter_path: ablationPath,
        values: parsedAblationValues,
      });
      const refreshed = await getLineageTree();
      setTree(refreshed);
      setQuery("");
      setAblationOpen(false);
    } catch (error) {
      setAblationError(error instanceof Error ? error.message : "The ablation could not be created.");
    } finally {
      setAblationSaving(false);
    }
  };

  useEffect(() => {
    if (!deepLinkHandled.current && loadState === "ready" && selected && searchParams.get("action") === "branch") {
      deepLinkHandled.current = true;
      openBranch();
    }
  }, [loadState, selected, searchParams, openBranch]);

  const comparisonTable = (
              <div className="lineage-compare__table">
                {compared.map((node) => (
                  <article key={node.id}>
                    <strong>{node.name}</strong>
                    <small>{node.environment_id} · {node.algorithm_id}</small>
                    <small>{node.evaluation?.primary_metric.replaceAll("_", " ") ?? "No evaluation metric"}</small>
                    <span>{node.evaluation?.estimate != null ? node.evaluation.estimate.toFixed(1) : "Not evaluated"}</span>
                    <small>{node.change_set[0]?.path.split(".").at(-1) ?? "Root control"}</small>
                    {node.change_set.map(change => <p className="lineage-compare-change" key={change.path}>{formatChangePath(change.path)}: {formatValue(change.before)} → {formatValue(change.after)}</p>)}
                    <small>{node.evaluation?.seed_count ? `${node.evaluation.seed_count} evaluation seeds · ${node.evaluation.gate_decision}` : "No seed evaluation recorded"}</small>
                    <code>{node.config_hash}</code>
                  </article>
                ))}
              </div>
  );

  return (
    <main className="lineage-page">
      <header className="lineage-hero">
        <div>
          <span className="policy-eyebrow"><Network /> Research provenance</span>
          <h1>Experiment Lineage</h1>
          <p>Trace every result back to the experiment it came from. Branch safely, run controlled ablations, and compare evidence without losing what stayed fixed.</p>
        </div>
        <div className="lineage-summary" aria-label="Lineage summary">
          <span><small>Workspace roots</small><strong>{tree.nodes.filter((node) => node.relation === "root").length}</strong></span>
          <span><small>Branches</small><strong>{tree.nodes.filter((node) => node.relation === "fork").length}</strong></span>
          <span><small>Ablations</small><strong>{tree.studies.length}</strong></span>
          <span><small>Evidence ready</small><strong>{tree.nodes.filter((node) => node.evaluation?.gate_decision === "passed").length}</strong></span>
        </div>
      </header>
      <StudyEvidence />

      {loadState === "offline" ? (
        <section className="lineage-service-state" role="status">
          <CircleAlert /><div><strong>Lineage service unavailable</strong><span>No branch or ablation will be stored only in this page. Reconnect the backend before changing provenance.</span></div>
          <Button variant="outline" onClick={load}><RefreshCw />Retry</Button>
        </section>
      ) : null}

      {loadState === "loading" ? (
        <div className="lineage-empty"><RefreshCw className="animate-spin" /><strong>Loading experiment ancestry</strong></div>
      ) : loadState === "ready" && tree.nodes.length === 0 ? (
        <div className="lineage-empty"><Network /><strong>No lineage recorded yet</strong><span>Your first completed run becomes a root experiment. Branching never starts compute automatically.</span><Button asChild><Link to="/dashboard"><Plus />Open Training Studio</Link></Button></div>
      ) : loadState === "ready" ? (
        <>
          <section className="lineage-toolbar" aria-label="Lineage controls">
            <label><Search /><span className="sr-only">Search lineage</span><Input aria-label="Search lineage" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search names, hypotheses, status…" /></label>
            <Button variant="outline" disabled={compared.length < 2} onClick={() => setComparisonOpen(true)}><GitCompareArrows />Compare selected ({compared.length}/4)</Button>
          </section>

          <section className="lineage-comparison-tray" aria-label="Comparison selection">
            <p>Click a card to inspect it. Tick <strong>Compare</strong> on 2–4 cards, then click <strong>Compare selected</strong> above.</p>
            {compared.length ? <div className="lineage-comparison-chips">{compared.map(node => <Button key={node.id} size="sm" variant="secondary" aria-label={`Remove ${node.name} from comparison`} onClick={() => setCompared(node.id, false)}>{node.name}<X size={12} /></Button>)}<Button size="sm" variant="ghost" onClick={() => setCompareIds([])}>Clear selection</Button></div> : null}
            {compared.length === 4 ? <small role="status">4 selected — remove one before adding another.</small> : null}
          </section>
          <div className="lineage-workspace">
            <ExperimentLineageGraph tree={tree} visibleIds={visibleIds} selectedId={selectedId} query={query} renderCard={renderCard} onSelect={setSelectedId} />
            {selected && !detailsOpen ? <Inspector node={selected} parent={selected.parent_id ? byId.get(selected.parent_id) : undefined} study={selected.ablation_study_id ? studyById.get(selected.ablation_study_id) : undefined} onBranch={openBranch} onAblate={openAblation} /> : null}
          </div>

          {compared.length >= 2 && !comparisonOpen ? (
            <section className="lineage-compare" aria-labelledby="lineage-compare-title">
              <div className="lineage-compare__heading"><div><span className="policy-eyebrow">Evidence table</span><h2 id="lineage-compare-title">Compare {compared.length} experiments</h2></div><Button variant="ghost" onClick={() => setCompareIds([])}>Clear comparison</Button></div>
              {comparisonTable}
            </section>
          ) : null}
        </>
      ) : null}

      <Dialog open={comparisonOpen} onOpenChange={setComparisonOpen}>
        <DialogContent className="lineage-comparison-dialog sm:max-w-5xl">
          <DialogHeader><DialogTitle>Compare {compared.length} experiments</DialogTitle><DialogDescription>Compare configuration changes and checkpoint evaluations. Evaluation seeds do not measure independent training variability. Not evaluated means no recorded results.</DialogDescription></DialogHeader>
          {comparisonTable}
          <DialogFooter><Button variant="outline" onClick={() => setComparisonOpen(false)}>Back to tree</Button></DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={detailsOpen} onOpenChange={setDetailsOpen}>
        <DialogContent className="lineage-details-dialog" onCloseAutoFocus={(event) => {
          event.preventDefault();
          if (!branchOpen && !ablationOpen) detailsTrigger.current?.focus({ preventScroll: true });
        }}>
          <DialogHeader className="sr-only">
            <DialogTitle>Experiment details</DialogTitle>
            <DialogDescription>Inspect the selected experiment and its provenance.</DialogDescription>
          </DialogHeader>
          {selected ? <Inspector node={selected} parent={selected.parent_id ? byId.get(selected.parent_id) : undefined} study={selected.ablation_study_id ? studyById.get(selected.ablation_study_id) : undefined} onBranch={openBranch} onAblate={openAblation} /> : null}
        </DialogContent>
      </Dialog>

      <Dialog open={branchOpen} onOpenChange={setBranchOpen}>
        <DialogContent className="lineage-dialog sm:max-w-2xl">
          <DialogHeader>
            <DialogTitle>Branch from {selected?.name}</DialogTitle>
            <DialogDescription>Creates a draft. Training will not start.</DialogDescription>
          </DialogHeader>
          <div className="lineage-dialog__body">
            <div className="lineage-field"><Label htmlFor="branch-name">Branch name</Label><Input id="branch-name" value={branchName} onChange={(event) => setBranchName(event.target.value)} /></div>
            <div className="lineage-field lineage-field--wide"><Label htmlFor="branch-hypothesis">Branch hypothesis</Label><Textarea id="branch-hypothesis" value={branchHypothesis} onChange={(event) => setBranchHypothesis(event.target.value)} /></div>
            <div className="lineage-field"><Label htmlFor="branch-learning-rate">Learning rate</Label><Input id="branch-learning-rate" type="number" step="0.0001" value={branchLearningRate} onChange={(event) => setBranchLearningRate(event.target.value)} /><small>Optimizer step size; all seeds inherit this value.</small></div>
            <div className="lineage-field"><Label htmlFor="branch-gamma">Discount factor gamma</Label><Input id="branch-gamma" type="number" step="0.01" value={branchGamma} onChange={(event) => setBranchGamma(event.target.value)} /><small>How strongly the agent values future rewards.</small></div>
            <div className="lineage-field"><Label htmlFor="branch-steps">Training budget</Label><Input id="branch-steps" type="number" step="1000" value={branchSteps} onChange={(event) => setBranchSteps(event.target.value)} /><small>Maximum environment interactions before evaluation.</small></div>
            <div className="lineage-field"><Label htmlFor="branch-target-update">Target update frequency</Label><Input id="branch-target-update" type="number" step="1" value={branchTargetUpdate} onChange={(event) => setBranchTargetUpdate(event.target.value)} /><small>DQN steps between target-network synchronizations.</small></div>
          </div>
          <div className="lineage-dialog__explain">
            <div><strong>Proposed changes</strong>{branchPreview.length ? branchPreview.map((item) => <span key={item.label}>{item.label}<b>{formatValue(item.before)} → {item.after}</b></span>) : <span>No configuration change yet</span>}</div>
            <div><strong>Inherited and fixed</strong><span>Environment, algorithm, reward contract, evaluation seeds, success gate, and source lineage.</span></div>
          </div>
          {branchError ? <div className="policy-compiler__error" role="alert"><CircleAlert />{branchError}</div> : null}
          <DialogFooter><Button variant="outline" onClick={() => setBranchOpen(false)}>Cancel</Button><Button onClick={submitBranch} disabled={branchSaving || branchPreview.length === 0 || branchName.trim().length < 3 || branchHypothesis.trim().length < 10}>{branchSaving ? <RefreshCw className="animate-spin" /> : <GitBranch />}Create draft branch</Button></DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={ablationOpen} onOpenChange={setAblationOpen}>
        <DialogContent className="lineage-dialog sm:max-w-xl">
          <DialogHeader>
            <DialogTitle>Controlled ablation study</DialogTitle>
            <DialogDescription>Exactly one parameter changes across variants.</DialogDescription>
          </DialogHeader>
          <div className="lineage-ablation-rule"><Beaker /><span><strong>Controls stay comparable</strong>Environment, algorithm, training budget, reward contract, evaluation seeds, and success gate stay fixed.</span></div>
          <div className="lineage-dialog__body">
            <div className="lineage-field lineage-field--wide"><Label htmlFor="ablation-name">Study name</Label><Input id="ablation-name" value={ablationName} onChange={(event) => setAblationName(event.target.value)} /></div>
            <div className="lineage-field lineage-field--wide"><Label htmlFor="ablation-hypothesis">Ablation hypothesis</Label><Textarea id="ablation-hypothesis" value={ablationHypothesis} onChange={(event) => setAblationHypothesis(event.target.value)} /></div>
            <div className="lineage-field lineage-field--wide"><Label htmlFor="ablation-parameter">Parameter under test</Label><select id="ablation-parameter" value={ablationPath} onChange={(event) => setAblationPath(event.target.value)}><option value="training.hyperparameters.target_update_interval">Target update frequency</option><option value="training.hyperparameters.learning_rate">Learning rate</option><option value="training.hyperparameters.gamma">Discount factor gamma</option><option value="training.total_timesteps">Training budget</option></select><small>Only this canonical configuration path changes.</small></div>
            <div className="lineage-field lineage-field--wide"><Label htmlFor="ablation-values">Variant values</Label><Input id="ablation-values" value={ablationValues} onChange={(event) => setAblationValues(event.target.value)} /><small>Two to six unique comma-separated numbers. Do not repeat the baseline value.</small></div>
          </div>
          {ablationError ? <div className="policy-compiler__error" role="alert"><CircleAlert />{ablationError}</div> : null}
          <DialogFooter><Button variant="outline" onClick={() => setAblationOpen(false)}>Cancel</Button><Button onClick={submitAblation} disabled={ablationSaving || parsedAblationValues.length < 2 || parsedAblationValues.some(Number.isNaN)}>{ablationSaving ? <RefreshCw className="animate-spin" /> : <Beaker />}Create {parsedAblationValues.length} variant drafts</Button></DialogFooter>
        </DialogContent>
      </Dialog>
    </main>
  );
}
