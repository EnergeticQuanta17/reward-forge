import { useDocumentTitle } from "@/hooks/use-document-title";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, Navigate, useNavigate, useSearchParams } from "react-router-dom";
import { ChevronLeft, ChevronRight, CircleAlert, FlaskConical, GitBranch, Network, Plus, RefreshCw, Search } from "lucide-react";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { createLineageRoot, getLineageTree, type LineageNode } from "./experiment-lineage-data";
import { getPolicy, readRunPlanHandoff, type PolicyArtifact } from "./policy-artifact-data";
import { assignProjectRoot, listProjects, type ResearchProject } from "./project-data";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import ExperimentLineage from "./ExperimentLineage";
import ExperimentQueue from "./ExperimentQueue";
import PastExperiments from "./PastExperiments";
import ProjectsPage from "./ProjectsPage";
import "./research-catalog.css";

type LoadState = "loading" | "ready" | "offline";

const PAGE_SIZE = 25;

function statusLabel(node: LineageNode): string {
  if (node.status === "completed" && node.evaluation?.gate_decision === "passed") return "Evidence passed";
  return (node.status || "draft").replaceAll("_", " ");
}

export default function ExperimentsPage() {
  useDocumentTitle("Experiments");
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const activeTab = searchParams.get("tab") || "experiments";

  const handleTabChange = (newTab: string) => {
    const nextParams = new URLSearchParams(searchParams);
    if (newTab === "experiments") {
      nextParams.delete("tab");
    } else {
      nextParams.set("tab", newTab);
    }
    const searchStr = nextParams.toString();
    navigate({ pathname: "/experiments", search: searchStr ? `?${searchStr}` : "" }, { replace: true });
  };

  const lineageDraft = searchParams.get("lineageDraft");
  const projectFilter = searchParams.get("project");
  const policyId = searchParams.get("forkPolicy");
  const runPlanHash = searchParams.get("runPlan");
  const runPlan = useMemo(() => runPlanHash ? readRunPlanHandoff(runPlanHash) : null, [runPlanHash]);
  const [nodes, setNodes] = useState<LineageNode[]>([]);
  const [projects, setProjects] = useState<ResearchProject[]>([]);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [sourcePolicy, setSourcePolicy] = useState<PolicyArtifact | null>(null);
  const [policyState, setPolicyState] = useState<"none" | "loading" | "ready" | "unavailable">("none");
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [dialogOpen, setDialogOpen] = useState(false);
  const [name, setName] = useState("");
  const [hypothesis, setHypothesis] = useState("");
  const [learningRate, setLearningRate] = useState("0.0001");
  const [gamma, setGamma] = useState("0.99");
  const [steps, setSteps] = useState("50000");
  const [selectedProject, setSelectedProject] = useState(projectFilter ?? "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [page, setPage] = useState(1);
  const [showLegacy, setShowLegacy] = useState(false);

  const tabHeader = (
    <div className="border-b border-border/60 pb-3 mb-6">
      <Tabs value={activeTab} onValueChange={handleTabChange}>
        <TabsList className="flex w-full max-w-2xl justify-start gap-0.5 overflow-x-auto bg-muted/80 sm:grid sm:grid-cols-5">
          <TabsTrigger className="shrink-0 px-2 text-[0.8125rem] sm:px-3 sm:text-sm" value="experiments">Experiments</TabsTrigger>
          <TabsTrigger className="shrink-0 px-2 text-[0.8125rem] sm:px-3 sm:text-sm" value="lineage">Lineage</TabsTrigger>
          <TabsTrigger className="shrink-0 px-2 text-[0.8125rem] sm:px-3 sm:text-sm" value="runs">Runs</TabsTrigger>
          <TabsTrigger className="shrink-0 px-2 text-[0.8125rem] sm:px-3 sm:text-sm" value="compare">Compare</TabsTrigger>
          <TabsTrigger className="shrink-0 px-2 text-[0.8125rem] sm:px-3 sm:text-sm" value="projects">Projects</TabsTrigger>
        </TabsList>
      </Tabs>
    </div>
  );

  const load = useCallback(() => {
    const controller = new AbortController();
    setLoadState("loading");
    Promise.all([getLineageTree(controller.signal), listProjects(controller.signal)])
      .then(([tree, items]) => {
        setNodes(tree.nodes);
        setProjects(items);
        setLoadState("ready");
      })
      .catch((reason) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setLoadState("offline");
      });
    return controller;
  }, []);

  useEffect(() => {
    const controller = load();
    return () => controller.abort();
    // Reload when the project filter changes: projects created on the embedded Projects tab must be visible here.
  }, [load, projectFilter]);

  useEffect(() => {
    if (!policyId) { setSourcePolicy(null); setPolicyState("none"); return; }
    const controller = new AbortController();
    setPolicyState("loading");
    setSourcePolicy(null);
    getPolicy(policyId, controller.signal)
      .then((policy) => { setSourcePolicy(policy); setPolicyState("ready"); })
      .catch((reason) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setSourcePolicy(null);
        setPolicyState("unavailable");
      });
    return () => controller.abort();
  }, [policyId]);

  const projectByRoot = useMemo(() => {
    const result = new Map<string, ResearchProject>();
    projects.forEach((project) => project.root_ids.forEach((rootId) => result.set(rootId, project)));
    return result;
  }, [projects]);
  const selectedProjectRecord = projects.find((project) => project.id === projectFilter);
  const scopedNodes = useMemo(() => nodes.filter((node) => !projectFilter || projectByRoot.get(node.root_id)?.id === projectFilter), [nodes, projectByRoot, projectFilter]);
  const filtered = useMemo(() => {
    const term = query.trim().toLowerCase();
    return scopedNodes.filter((node) =>
      (statusFilter === "all" || node.status === statusFilter) &&
      (!term || `${node.name} ${node.hypothesis} ${node.environment_id} ${node.algorithm_id}`.toLowerCase().includes(term))
    );
  }, [scopedNodes, query, statusFilter]);

  const legacyNodes = useMemo(() => filtered.filter((node) => node.legacy), [filtered]);
  const currentNodes = useMemo(() => filtered.filter((node) => !node.legacy), [filtered]);
  const listed = useMemo(() => (showLegacy && !IS_PUBLIC_MODE ? [...currentNodes, ...legacyNodes] : currentNodes), [currentNodes, legacyNodes, showLegacy]);
  const pageCount = Math.max(1, Math.ceil(listed.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount);
  const pageStart = (safePage - 1) * PAGE_SIZE;
  const pageNodes = listed.slice(pageStart, pageStart + PAGE_SIZE);
  useEffect(() => { setPage(1); }, [query, statusFilter, projectFilter, showLegacy]);

  const openCreate = () => {
    if (policyId && policyState !== "ready") return;
    setName(sourcePolicy ? `${sourcePolicy.name} follow-up` : "");
    setHypothesis("");
    setLearningRate(String(runPlan?.training.hyperparameters.learning_rate ?? 0.0001));
    setGamma(String(runPlan?.training.hyperparameters.gamma ?? 0.99));
    setSteps(String(runPlan?.training.total_timesteps ?? 50_000));
    setSelectedProject(projectFilter ?? "");
    setError("");
    setDialogOpen(true);
  };

  const draftValidation = name.trim().length < 3 || name.trim().length > 120
    ? "Use an experiment name between 3 and 120 characters."
    : !hypothesis.trim() || hypothesis.trim().length > 1000
      ? "Enter a hypothesis of up to 1,000 characters."
      : !learningRate.trim() || !Number.isFinite(Number(learningRate)) || Number(learningRate) <= 0
        ? "Enter a learning rate greater than zero."
        : !gamma.trim() || !Number.isFinite(Number(gamma)) || Number(gamma) <= 0 || Number(gamma) > 1
          ? "Enter a discount factor greater than zero and at most 1."
          : !steps.trim() || !Number.isSafeInteger(Number(steps)) || Number(steps) < 1
            ? "Enter a positive whole number for the training budget."
            : "";

  const saveExperiment = async () => {
    if (draftValidation) { setError(draftValidation); return; }
    setSaving(true);
    setError("");
    let created: LineageNode | null = null;
    try {
      const environmentId = runPlan?.environment.id ?? sourcePolicy?.environment.id ?? "CartPole-v1";
      const algorithmId = runPlan?.algorithm.id ?? sourcePolicy?.algorithm.id ?? "DQN";
      const configSnapshot = runPlan ? {
        environment: runPlan.environment,
        algorithm: runPlan.algorithm,
        training: { ...runPlan.training, total_timesteps: Number(steps), hyperparameters: { ...runPlan.training.hyperparameters, learning_rate: Number(learningRate), gamma: Number(gamma) } },
        evaluation: runPlan.evaluation,
        source_run_plan_hash: runPlan.config_hash,
      } : {
        environment: { id: environmentId, revision: sourcePolicy?.environment.revision ?? "gymnasium-1.2.0" },
        algorithm: { id: algorithmId, revision: sourcePolicy?.algorithm.revision ?? "sb3-2.7.0" },
        training: { total_timesteps: Number(steps), hyperparameters: { learning_rate: Number(learningRate), gamma: Number(gamma), target_update_interval: 50 } },
        evaluation: { seeds: [11, 23, 37, 41, 59], threshold: 50 },
      };
      created = await createLineageRoot({
        name: name.trim(),
        hypothesis: hypothesis.trim(),
        environment_id: environmentId,
        algorithm_id: algorithmId,
        source_policy_id: sourcePolicy?.id ?? null,
        config_snapshot: configSnapshot,
      });
      if (selectedProject) await assignProjectRoot(selectedProject, created.id);
      navigate(`/experiments/${created.id}`);
    } catch (reason) {
      if (created) {
        navigate(`/experiments/${created.id}`, { state: { assignmentError: reason instanceof Error ? reason.message : "Project assignment failed." } });
        return;
      }
      setError(reason instanceof Error ? reason.message : "The experiment could not be saved.");
    } finally {
      setSaving(false);
    }
  };

  if (lineageDraft) return <Navigate to={`/experiments/${encodeURIComponent(lineageDraft)}`} replace />;

  if (activeTab === "lineage") {
    return (
      <div className="studio-page">
        {tabHeader}
        <ExperimentLineage />
      </div>
    );
  }

  if (activeTab === "runs") {
    return (
      <div className="studio-page">
        {tabHeader}
        <ExperimentQueue />
      </div>
    );
  }

  if (activeTab === "compare") {
    return (
      <div className="studio-page">
        {tabHeader}
        <PastExperiments />
      </div>
    );
  }

  if (activeTab === "projects") {
    return (
      <div className="studio-page">
        {tabHeader}
        <ProjectsPage />
      </div>
    );
  }

  return (
    <div className="studio-page research-catalog">
      {tabHeader}
      <div className="flex flex-col gap-4 border-b border-border/70 pb-5 lg:flex-row lg:items-end lg:justify-between">
        <div className="min-w-0 flex-1 space-y-1.5">
          <h1 className="font-heading text-2xl font-semibold tracking-tight text-foreground sm:text-[1.75rem]">Experiments</h1>
          <p className="text-sm leading-6 text-muted-foreground sm:text-base">Every saved experiment, the hypothesis it set out to test, and how it turned out.</p>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2"><Button onClick={openCreate} disabled={loadState !== "ready" || Boolean(policyId && policyState !== "ready")}><Plus />New experiment</Button></div>
      </div>

      {policyId ? <div className="catalog-context"><GitBranch /><div><strong>{sourcePolicy ? `Follow up on ${sourcePolicy.name}` : policyState === "unavailable" ? "Source policy unavailable" : `Loading source policy ${policyId}`}</strong><p>{policyState === "unavailable" ? "Open the policy library to select an available source before creating a linked draft." : "Create a new draft with the source policy recorded. Review the configuration before running it."}</p></div>{policyState === "unavailable" ? <Button asChild variant="outline"><Link to="/policies">Open Policy Library</Link></Button> : <Button variant="outline" onClick={openCreate} disabled={loadState !== "ready" || policyState !== "ready"}>Create follow-up</Button>}</div> : null}
      {runPlanHash ? <div className="catalog-context"><CircleAlert /><div><strong>{runPlan ? "Compiled plan ready for review" : `Plan ${runPlanHash} is unavailable in this browser`}</strong><p>{runPlan ? "The saved configuration will inherit this plan's environment, algorithm, evaluation protocol, and training settings. State a hypothesis before saving." : "Recompile the description in Policy Library to restore its full configuration."}</p></div>{runPlan ? <Button variant="outline" onClick={openCreate} disabled={loadState !== "ready"}>Create from plan</Button> : <Button asChild variant="outline"><Link to="/policies">Open Policy Library</Link></Button>}</div> : null}
      {loadState === "loading" ? <div className="catalog-state"><RefreshCw className="animate-spin" />Loading saved experiments…</div> : null}
      {loadState === "offline" ? <div className="catalog-state catalog-state--error" role="status"><CircleAlert /><div><strong>Experiments are unavailable</strong><p>The browser cannot reach the lineage service. No local copy is being shown as saved work.</p></div><Button variant="outline" onClick={load}>Retry</Button></div> : null}

      {loadState === "ready" ? <>
        <section className="catalog-summary" aria-label="Experiment summary">
          <div><span>{projectFilter ? "Project experiments" : "Total experiments"}</span><strong>{scopedNodes.length}</strong><small>Everything saved, including imported sessions.</small></div>
          <div><span>Starting points</span><strong>{scopedNodes.filter((node) => !node.parent_id).length}</strong><small>Experiments that open a new line of work rather than branching from another.</small></div>
          <div><span>Not yet run</span><strong>{scopedNodes.filter((node) => node.status === "draft").length}</strong><small>Saved plans that have not started training.</small></div>
          <div><span>With results</span><strong>{scopedNodes.filter((node) => node.evaluation).length}</strong><small>Experiments that have a recorded evaluation.</small></div>
        </section>
        <div className="catalog-toolbar"><label><Search aria-hidden="true" /><Input aria-label="Search experiments" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search names, hypotheses, environments…" /></label><select aria-label="Filter experiments by status" value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}><option value="all">All statuses</option><option value="draft">Draft</option><option value="running">Running</option><option value="completed">Completed</option><option value="failed">Failed</option><option value="stopped">Stopped</option></select><Button asChild variant="outline"><Link to="/experiments?tab=lineage"><Network />View tree</Link></Button></div>
        {projectFilter ? <p className="catalog-filter">Showing {selectedProjectRecord?.name ?? "selected project"} <Link to="/experiments">Clear filter</Link></p> : null}
        {pageNodes.length ? <section className="catalog-list" aria-label="Saved experiments">{pageNodes.map((node) => <Link className="catalog-row catalog-row--experiment" key={node.id} to={`/experiments/${node.id}`}><span className="catalog-row__icon" aria-hidden="true"><FlaskConical /></span><div className="catalog-row__body">{node.relation !== "root" ? <span className="catalog-eyebrow">{node.relation === "ablation" ? "Ablation variant" : "Branch"}</span> : null}<strong>{node.name}</strong><p>{node.hypothesis}</p><span>{node.environment_id} · {node.algorithm_id} · {projectByRoot.get(node.root_id)?.name ?? "Unassigned"}</span></div><div className="catalog-row__outcome"><span className={`catalog-status catalog-status--${node.status}`}>{statusLabel(node)}</span><strong>{node.evaluation?.estimate != null ? node.evaluation.estimate.toFixed(1) : "—"}</strong><small>{node.evaluation?.primary_metric.replaceAll("_", " ") ?? "No evaluation yet"}</small></div><ChevronRight className="catalog-row__chevron" aria-hidden="true" /></Link>)}</section> : currentNodes.length === 0 && legacyNodes.length > 0 && !IS_PUBLIC_MODE ? <div className="catalog-empty"><FlaskConical /><h2>Only imported sessions so far</h2><p>Nothing here was started from an experiment with a hypothesis. Create one, or show the imported sessions below.</p></div> : <div className="catalog-empty"><FlaskConical /><h2>{projectFilter && !scopedNodes.length ? selectedProjectRecord ? `No experiments in ${selectedProjectRecord.name}` : "Project not found" : nodes.length ? "No experiments match" : "No experiments yet"}</h2><p>{projectFilter && !scopedNodes.length ? selectedProjectRecord ? "This project exists, but no experiment trees have been assigned to it yet. Create a draft here or assign an existing tree from Projects." : "This project is unavailable. Return to Projects to choose a saved project." : nodes.length ? "Try a different search or filter." : "Create a draft to record a hypothesis before you train."}</p>{!scopedNodes.length && selectedProjectRecord ? <Button onClick={openCreate}><Plus />Create experiment in {selectedProjectRecord.name}</Button> : !nodes.length ? <Button onClick={openCreate}><Plus />Create first experiment</Button> : null}</div>}
        {listed.length > PAGE_SIZE ? <nav className="catalog-pager" aria-label="Experiments pagination"><span role="status" aria-live="polite">Showing {pageStart + 1}–{Math.min(pageStart + PAGE_SIZE, listed.length)} of {listed.length}</span><div><Button variant="outline" size="sm" disabled={safePage <= 1} onClick={() => setPage(safePage - 1)} aria-label="Previous page"><ChevronLeft />Previous</Button><span>Page {safePage} of {pageCount}</span><Button variant="outline" size="sm" disabled={safePage >= pageCount} onClick={() => setPage(safePage + 1)} aria-label="Next page">Next<ChevronRight /></Button></div></nav> : null}
        {legacyNodes.length > 0 && !IS_PUBLIC_MODE ? <div className="catalog-legacy"><Button variant="ghost" size="sm" aria-expanded={showLegacy} onClick={() => setShowLegacy((value) => !value)}>{showLegacy ? `Hide ${legacyNodes.length} legacy session${legacyNodes.length === 1 ? "" : "s"}` : `Show ${legacyNodes.length} legacy session${legacyNodes.length === 1 ? "" : "s"}`}</Button><span>Training sessions imported from before experiments recorded a hypothesis.</span></div> : null}
      </> : null}

      <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
        <DialogContent className="sm:max-w-xl"><DialogHeader><DialogTitle>New experiment draft</DialogTitle><DialogDescription>Save the hypothesis and configuration. Creating a draft does not start compute.</DialogDescription></DialogHeader>
          <div className="catalog-form"><div><Label htmlFor="experiment-name">Experiment name</Label><Input id="experiment-name" value={name} onChange={(event) => setName(event.target.value)} maxLength={120} placeholder="CartPole DQN learning-rate control" /></div><div><Label htmlFor="experiment-hypothesis">Hypothesis</Label><Textarea id="experiment-hypothesis" value={hypothesis} onChange={(event) => setHypothesis(event.target.value)} maxLength={1000} placeholder="Reducing the learning rate will improve stability across five seeds." /></div><div className="catalog-form__pair"><div><Label htmlFor="experiment-learning-rate">Learning rate</Label><Input id="experiment-learning-rate" type="number" min="0.000001" step="0.0001" value={learningRate} onChange={(event) => setLearningRate(event.target.value)} /></div><div><Label htmlFor="experiment-gamma">Discount factor</Label><Input id="experiment-gamma" type="number" min="0" max="1" step="0.01" value={gamma} onChange={(event) => setGamma(event.target.value)} /></div></div><div className="catalog-form__pair"><div><Label htmlFor="experiment-steps">Training budget</Label><Input id="experiment-steps" type="number" min="1" step="1000" value={steps} onChange={(event) => setSteps(event.target.value)} /></div><div><Label htmlFor="experiment-project">Project</Label><select id="experiment-project" value={selectedProject} onChange={(event) => setSelectedProject(event.target.value)}><option value="">Unassigned</option>{projects.map((project) => <option value={project.id} key={project.id}>{project.name}</option>)}</select></div></div><p className="catalog-form__note">Runtime: {runPlan?.environment.id ?? sourcePolicy?.environment.id ?? "CartPole-v1"} · {runPlan?.algorithm.id ?? sourcePolicy?.algorithm.id ?? "DQN"}. {runPlan ? `${runPlan.evaluation.seeds.length} evaluation seeds from the compiled plan.` : "Evaluation: seeds 11, 23, 37, 41, 59; threshold 50."}</p></div>
          {draftValidation ? <p id="draft-validation" className="catalog-form__note" role="status">{draftValidation}</p> : null}
          {error ? <p className="catalog-error" role="alert">{error}</p> : null}
          <DialogFooter><Button variant="outline" onClick={() => setDialogOpen(false)}>Cancel</Button><Button onClick={saveExperiment} aria-describedby={draftValidation ? "draft-validation" : undefined} disabled={saving || Boolean(draftValidation)}>{saving ? "Saving…" : "Save draft"}</Button></DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
