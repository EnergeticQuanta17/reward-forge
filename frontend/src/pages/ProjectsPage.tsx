import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, CircleAlert, FolderKanban, Network, Plus, RefreshCw } from "lucide-react";
import { PageHeader } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { getLineageTree, type LineageNode } from "./experiment-lineage-data";
import { assignProjectRoot, createProject, listProjects, type ResearchProject } from "./project-data";
import "./research-catalog.css";

type LoadState = "loading" | "ready" | "offline";

export default function ProjectsPage() {
  const [projects, setProjects] = useState<ResearchProject[]>([]);
  const [nodes, setNodes] = useState<LineageNode[]>([]);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [dialogOpen, setDialogOpen] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    const controller = new AbortController();
    setLoadState("loading");
    Promise.all([listProjects(controller.signal), getLineageTree(controller.signal)])
      .then(([items, tree]) => {
        setProjects(items);
        setNodes(tree.nodes);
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
  }, [load]);

  const assignedRoots = useMemo(() => new Set(projects.flatMap((project) => project.root_ids)), [projects]);
  const unassignedRoots = nodes.filter((node) => !node.parent_id && !assignedRoots.has(node.id));

  const saveProject = async () => {
    if (name.trim().length < 3) return;
    setSaving(true);
    setError("");
    try {
      const project = await createProject(name.trim(), description.trim());
      setProjects((current) => [project, ...current]);
      setName("");
      setDescription("");
      setDialogOpen(false);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The project could not be saved.");
    } finally {
      setSaving(false);
    }
  };

  const organizeRoot = async (rootId: string, projectId: string) => {
    setError("");
    try {
      const updated = await assignProjectRoot(projectId, rootId);
      setProjects((current) => current.map((project) => project.id === updated.id ? updated : project));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The experiment could not be assigned.");
    }
  };

  return (
    <main className="studio-page research-catalog">
      <PageHeader
        eyebrow="Research organization"
        title="Projects"
        description="Group related experiments under a research question. Existing runs stay visible until you choose where they belong."
        actions={<Button onClick={() => setDialogOpen(true)} disabled={loadState !== "ready"}><Plus />New project</Button>}
      />

      {loadState === "loading" ? <div className="catalog-state"><RefreshCw className="animate-spin" />Loading saved projects…</div> : null}
      {loadState === "offline" ? (
        <div className="catalog-state catalog-state--error" role="status"><CircleAlert /><div><strong>Projects are unavailable</strong><p>The browser cannot reach the project and lineage services. Your saved work has not been replaced.</p></div><Button variant="outline" onClick={load}>Retry</Button></div>
      ) : null}
      {error ? <p className="catalog-error" role="alert">{error}</p> : null}

      {loadState === "ready" ? (
        <>
          <section className="catalog-summary" aria-label="Project summary">
            <div><span>Projects</span><strong>{projects.length}</strong></div>
            <div><span>Experiment trees</span><strong>{nodes.filter((node) => !node.parent_id).length}</strong></div>
            <div><span>Awaiting a project</span><strong>{unassignedRoots.length}</strong></div>
          </section>

          {projects.length ? (
            <section className="catalog-grid" aria-label="Saved projects">
              {projects.map((project) => {
                const projectNodes = nodes.filter((node) => project.root_ids.includes(node.root_id));
                const environments = [...new Set(projectNodes.map((node) => node.environment_id))];
                return (
                  <article className="catalog-card" key={project.id}>
                    <span className="catalog-card__icon"><FolderKanban /></span>
                    <div className="catalog-card__body">
                      <span className="catalog-eyebrow">Research project</span>
                      <h2>{project.name}</h2>
                      <p>{project.description || "No description yet."}</p>
                      <div className="catalog-card__meta"><span>{project.root_ids.length} experiment trees</span><span>{projectNodes.length} total nodes</span>{environments.slice(0, 2).map((environment) => <span key={environment}>{environment}</span>)}</div>
                    </div>
                    <Link className="catalog-card__link" to={`/experiments?project=${encodeURIComponent(project.id)}`}>Open experiments <ArrowRight /></Link>
                  </article>
                );
              })}
            </section>
          ) : <div className="catalog-empty"><FolderKanban /><h2>No projects yet</h2><p>Create a project, then add existing experiment trees to it.</p><Button onClick={() => setDialogOpen(true)}><Plus />Create first project</Button></div>}

          {unassignedRoots.length ? (
            <section className="catalog-section" aria-labelledby="unassigned-title">
              <div className="catalog-section__heading"><div><span className="catalog-eyebrow">Existing work</span><h2 id="unassigned-title">Unassigned experiment trees</h2><p>Historical runs and new drafts are preserved independently of projects.</p></div><Button asChild variant="outline"><Link to="/experiments/lineage"><Network />View lineage</Link></Button></div>
              <div className="catalog-list">
                {unassignedRoots.map((root) => (
                  <div className="catalog-row" key={root.id}>
                    <div><strong>{root.name}</strong><span>{root.environment_id} · {root.algorithm_id} · {root.status}</span></div>
                    {projects.length ? <select aria-label={`Add ${root.name} to project`} value="" onChange={(event) => { if (event.target.value) void organizeRoot(root.id, event.target.value); }}><option value="">Add to project…</option>{projects.map((project) => <option value={project.id} key={project.id}>{project.name}</option>)}</select> : null}
                    <Link to={`/experiments/${root.id}`}>Open <ArrowRight /></Link>
                  </div>
                ))}
              </div>
            </section>
          ) : null}
        </>
      ) : null}

      <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
        <DialogContent>
          <DialogHeader><DialogTitle>Create a project</DialogTitle><DialogDescription>Give related hypotheses and experiments a durable home.</DialogDescription></DialogHeader>
          <div className="space-y-4"><div className="space-y-2"><Label htmlFor="project-name">Project name</Label><Input id="project-name" value={name} onChange={(event) => setName(event.target.value)} placeholder="CartPole stability study" /></div><div className="space-y-2"><Label htmlFor="project-description">Research question or scope</Label><Textarea id="project-description" value={description} onChange={(event) => setDescription(event.target.value)} placeholder="Which control changes improve reliable returns?" /></div></div>
          {error ? <p className="catalog-error" role="alert">{error}</p> : null}
          <DialogFooter><Button variant="outline" onClick={() => setDialogOpen(false)}>Cancel</Button><Button onClick={saveProject} disabled={saving || name.trim().length < 3}>{saving ? "Saving…" : "Create project"}</Button></DialogFooter>
        </DialogContent>
      </Dialog>
    </main>
  );
}
