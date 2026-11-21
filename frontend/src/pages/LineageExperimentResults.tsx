import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Download, PlayCircle, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { API_BASE, backendAsset } from "@/lib/backend";
import { getPolicy, listPolicyEvaluations, type PolicyArtifact, type ReproducedEvaluation } from "./policy-artifact-data";
import { gateLabel } from "./policy-evidence";
import type { LineageNode } from "./experiment-lineage-data";

type SessionResult = {
  session_id: string; final_reward?: number; final_success_rate?: number; episodes_completed?: number;
  duration_seconds?: number; current_timestep?: number; total_timesteps?: number; error_message?: string;
  metrics_snapshot?: { episode_rewards?: number[] } | null;
  artifacts?: { run_id?: string; video_url?: string; video_status?: string; video_error?: string; model_url?: string } | null;
};
type Evidence = { session?: SessionResult; policy?: PolicyArtifact; evaluation?: ReproducedEvaluation; errors: string[] };
const numeric = (value?: number | null, digits = 0) => typeof value === "number" && Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits }) : "—";

export default function LineageExperimentResults({ node }: { node: LineageNode }) {
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const [revision, setRevision] = useState(0);
  const [videoFailed, setVideoFailed] = useState(false);
  const draft = node.status === "draft";
  useEffect(() => {
    const controller = new AbortController();
    setEvidence(null);
    setVideoFailed(false);
    if (draft) { setEvidence({ errors: [] }); return () => controller.abort(); }
    const timeout = window.setTimeout(() => {
      setEvidence({ errors: ["Evidence request timed out. Retry when the run service is available."] });
      controller.abort();
    }, 15000);
    const load = async () => {
      const next: Evidence = { errors: [] };
      await Promise.all([
        node.session_id ? (async () => {
          try {
            const response = await fetch(`${API_BASE}/sessions/${encodeURIComponent(node.session_id!)}`, { signal: controller.signal });
            if (!response.ok) throw new Error("The linked run could not be loaded. Its saved metrics or artifacts may be unavailable.");
            const session: SessionResult = await response.json();
            if (session.session_id !== node.session_id) throw new Error("Run identity does not match this experiment.");
            next.session = session;
          } catch (error) { if (!controller.signal.aborted) next.errors.push(error instanceof Error ? error.message : "Run evidence unavailable."); }
        })() : Promise.resolve(),
        node.source_policy_id ? (async () => {
          try {
            const policy = await getPolicy(node.source_policy_id!, controller.signal);
            const source = policy.latest_revision?.source;
            if (source?.experiment_id !== node.id && source?.config_hash !== node.config_hash && (!node.session_id || source?.run_id !== node.session_id)) {
              next.errors.push("The source policy belongs to a different configuration; its results are not attributed to this experiment.");
              return;
            }
            next.policy = policy;
            try {
              const evaluations = await listPolicyEvaluations(policy.id, controller.signal);
              next.evaluation = evaluations.filter(e => e.revision_id === policy.latest_revision?.id).sort((a, b) => b.evaluated_at.localeCompare(a.evaluated_at))[0];
            } catch { if (!controller.signal.aborted) next.errors.push("Latest policy evaluation could not be loaded. The promotion record may be older."); }
          } catch { if (!controller.signal.aborted) next.errors.push("The policy linked to this experiment could not be found, so its evaluation is not shown. It may have been removed or never saved."); }
        })() : Promise.resolve(),
      ]);
      window.clearTimeout(timeout);
      if (!controller.signal.aborted) setEvidence(next);
    };
    void load();
    return () => { window.clearTimeout(timeout); controller.abort(); };
  }, [node.id, node.session_id, node.source_policy_id, node.config_hash, draft, revision]);

  if (!evidence) return <section className="lineage-inspector__section" role="status">Loading saved performance and rollout…</section>;
  const session = evidence.session;
  const policy = evidence.policy;
  const evaluation = evidence.evaluation;
  const rewards = (session?.metrics_snapshot?.episode_rewards ?? []).map((reward, index) => ({ episode: index + 1, reward })).filter(p => Number.isFinite(p.reward));
  const stride = Math.max(1, Math.ceil(rewards.length / 1000));
  const chart = rewards.filter((_, index) => index % stride === 0 || index === rewards.length - 1);
  const replay = evaluation ? evaluation.replay_url || evaluation.episodes?.find(e => e.replay_url)?.replay_url : policy?.latest_revision?.preview?.replay_url;
  const video = session?.artifacts?.video_url || replay;
  const mean = rewards.length ? rewards.reduce((sum, p) => sum + p.reward, 0) / rewards.length : null;
  return <div className="lineage-results" aria-label="Experiment performance and media">
    {evidence.errors.length > 0 && <section className="lineage-inspector__section lineage-results-notice"><p role="alert">{evidence.errors.join(" ")}</p><Button size="sm" variant="outline" onClick={() => setRevision(v => v + 1)}><RefreshCw size={13} />Retry evidence</Button></section>}
    <section className="lineage-inspector__section">
      <h3>Training performance</h3>
      {draft ? <div className="lineage-results-empty"><strong>No training results yet</strong><p>This is a draft. Run this experiment to record performance and a rollout.</p></div> : session ? <>
        <div className="lineage-results-metrics">
          <div><span>Final reward</span><strong>{numeric(session.final_reward, 1)}</strong></div>
          <div><span>Episodes completed</span><strong>{numeric(session.episodes_completed)}</strong></div>
          <div><span>Training steps</span><strong>{numeric(session.current_timestep)}</strong></div>
          <div><span>Elapsed time</span><strong>{session.duration_seconds != null ? `${Math.floor(session.duration_seconds / 60)}m ${Math.round(session.duration_seconds % 60)}s` : "—"}</strong></div>
        </div>
        <p className="lineage-muted">Recorded training metrics from this run; evaluation results are shown separately.</p>
        {session.error_message && <p className="lineage-results-error">Run incident: {session.error_message}</p>}
      </> : <p className="lineage-muted">No saved training metrics are attached to this experiment.</p>}
    </section>
    <section className="lineage-inspector__section">
      <h3>Recorded rollout</h3>
      {video && !videoFailed ? <>
        <video key={video} aria-label="Recorded experiment rollout" src={backendAsset(video)} controls playsInline preload="metadata" onError={() => setVideoFailed(true)} />
        <p className="lineage-muted">{session?.artifacts?.video_url ? "Saved demonstration from the linked training run." : "Policy evaluation recording. One rollout does not represent every seed."}</p>
        <a className="lineage-results-link" href={backendAsset(video)} download><Download size={13} />Download rollout</a>
      </> : <div className="lineage-results-empty"><PlayCircle size={24} /><strong>{videoFailed ? "Recording could not be played" : "No recorded rollout"}</strong><p>{videoFailed ? "The saved video is missing or could not be decoded. Retry evidence or open the full run." : draft ? "A rollout will appear here when this experiment has a saved recording." : session?.artifacts?.video_status === "pending" ? "The rollout is being recorded. Refresh evidence when it is ready." : session?.artifacts?.video_error || "This run has no saved video. Performance values alone do not provide a recording."}</p>{videoFailed && <Button size="sm" variant="outline" onClick={() => setRevision(v => v + 1)}>Retry recording</Button>}</div>}
      {session?.artifacts?.model_url && <a className="lineage-results-link" href={backendAsset(session.artifacts.model_url)} download><Download size={13} />Download trained model</a>}
    </section>
    {!draft && <section className="lineage-inspector__section">
      <h3>Learning curve</h3>
      {rewards.length ? <>
        <div role="region" aria-label="Training reward curve" className="lineage-reward-chart">
          <ResponsiveContainer width="100%" height={170}><LineChart data={chart} margin={{ top: 8, right: 8, bottom: 4, left: -22 }}>
            <CartesianGrid stroke="hsl(var(--border))" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="episode" type="number" domain={[1, Math.max(2, rewards.at(-1)!.episode)]} tick={{ fontSize: 11 }} minTickGap={30} />
            <YAxis tick={{ fontSize: 11 }} domain={['auto', 'auto']} />
            <Tooltip contentStyle={{ background: 'hsl(var(--card))', borderColor: 'hsl(var(--border))', fontSize: 11 }} labelFormatter={value => `Episode ${value}`} />
            <Line name="Episode reward" type="linear" dataKey="reward" stroke="hsl(var(--primary))" strokeWidth={1.5} dot={rewards.length === 1} isAnimationActive={false} />
          </LineChart></ResponsiveContainer>
        </div>
        <p className="lineage-muted">Episode → reward · {rewards.length.toLocaleString()} recorded episodes · mean {numeric(mean, 1)}{stride > 1 ? ` · ${chart.length} evenly sampled chart points` : ""}</p>
      </> : <p className="lineage-muted">No episode reward history was saved for this run.</p>}
    </section>}
    {policy && <section className="lineage-inspector__section">
      <h3>{evaluation ? "Latest policy evaluation" : "Policy promotion record"}</h3>
      {evaluation ? <>
        <p className="lineage-evidence-value"><strong>{numeric(evaluation.mean_return, 1)}</strong><small>mean episode return</small></p>
        <p className="lineage-muted">{`Success rate: ${numeric(evaluation.success_rate * 100)}% · ${evaluation.episodes?.length ?? 0} completed seeds · evaluated ${new Date(evaluation.evaluated_at).toLocaleString()}`}</p>
      </> : policy.latest_revision?.evaluation ? <>
        <p className="lineage-evidence-value"><strong>{numeric(policy.latest_revision.evaluation.estimate, 1)}</strong><small>promotion estimate</small></p>
        <p className="lineage-muted">{`Gate: ${gateLabel(policy.latest_revision.evaluation.gate_decision)} · ${policy.latest_revision.evaluation.completed_seeds ?? "—"} seeds · historical promotion evidence`}</p>
      </> : <p className="lineage-muted">No evaluation was recorded when this policy was promoted.</p>}
      <Link className="lineage-results-link" to={`/policies/${policy.id}`}>Open policy evidence →</Link>
    </section>}
    {!draft && (node.session_id || node.source_policy_id) && <section className="lineage-inspector__section"><Button size="sm" variant="outline" onClick={() => setRevision(v => v + 1)}><RefreshCw size={13} />Refresh evidence</Button></section>}
  </div>;
}
