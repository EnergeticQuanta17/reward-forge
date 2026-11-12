import { useDocumentTitle } from "@/hooks/use-document-title";
import { StudyEvidence } from "@/components/runs/StudyEvidence";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Box,
  CheckCircle2,
  CircleAlert,
  Code2,
  Download,
  FileArchive,
  FlaskConical,
  GitBranch,
  LockKeyhole,
  PackageCheck,
  PlayCircle,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Terminal,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { backendAsset } from "@/lib/backend";
import {
  getPolicy,
  listPolicyEvaluations,
  policyBundleUrl,
  PolicyArtifact,
  ReproducedEvaluation,
  runPolicyEvaluation,
} from "./policy-artifact-data";
import "./policy-artifacts.css";

function DetailMetric({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <div className="policy-detail-metric"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>;
}

function ContractRow({ label, value, note }: { label: string; value: string; note?: string }) {
  return <div className="policy-contract-row"><span>{label}</span><strong>{value}</strong>{note ? <small>{note}</small> : null}</div>;
}

function humanizeFailure(label: string | null): string {
  if (!label) return "Failed";
  const words = label.replace(/_/g, " ");
  return `${words.charAt(0).toUpperCase()}${words.slice(1)}`;
}

export default function PolicyDetail() {
  const { policyId = "" } = useParams();
  const [policy, setPolicy] = useState<PolicyArtifact | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [evaluations, setEvaluations] = useState<ReproducedEvaluation[]>([]);
  const [evaluating, setEvaluating] = useState(false);
  const [evaluationError, setEvaluationError] = useState("");
  useDocumentTitle(policy?.name ?? "Policy");

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    getPolicy(policyId, controller.signal)
      .then(async (artifact) => {
        setPolicy(artifact);
        const reproduced = await listPolicyEvaluations(policyId, controller.signal).catch(() => []);
        setEvaluations(reproduced);
      })
      .catch((requestError) => {
        if (requestError instanceof DOMException && requestError.name === "AbortError") return;
        setError(requestError instanceof Error ? requestError.message : "This policy could not be loaded.");
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [policyId]);

  if (loading) {
    return <main className="policy-page"><div className="policy-empty policy-detail-state"><RefreshCw className="animate-spin" /><strong>Loading policy evidence</strong><span>Reading the selected revision and compatibility contract.</span></div></main>;
  }

  if (!policy || error) {
    return (
      <main className="policy-page">
        <div className="policy-empty policy-detail-state">
          <CircleAlert />
          <h1>Policy not found</h1>
          <span>{error || `Policy ${policyId} not found`}</span>
          <Button asChild variant="outline"><Link to="/policies"><ArrowLeft />Back to Policy Library</Link></Button>
        </div>
      </main>
    );
  }

  const revision = policy.latest_revision;
  const evaluation = revision?.evaluation;
  const microduck = Boolean(policy.environment?.id?.startsWith("Microduck"));
  const ci = evaluation?.confidence_interval;
  const interval =
    ci?.lower != null && ci?.upper != null
      ? `${ci.lower.toFixed(microduck ? 2 : 1)} – ${ci.upper.toFixed(microduck ? 2 : 1)}`
      : "—";
  const reproduced = evaluations[0];
  const threshold = evaluation?.threshold ?? 0;
  const latestCheckFailed = !microduck && reproduced && reproduced.mean_return < reproduced.threshold;
  const locallyTrained = revision?.evidence_provenance === "local_training_evaluation";
  const humanoid = Boolean(policy.environment?.id?.startsWith("Humanoid"));
  const replayUrl = reproduced?.replay_url ?? revision?.preview?.replay_url;
  const protocol = evaluation?.protocol_revision ?? "forge-search-v1";
  const localStatus = (reproduced ? reproduced.mean_return >= reproduced.threshold : evaluation?.gate_decision === "passed") ? "Locally evaluated" : "Early checkpoint";

  const handleEvaluate = async () => {
    setEvaluating(true);
    setEvaluationError("");
    try {
      const seedSet = revision?.seed_set ?? [0];
      const result = await runPolicyEvaluation(policy.id, seedSet, threshold, revision?.run_plan?.evaluation?.max_steps ?? 500);
      setEvaluations((current) => [result, ...current.filter((item) => item.id !== result.id)]);
    } catch (requestError) {
      setEvaluationError(requestError instanceof Error ? requestError.message : "The evaluation could not be completed.");
    } finally {
      setEvaluating(false);
    }
  };

  return (
    <main className="policy-page policy-detail-page">
      <Link className="policy-back-link" to="/policies"><ArrowLeft />Policy Library</Link>

      <header className="policy-detail-header">
        <div className="policy-detail-header__copy">
          <div className="policy-badge-row">
            <span className="policy-badge policy-badge--private"><LockKeyhole />Private</span>
            <span className={`policy-badge ${microduck ? "policy-badge--private" : latestCheckFailed || evaluation?.gate_decision === "failed" ? "policy-badge--failed" : policy.verification_status === "exploratory" ? "policy-badge--private" : "policy-badge--verified"}`}>{microduck || policy.verification_status === "exploratory" ? <FlaskConical /> : latestCheckFailed ? <CircleAlert /> : <ShieldCheck />}{microduck ? revision.model.format === "microduck-residual-package" ? "Local remix · simulated" : "Imported · simulated" : locallyTrained ? localStatus : latestCheckFailed ? "Latest check failed" : policy.verification_status === "verified" ? "Evidence verified" : policy.verification_status === "exploratory" ? "Exploratory · not claim-ready" : "Reference record"}</span>
            <span className="policy-revision">Revision {revision.version}</span>
          </div>
          <h1>{policy.name}</h1>
          <p>{policy.task_summary}</p>
          <div className="policy-detail-actions">
            <Button asChild><a href={policyBundleUrl(policy.id)} download><Download />Download bundle</a></Button>
            {!humanoid && !microduck && <Button asChild variant="outline"><Link to={`/experiments?forkPolicy=${policy.id}`}><GitBranch />Fork experiment</Link></Button>}
            {revision.upstream && <Button asChild variant="outline"><a href={revision.upstream.url} target="_blank" rel="noreferrer">Original policies <ArrowRight /></a></Button>}
          </div>
        </div>
        <div className="policy-detail-header__media">
          {replayUrl ? <video controls playsInline preload="metadata" src={backendAsset(replayUrl)} poster={revision.preview?.thumbnail_url ? backendAsset(revision.preview.thumbnail_url) : undefined} aria-label="Recorded policy evaluation" /> : <div className="policy-detail-media-empty"><PlayCircle /><strong>No recorded policy rollout attached</strong><span>Run the fixed evaluation suite below to generate replay evidence when recording is available.</span></div>}
          <div className={`policy-replay-caption${latestCheckFailed ? " policy-replay-caption--failed" : ""}`}>{latestCheckFailed ? <CircleAlert /> : <CheckCircle2 />}<span><strong>{latestCheckFailed ? "Failed recorded evaluation" : reproduced?.replay_url ? "Recorded evaluation" : "Replay unavailable"}</strong><small>{policy.environment.id} · latest result shown below</small></span></div>
        </div>
      </header>

      <section className="policy-detail-evidence" aria-labelledby="policy-evidence-title">
        <div className="policy-section__heading">
          <div><span className="policy-eyebrow">Promotion basis</span><h2 id="policy-evidence-title">Evaluation evidence</h2></div>
          <p>{microduck ? "Five seeded CPU rehearsals use the official MuJoCo model and BAM XL330 actuators. Upright fraction measures posture, not skill completion. The gate remains inconclusive; these previews do not certify physical-robot performance." : locallyTrained ? "This checkpoint was trained and evaluated locally in MuJoCo. The recording shows the first declared seed. A reward gate does not certify a reliable real-world skill." : latestCheckFailed ? "This historical promotion result conflicts with the latest checkpoint check below. Use the latest result when judging this policy." : policy.verification_status === "verified" ? "This revision was registered from a server-recorded evaluation with complete seed coverage." : "This reference record contains a client-submitted historical evaluation summary. Re-evaluate it below to inspect the checkpoint."}</p>
        </div>
        <div className="policy-detail-metrics">
          <DetailMetric label="Primary metric" value={evaluation?.estimate != null ? evaluation.estimate.toFixed(1) : "—"} detail={evaluation?.primary_metric ? evaluation.primary_metric.replace(/_/g, " ") : "return"} />
          <DetailMetric label={microduck ? "Observed seed range" : "95% confidence interval"} value={interval} detail={microduck ? "Minimum – maximum posture fraction" : ci?.level != null ? `Level ${(ci.level * 100).toFixed(0)}%` : "Declared before evaluation"} />
          <DetailMetric label={microduck ? "Posture diagnostic" : "Success threshold"} value={evaluation?.threshold != null ? `≥${evaluation.threshold.toFixed(microduck ? 2 : 0)}` : "—"} detail={microduck ? "Not a task-success gate" : "Declared before evaluation"} />
          <DetailMetric label="Seed coverage" value={`${evaluation?.completed_seeds ?? "—"} / ${evaluation?.planned_seeds ?? "—"}`} detail={revision?.seed_set?.join(", ") ?? "None"} />
          <DetailMetric label="Gate decision" value={evaluation?.gate_decision ? evaluation.gate_decision.charAt(0).toUpperCase() + evaluation.gate_decision.slice(1) : "Unrecorded"} detail={protocol} />
        </div>
      </section>

      <section className="policy-reproduction" aria-labelledby="policy-reproduction-title">
        <div className="policy-reproduction__intro">
          <div>
            <span className="policy-eyebrow">Live checkpoint verification</span>
            <h2 id="policy-reproduction-title">Re-evaluate checkpoint</h2>
            <p>Runs the native checkpoint once per fixed seed with deterministic actions. This new result stays separate from the historical evaluation above.</p>
          </div>
          <Button onClick={handleEvaluate} disabled={evaluating}>
            {evaluating ? <RefreshCw className="animate-spin" /> : <PlayCircle />}
            {evaluating ? "Running evaluation…" : `Run ${revision?.seed_set?.length ?? 1}-seed evaluation`}
          </Button>
        </div>

        <div className="policy-protocol-strip">
          <span><strong>Protocol</strong> {protocol}</span>
          <span><strong>Evaluation seeds</strong> {revision?.seed_set?.join(", ") ?? "0"}</span>
          <span><strong>{microduck ? "Diagnostic" : "Pass rule"}</strong> {microduck ? "upright fraction" : "return"} ≥ {evaluation?.threshold != null ? evaluation.threshold.toFixed(microduck ? 2 : 0) : "0"}</span>
          <span><strong>Episode cap</strong> {revision?.run_plan?.evaluation?.max_steps ?? 500} steps</span>
        </div>

        {evaluationError ? <div className="policy-compiler__error" role="alert"><CircleAlert />{evaluationError}</div> : null}

        {reproduced ? (
          <div className="policy-reproduction__results">
            <div className="policy-reproduction__summary">
              <DetailMetric label="Re-evaluated mean" value={reproduced.mean_return.toFixed(1)} detail="Across this exact seed suite" />
              <DetailMetric label={microduck ? "Posture diagnostic rate" : "Success rate"} value={`${Math.round(reproduced.success_rate * 100)}%`} detail={`${reproduced.episodes.filter((episode) => episode.success).length} of ${reproduced.episodes.length} episodes ${microduck ? "met posture threshold" : "passed"}`} />
              <DetailMetric label={microduck ? "Posture losses" : "Failures observed"} value={String(Object.values(reproduced.failure_histogram).reduce((sum, count) => sum + count, 0))} detail={microduck ? "Diagnostic; not a skill-success verdict" : "Categorized from terminal state"} />
            </div>
            <div className="policy-episode-list" aria-label="Episode outcomes">
              {reproduced.episodes.map((episode) => (
                <article className="policy-episode" key={episode.seed}>
                  <div><span>Seed {episode.seed}</span><strong>{episode.return.toFixed(1)} return</strong></div>
                  <div><span>Episode length</span><strong>{episode.length} steps</strong></div>
                  <div><span>{microduck ? "Posture" : "Outcome"}</span><strong className={episode.success ? "is-success" : "is-failure"}>{episode.success ? microduck ? "Retained" : "Success" : humanizeFailure(episode.failure_label)}</strong></div>
                  {episode.replay_url ? <a href={backendAsset(episode.replay_url)} target="_blank" rel="noreferrer">Open replay <ArrowRight /></a> : null}
                  {episode.trajectory_url && <a href={backendAsset(episode.trajectory_url)} download>Recorded trajectory <Download /></a>}
                </article>
              ))}
            </div>
          </div>
        ) : (
          <div className="policy-reproduction__empty"><PlayCircle /><div><strong>No checkpoint re-evaluation yet</strong><span>Run the fixed suite to see every seed, return, episode length, and failure reason.</span></div></div>
        )}

        <div className="policy-cli-callout">
          <Terminal />
          <div><strong>Headless checkpoint re-evaluation</strong><code>python -m scripts.rl_studio reevaluate --bundle {policy.slug}-v{revision.version}.zip --output reevaluated.json</code></div>
        </div>
      </section>

      <section className="policy-detail-panel">
        <h2>Execution identity</h2>
        <p className="text-sm text-muted-foreground">Evaluation seeds describe episodes from this checkpoint. They do not establish training variability. Checkpoint re-evaluation does not retrain the learner.</p>
        <ContractRow label="Training seed" value={String(revision?.execution_identity?.effective_parameters?.seed ?? revision?.run_plan?.training?.seed ?? "Unrecorded")} />
        <ContractRow label="Actual training steps" value={String(revision?.execution_identity?.actual_timesteps ?? "Unrecorded")} />
        <ContractRow label="Checkpoint digest" value={revision?.source?.checkpoint_digest ?? "Unrecorded"} />
        <ContractRow label="Source identity" value={revision?.execution_start?.source?.identity_sha256 ?? "Legacy revision only; dirty source not captured"} />
        {revision?.execution_start?.source?.dirty && <p>Source includes uncommitted changes preserved in the evidence export.</p>}
      </section>
      {revision?.reward_terms && revision.reward_terms.length > 0 && (
        <section className="policy-detail-panel" aria-labelledby="forge-terms-title">
          <div className="policy-detail-panel__heading">
            <Sparkles className="size-4 text-primary" />
            <div>
              <span className="policy-eyebrow">Reward Forge Provenance</span>
              <h2 id="forge-terms-title">Discovered Reward Function</h2>
            </div>
          </div>
          <p className="text-xs text-muted-foreground">
            Base reward mode: <code>{revision.base_reward_mode || "replace"}</code>
            {revision.provenance?.forge_id && ` · Forge run ${revision.provenance.forge_id}`}
          </p>
          <div className="overflow-x-auto mt-2">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-border/70 text-muted-foreground">
                  <th className="py-1.5 px-2">Term Name</th>
                  <th className="py-1.5 px-2">Formula Expression</th>
                  <th className="py-1.5 px-2">Weight</th>
                  <th className="py-1.5 px-2">Intent</th>
                </tr>
              </thead>
              <tbody>
                {revision.reward_terms.map((term: { name: string; expression: string; weight: number; intent?: string | null }, idx: number) => (
                  <tr key={idx} className="border-b border-border/40 font-mono">
                    <td className="py-1.5 px-2 font-semibold text-primary">{term.name}</td>
                    <td className="py-1.5 px-2 bg-muted/30 rounded">{term.expression}</td>
                    <td className="py-1.5 px-2">{term.weight}</td>
                    <td className="py-1.5 px-2 font-sans text-muted-foreground">{term.intent || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      {revision?.source?.study_id && <StudyEvidence studyId={revision.source.study_id} />}
      <div className="policy-detail-columns">
        <section className="policy-detail-panel" aria-labelledby="policy-lineage-title">
          <div className="policy-detail-panel__heading"><GitBranch /><div><span className="policy-eyebrow">Reproducibility</span><h2 id="policy-lineage-title">Lineage</h2></div></div>
          <div className="policy-contract-list">
            <ContractRow label="Source experiment" value={revision?.source?.experiment_id ?? "—"} />
            <ContractRow label="Source run" value={revision?.source?.run_id ?? "—"} />
            <ContractRow label="Checkpoint" value={revision?.source?.checkpoint_path ?? "—"} />
            <ContractRow label="Config hash" value={revision?.source?.config_hash ?? "—"} />
            <ContractRow label="Git revision" value={revision?.source?.git_revision ?? "—"} />
            <ContractRow label="Reward revision" value={revision?.source?.reward_revision ?? "—"} />
          </div>
        </section>

        <section className="policy-detail-panel" aria-labelledby="policy-runtime-title">
          <div className="policy-detail-panel__heading"><Code2 /><div><span className="policy-eyebrow">Execution contract</span><h2 id="policy-runtime-title">Runtime compatibility</h2></div></div>
          <div className="policy-contract-list">
            {microduck && <ContractRow label="Training provenance" value={revision.model.format === "microduck-residual-package" ? `Local residual PPO · ${revision.run_plan?.training?.total_timesteps?.toLocaleString() ?? "Unrecorded"} steps` : "Imported Pollen Robotics weights"} note={revision.model.format === "microduck-residual-package" ? "Frozen upstream ONNX base; no demonstrated improvement over the base policy. No paired baseline result is available for this revision." : "Local work covers integration, seeded simulation evaluation, recording, and packaging."} />}
            <ContractRow label="Native format" value={microduck ? revision.model.format === "microduck-residual-package" ? "ONNX base + SB3 residual package" : "Microduck ONNX package" : revision.model.format === "rl-studio-sb3-package" ? "RL Studio SB3 package" : "Stable-Baselines3 ZIP"} note={`${revision.model.framework} ${revision.model.framework_version}`} />
            <ContractRow label="ONNX" value={revision.compatibility.onnx_status === "exported" ? "ONNX exported" : "ONNX not exported"} note={microduck ? "Official ONNX includes normalization. Local residuals are simulation-only." : "Stable-Baselines3 ZIP remains the native format."} />
            {revision.upstream && <><ContractRow label="Upstream revision" value={revision.upstream.revision} /><ContractRow label="Upstream file" value={revision.upstream.file} /><ContractRow label="Policy license" value={revision.upstream.license} /></>}
            {revision.compatibility.runtimes.map((runtime) => <ContractRow key={runtime} label="Compatible runtime" value={runtime} />)}
          </div>
        </section>
      </div>

      <div className="policy-detail-columns policy-detail-columns--lower">
        <section className="policy-detail-panel" aria-labelledby="policy-io-title">
          <div className="policy-detail-panel__heading"><Box /><div><span className="policy-eyebrow">Model interface</span><h2 id="policy-io-title">Spaces and normalization</h2></div></div>
          <div className="policy-contract-list">
            <ContractRow label="Observation" value={revision.spaces.observation} />
            <ContractRow label="Action" value={revision.spaces.action} note={revision.spaces.action_meanings.join(" · ")} />
            <ContractRow label="Observation normalization" value={revision.normalization.observations} />
            <ContractRow label="Reward normalization" value={revision.normalization.rewards} />
            <ContractRow label="Action scaling" value={revision.normalization.actions} />
          </div>
        </section>

        <section className="policy-detail-panel" aria-labelledby="policy-bundle-title">
          <div className="policy-detail-panel__heading"><FileArchive /><div><span className="policy-eyebrow">Portable output</span><h2 id="policy-bundle-title">Reproducibility bundle</h2></div></div>
          <ul className="policy-bundle-list">
            {revision.bundle.contents.map((item) => <li key={item}><PackageCheck />{item}</li>)}
          </ul>
          <div className="policy-limitations">
            <strong><CircleAlert />Known limitations</strong>
            <ul>{revision.known_limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>
          </div>
        </section>
      </div>

      <footer className="policy-detail-footer">
        <span>Policy <strong>{policy.id}</strong> · revision <strong>{revision.id}</strong></span>
        {!humanoid && !microduck && <Link to={`/experiments?forkPolicy=${policy.id}`}>Use this lineage in a new experiment <ArrowRight /></Link>}
      </footer>
    </main>
  );
}
