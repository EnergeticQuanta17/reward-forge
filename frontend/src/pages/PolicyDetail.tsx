import { useDocumentTitle } from "@/hooks/use-document-title";
import { StudyEvidence } from "@/components/runs/StudyEvidence";
import { useEffect, useState, type ReactNode } from "react";
import { Link, useParams } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  ChevronRight,
  CircleAlert,
  Download,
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
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { API_BASE, backendAsset } from "@/lib/backend";
import { verdictFrom, fmtSigned, fmtValue } from "./forge/forge-verdict";
import type { FitnessSpec } from "./forge/forge-data";
import {
  getPolicy,
  listPolicyEvaluations,
  policyBundleUrl,
  PolicyArtifact,
  ReproducedEvaluation,
  runPolicyEvaluation,
} from "./policy-artifact-data";
import { gateLabel } from "./policy-evidence";
import "./policy-artifacts.css";

function DetailMetric({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <div className="policy-detail-metric"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>;
}

function ContractRow({ label, value, note }: { label: string; value: string; note?: string }) {
  return <div className="policy-contract-row"><span>{label}</span><strong>{value}</strong>{note ? <small>{note}</small> : null}</div>;
}

function PolicyDisclosure({ id, title, hint, defaultOpen = false, children }: { id: string; title: string; eyebrow?: string; hint?: string; defaultOpen?: boolean; children: ReactNode }) {
  return (
    <details className="policy-disclosure" open={defaultOpen}>
      <summary>
        <ChevronRight className="policy-disclosure__chevron" aria-hidden />
        <span className="policy-disclosure__titles">
          <h2 id={id}>{title}</h2>
        </span>
        {hint ? <span className="policy-disclosure__hint">{hint}</span> : null}
      </summary>
      <div className="policy-disclosure__body">{children}</div>
    </details>
  );
}

function sentenceCase(text: string): string {
  return text ? `${text.charAt(0).toUpperCase()}${text.slice(1)}` : text;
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
  const [forgeVideo, setForgeVideo] = useState<{ video: string; poster: string | null } | null>(null);
  useDocumentTitle(policy?.name ?? "Policy");

  // UI fallback: a Forge-promoted policy without a preview still has the source candidate's rollout.
  const forgeIdForVideo = policy?.latest_revision?.provenance?.forge_id;
  const candidateIdForVideo = policy?.latest_revision?.provenance?.candidate_id;
  const needsForgeVideo = Boolean(forgeIdForVideo && candidateIdForVideo && !policy?.latest_revision?.preview?.replay_url);
  useEffect(() => {
    if (!needsForgeVideo) return;
    const controller = new AbortController();
    fetch(`${API_BASE}/api/forge/${forgeIdForVideo}`, { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : null))
      .then((forge) => {
        const cand = forge?.candidates?.find((c: { id: string }) => c.id === candidateIdForVideo);
        const video = cand?.evaluation?.video_url;
        const frames: string[] = cand?.evaluation?.keyframe_urls ?? [];
        if (video) setForgeVideo({ video, poster: frames.length ? frames[Math.floor(frames.length / 2)] : null });
      })
      .catch(() => undefined);
    return () => controller.abort();
  }, [needsForgeVideo, forgeIdForVideo, candidateIdForVideo]);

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
    return <div className="policy-page"><div className="policy-empty policy-detail-state"><RefreshCw className="animate-spin" /><strong>Loading policy evidence</strong><span>Reading the selected revision and compatibility contract.</span></div></div>;
  }

  if (!policy || error) {
    return (
      <div className="policy-page">
        <div className="policy-empty policy-detail-state">
          <CircleAlert />
          <h1>Policy not found</h1>
          <span>{error || `Policy ${policyId} not found`}</span>
          <Button asChild variant="outline"><Link to="/policies"><ArrowLeft />Back to Policy Library</Link></Button>
        </div>
      </div>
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
  const replayUrl = reproduced?.replay_url ?? revision?.preview?.replay_url ?? forgeVideo?.video ?? null;
  const posterUrl = reproduced?.replay_url ? null : revision?.preview?.thumbnail_url ?? (revision?.preview?.replay_url ? null : forgeVideo?.poster) ?? null;
  const replayCaption = latestCheckFailed ? "Failed recorded evaluation" : reproduced?.replay_url ? "Recorded evaluation" : replayUrl ? (revision?.provenance?.forge_id ? "Recorded during Reward Forge search" : "Recorded evaluation") : "Replay unavailable";
  const replaySource = reproduced?.replay_url ? "latest checkpoint check" : replayUrl ? "deterministic rollout of this checkpoint" : "";
  const protocol = evaluation?.protocol_revision ?? "forge-search-v1";
  const forgeRun = revision?.provenance?.forge_id;
  const modelFormat = revision?.model?.format;
  const hasCheckpoint = Boolean(revision?.source?.checkpoint_path);
  const runtimes = revision?.compatibility?.runtimes ?? [];
  const limitations = revision?.known_limitations ?? [];
  const metricDigits = (value: number) => (microduck || Math.abs(value) < 10 ? 2 : 1);
  // Headline numbers for the hero. Forge promotions show winner vs default from the run's own
  // validation block; other policies show their recorded primary metric. Nothing is derived.
  const forgeVerdict = revision?.validation_summary
    ? verdictFrom(revision.validation_summary, revision.fitness as Partial<FitnessSpec> | null)
    : null;
  const heroStats: { label: string; value: string; note?: string; primary?: boolean }[] = [];
  let heroVerdict: { text: string; tone: "good" | "warn" } | null = null;
  if (forgeVerdict && forgeVerdict.winner != null && forgeVerdict.baseline != null) {
    heroStats.push({ label: "This policy's reward", value: fmtValue(forgeVerdict.winner, forgeVerdict.unit), note: forgeVerdict.metricName ?? undefined, primary: true });
    heroStats.push({ label: "Default reward", value: fmtValue(forgeVerdict.baseline, forgeVerdict.unit), note: "Built-in environment reward" });
    if (forgeVerdict.diff != null) heroStats.push({ label: "Difference", value: fmtSigned(forgeVerdict.diff, forgeVerdict.unit), note: forgeVerdict.seeds != null ? `${forgeVerdict.seeds} training seeds each` : undefined });
    if (forgeVerdict.kind) {
      const on = forgeVerdict.metricName ? ` on ${forgeVerdict.metricName.toLowerCase()}` : "";
      const text = forgeVerdict.kind === "better" ? `Beat the default reward${on}.` : forgeVerdict.kind === "worse" ? `The default reward did better${on}.` : `No clear difference from the default reward${on}.`;
      heroVerdict = { text, tone: forgeVerdict.kind === "better" ? "good" : "warn" };
    }
  } else if (evaluation?.estimate != null) {
    heroStats.push({ label: evaluation.primary_metric ? sentenceCase(evaluation.primary_metric.replace(/_/g, " ")) : "Primary metric", value: evaluation.estimate.toFixed(metricDigits(evaluation.estimate)), primary: true });
    if (evaluation.threshold != null) heroStats.push({ label: microduck ? "Posture diagnostic" : "Target", value: `≥ ${evaluation.threshold.toFixed(metricDigits(evaluation.threshold))}` });
    if (evaluation.completed_seeds != null) heroStats.push({ label: "Seeds", value: `${evaluation.completed_seeds} of ${evaluation.planned_seeds ?? "—"}` });
  }
  const evidenceHint = [
    evaluation?.estimate != null ? `Metric ${evaluation.estimate.toFixed(metricDigits(evaluation.estimate))}` : null,
    evaluation?.completed_seeds != null ? `${evaluation.completed_seeds}/${evaluation.planned_seeds ?? "—"} seeds` : null,
    evaluation?.gate_decision ? `gate: ${gateLabel(evaluation.gate_decision).toLowerCase()}` : null,
  ].filter(Boolean).join(" · ");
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

  const openAll = (open: boolean) =>
    document.querySelectorAll<HTMLDetailsElement>("details.policy-disclosure").forEach((d) => {
      d.open = open;
    });

  return (
    <div className="policy-page policy-detail-page">
      <Link className="policy-back-link" to="/policies"><ArrowLeft />Policy Library</Link>

      <div className="policy-detail-header">
        <div className="policy-detail-header__copy">
          <div className="policy-badge-row">
            {!IS_PUBLIC_MODE && <span className="policy-badge policy-badge--private"><LockKeyhole />Private</span>}
            <span className={`policy-badge ${microduck ? "policy-badge--private" : latestCheckFailed || evaluation?.gate_decision === "failed" ? "policy-badge--failed" : policy.verification_status === "exploratory" ? "policy-badge--private" : "policy-badge--verified"}`}>{microduck || policy.verification_status === "exploratory" ? <FlaskConical /> : latestCheckFailed ? <CircleAlert /> : <ShieldCheck />}{microduck ? modelFormat === "microduck-residual-package" ? "Local remix · simulated" : "Imported · simulated" : locallyTrained ? localStatus : latestCheckFailed ? "Latest check failed" : policy.verification_status === "verified" ? "Evidence verified" : policy.verification_status === "exploratory" ? "Exploratory" : "Reference record"}</span>
            <span className="policy-revision">Revision {revision.version}</span>
          </div>
          <h1 className="font-heading text-2xl font-semibold tracking-tight text-foreground [overflow-wrap:anywhere] [text-wrap:balance] sm:text-[1.75rem]">{policy.name}</h1>
          <p className="policy-detail-goal" title={policy.task_summary}>{policy.task_summary}</p>

          {heroStats.length > 0 && (
            <div className="policy-hero" aria-label="Headline result">
              {heroVerdict && <p className={`policy-hero__verdict policy-hero__verdict--${heroVerdict.tone}`}>{heroVerdict.tone === "good" ? <CheckCircle2 /> : <CircleAlert />}{heroVerdict.text}</p>}
              <div className="policy-hero__stats">
                {heroStats.map((stat) => (
                  <div key={stat.label} className={`policy-hero__stat${stat.primary ? " policy-hero__stat--primary" : ""}`}>
                    <span>{stat.label}</span>
                    <strong>{stat.value}</strong>
                    {stat.note ? <small title={stat.note}>{stat.note}</small> : null}
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="policy-detail-actions">
            <Button asChild><a href={policyBundleUrl(policy.id)} download><Download />Download bundle</a></Button>
            {!IS_PUBLIC_MODE && !humanoid && !microduck && <Button asChild variant="outline"><Link to={`/experiments?forkPolicy=${policy.id}`}><GitBranch />Fork experiment</Link></Button>}
            {forgeRun && <Button asChild variant="ghost"><Link to={`/forge/${forgeRun}`}><Sparkles />Forge report</Link></Button>}
            {revision.upstream && <Button asChild variant="outline"><a href={revision.upstream.url} target="_blank" rel="noreferrer">Original policies <ArrowRight /></a></Button>}
          </div>
        </div>
        <div className="policy-detail-header__media">
          {replayUrl ? <video controls playsInline preload="metadata" src={backendAsset(replayUrl)} poster={posterUrl ? backendAsset(posterUrl) : undefined} aria-label="Recorded policy evaluation" /> : <div className="policy-detail-media-empty"><PlayCircle /><strong>No recorded policy rollout attached</strong><span>{IS_PUBLIC_MODE ? "This policy has no recorded video." : "Run the fixed evaluation suite below to generate replay evidence when recording is available."}</span></div>}
          <div className={`policy-replay-caption${latestCheckFailed ? " policy-replay-caption--failed" : ""}`}>{latestCheckFailed ? <CircleAlert /> : replayUrl ? <CheckCircle2 /> : <PlayCircle />}<span><strong>{replayCaption}</strong><small>{policy.environment.id}{replaySource ? ` · ${replaySource}` : ""}</small></span></div>
        </div>
      </div>

      <div className="policy-details-toolbar">
        <h2>Details</h2>
        <div>
          <button type="button" onClick={() => openAll(true)}>Expand all</button>
          <span aria-hidden>·</span>
          <button type="button" onClick={() => openAll(false)}>Collapse all</button>
        </div>
      </div>

      <div className="policy-disclosure-group">
        <PolicyDisclosure id="policy-evidence-title" title="Evaluation evidence" eyebrow="Promotion basis" hint={evidenceHint}>
          <p className="policy-disclosure__lead">{microduck ? "Five seeded CPU rehearsals use the official MuJoCo model and BAM XL330 actuators. Upright fraction measures posture, not skill completion. The result is exploratory; these previews do not certify physical-robot performance." : locallyTrained ? "This checkpoint was trained and evaluated locally in MuJoCo. The recording shows the first declared seed. A reward gate does not certify a reliable real-world skill." : latestCheckFailed ? "This historical promotion result conflicts with the latest checkpoint check below. Use the latest result when judging this policy." : forgeRun ? `Promoted from Reward Forge run ${forgeRun}. The primary metric is the run contract's fitness measured under ${protocol}, not a server-gated evaluation, so this record is exploratory.` : policy.verification_status === "verified" ? "This revision was registered from a server-recorded evaluation with complete seed coverage." : "This reference record contains a client-submitted historical evaluation summary. Re-evaluate it below to inspect the checkpoint."}</p>
          <div className="policy-detail-metrics">
            <DetailMetric label="Primary metric" value={evaluation?.estimate != null ? evaluation.estimate.toFixed(metricDigits(evaluation.estimate)) : "Not recorded"} detail={evaluation?.primary_metric ? evaluation.primary_metric.replace(/_/g, " ") : "No evaluation recorded"} />
            <DetailMetric label={microduck ? "Observed seed range" : "95% confidence interval"} value={interval} detail={microduck ? "Minimum – maximum posture fraction" : ci?.level != null ? `Level ${(ci.level * 100).toFixed(0)}%` : "Declared before evaluation"} />
            <DetailMetric label={microduck ? "Posture diagnostic" : "Success threshold"} value={evaluation?.threshold != null ? `≥${evaluation.threshold.toFixed(metricDigits(evaluation.threshold))}` : "Not recorded"} detail={microduck ? "Not a task-success gate" : "Declared before evaluation"} />
            <DetailMetric label="Seed coverage" value={`${evaluation?.completed_seeds ?? "—"} / ${evaluation?.planned_seeds ?? "—"}`} detail={`${evaluation?.evaluation_episodes != null ? `${evaluation.evaluation_episodes} evaluation episodes · ` : ""}seeds ${revision?.seed_set?.join(", ") || "not recorded"}`} />
            <DetailMetric label="Gate decision" value={evaluation?.gate_decision ? gateLabel(evaluation.gate_decision) : "Unrecorded"} detail={protocol} />
          </div>
        </PolicyDisclosure>

        <PolicyDisclosure id="policy-reproduction-title" title="Re-evaluate checkpoint" eyebrow="Live checkpoint verification" hint={reproduced ? `Latest: ${reproduced.mean_return.toFixed(1)} mean · ${Math.round(reproduced.success_rate * 100)}% success` : hasCheckpoint ? "Not run yet" : "No checkpoint file"} defaultOpen={Boolean(latestCheckFailed)}>
          <div className="policy-reproduction">
            <div className="policy-reproduction__intro">
              <p>Runs the native checkpoint once per fixed seed with deterministic actions. This new result stays separate from the historical evaluation above.</p>
              {!IS_PUBLIC_MODE && <Button onClick={handleEvaluate} disabled={evaluating || !hasCheckpoint} title={hasCheckpoint ? undefined : "This revision records no checkpoint file"}>
                {evaluating ? <RefreshCw className="animate-spin" /> : <PlayCircle />}
                {evaluating ? "Running evaluation…" : `Run ${revision?.seed_set?.length ?? 1}-seed evaluation`}
              </Button>}
            </div>

            <div className="policy-protocol-strip">
              <span><strong>Protocol</strong> {protocol}</span>
              <span><strong>Evaluation seeds</strong> {revision?.seed_set?.join(", ") ?? "0"}</span>
              <span><strong>{microduck ? "Diagnostic" : "Pass rule"}</strong> {microduck ? "upright fraction" : "return"} ≥ {evaluation?.threshold != null ? evaluation.threshold.toFixed(microduck ? 2 : 0) : "0"}</span>
              <span><strong>Episode cap</strong> {revision?.run_plan?.evaluation?.max_steps ?? 500} steps</span>
            </div>

            {!hasCheckpoint ? <p className="policy-reproduction__note">This revision records no checkpoint file, so it cannot be re-evaluated here.</p> : forgeRun ? <p className="policy-reproduction__note">Re-evaluation measures the environment's native episode return. The Reward Forge fitness threshold above is a different metric and is not comparable.</p> : null}
            {evaluationError && !IS_PUBLIC_MODE ? <div className="policy-compiler__error" role="alert"><CircleAlert />{evaluationError}</div> : null}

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
              <div className="policy-reproduction__empty"><PlayCircle /><div><strong>No checkpoint re-evaluation yet</strong><span>{IS_PUBLIC_MODE ? "No re-evaluation has been recorded for this checkpoint." : "Run the fixed suite to see every seed, return, episode length, and failure reason."}</span></div></div>
            )}

            <div className="policy-cli-callout">
              <Terminal />
              <div><strong>Headless checkpoint re-evaluation</strong><code>python -m scripts.rl_studio reevaluate --bundle {policy.slug}-v{revision.version}.zip --output reevaluated.json</code></div>
            </div>
          </div>
        </PolicyDisclosure>

        {revision?.reward_terms && revision.reward_terms.length > 0 && (
          <PolicyDisclosure id="forge-terms-title" title="Discovered reward function" eyebrow="Reward Forge provenance" hint={`${revision.reward_terms.length} terms · ${revision.base_reward_mode || "replace"} mode`}>
            <p className="policy-disclosure__lead">
              Base reward mode: <code>{revision.base_reward_mode || "replace"}</code>
              {revision.provenance?.forge_id && <> · Forge run <Link to={`/forge/${revision.provenance.forge_id}`}>{revision.provenance.forge_id}</Link></>}
            </p>
            <div className="policy-terms-table">
              <table>
                <thead>
                  <tr>
                    <th>Term</th>
                    <th>Expression</th>
                    <th className="is-num">Weight</th>
                    <th>Intent</th>
                  </tr>
                </thead>
                <tbody>
                  {revision.reward_terms.map((term: { name: string; expression: string; weight: number; intent?: string | null }, idx: number) => (
                    <tr key={idx}>
                      <td className="is-name">{term.name}</td>
                      <td className="is-expr"><code>{term.expression}</code></td>
                      <td className="is-num">{term.weight}</td>
                      <td className="is-intent">{term.intent || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </PolicyDisclosure>
        )}

        <PolicyDisclosure id="policy-lineage-title" title="Lineage" eyebrow="Reproducibility" hint={IS_PUBLIC_MODE ? (forgeRun ? "Discovered by Reward Forge" : undefined) : forgeRun ? `Forge run ${forgeRun}` : revision?.source?.run_id ? `Run ${revision.source.run_id}` : undefined}>
          <div className="policy-contract-list policy-disclosure__card">
            {forgeRun && !IS_PUBLIC_MODE && <ContractRow label="Reward Forge run" value={forgeRun} note={revision.provenance?.candidate_id ? `Candidate ${revision.provenance.candidate_id}` : undefined} />}
            <ContractRow label="Source experiment" value={revision?.source?.experiment_id ?? "—"} />
            <ContractRow label="Source run" value={revision?.source?.run_id ?? "—"} />
            <ContractRow label="Checkpoint" value={revision?.source?.checkpoint_path ?? "—"} />
            <ContractRow label="Config hash" value={revision?.source?.config_hash ?? "—"} />
            <ContractRow label="Git revision" value={revision?.source?.git_revision ?? "—"} />
            <ContractRow label="Reward revision" value={revision?.source?.reward_revision ?? "—"} />
          </div>
          <h3 className="policy-disclosure__subhead">Execution identity</h3>
          <p className="policy-disclosure__lead">Evaluation seeds describe episodes from this checkpoint. They do not establish training variability. Checkpoint re-evaluation does not retrain the learner.</p>
          <div className="policy-contract-list policy-disclosure__card">
            <ContractRow label="Training seed" value={String(revision?.execution_identity?.effective_parameters?.seed ?? revision?.run_plan?.training?.seed ?? "Unrecorded")} />
            <ContractRow label="Actual training steps" value={String(revision?.execution_identity?.actual_timesteps ?? "Unrecorded")} />
            <ContractRow label="Checkpoint digest" value={revision?.source?.checkpoint_digest || "Unrecorded"} />
            <ContractRow label="Source identity" value={revision?.execution_start?.source?.identity_sha256 ?? "Legacy revision only; dirty source not captured"} />
          </div>
          {revision?.execution_start?.source?.dirty && <p className="policy-disclosure__lead">Source includes uncommitted changes preserved in the evidence export.</p>}
        </PolicyDisclosure>

        <PolicyDisclosure id="policy-runtime-title" title="Runtime compatibility" eyebrow="Execution contract" hint={modelFormat ? (modelFormat === "stable-baselines3-zip" ? "Stable-Baselines3 ZIP" : modelFormat) : "No model package recorded"}>
          <div className="policy-contract-list policy-disclosure__card">
            {microduck && <ContractRow label="Training provenance" value={modelFormat === "microduck-residual-package" ? `Local residual PPO · ${revision.run_plan?.training?.total_timesteps?.toLocaleString() ?? "Unrecorded"} steps` : "Imported Pollen Robotics weights"} note={modelFormat === "microduck-residual-package" ? "Frozen upstream ONNX base; no demonstrated improvement over the base policy. No paired baseline result is available for this revision." : "Local work covers integration, seeded simulation evaluation, recording, and packaging."} />}
            <ContractRow label="Native format" value={!modelFormat ? "Not recorded" : microduck ? modelFormat === "microduck-residual-package" ? "ONNX base + SB3 residual package" : "Microduck ONNX package" : modelFormat === "rl-studio-sb3-package" ? "RL Studio SB3 package" : "Stable-Baselines3 ZIP"} note={revision.model ? [revision.model.framework, revision.model.framework_version].filter(Boolean).join(" ") : "This revision records no model package."} />
            <ContractRow label="ONNX" value={!revision.compatibility?.onnx_status ? "Not recorded" : revision.compatibility.onnx_status === "exported" ? "ONNX exported" : "ONNX not exported"} note={microduck ? "Official ONNX includes normalization. Local residuals are simulation-only." : modelFormat ? "Stable-Baselines3 ZIP remains the native format." : undefined} />
            {revision.upstream && <><ContractRow label="Upstream revision" value={revision.upstream.revision} /><ContractRow label="Upstream file" value={revision.upstream.file} /><ContractRow label="Policy license" value={revision.upstream.license} /></>}
            {runtimes.length ? runtimes.map((runtime) => <ContractRow key={runtime} label="Compatible runtime" value={runtime} />) : <ContractRow label="Compatible runtime" value="Not recorded" />}
          </div>
          <h3 className="policy-disclosure__subhead">Spaces and normalization</h3>
          <div className="policy-contract-list policy-disclosure__card">
            <ContractRow label="Observation" value={revision.spaces?.observation ?? "Not recorded"} />
            <ContractRow label="Action" value={revision.spaces?.action ?? "Not recorded"} note={revision.spaces?.action_meanings?.length ? revision.spaces.action_meanings.join(" · ") : undefined} />
            <ContractRow label="Observation normalization" value={revision.normalization?.observations ?? "Not recorded"} />
            <ContractRow label="Reward normalization" value={revision.normalization?.rewards ?? "Not recorded"} />
            <ContractRow label="Action scaling" value={revision.normalization?.actions ?? "Not recorded"} />
          </div>
        </PolicyDisclosure>

        <PolicyDisclosure id="policy-bundle-title" title="Reproducibility bundle" eyebrow="Portable output" hint={`${limitations.length} known limitation${limitations.length === 1 ? "" : "s"}`}>
          {revision.bundle?.contents?.length ? (
            <ul className="policy-bundle-list">
              {revision.bundle.contents.map((item) => <li key={item}><PackageCheck />{item}</li>)}
            </ul>
          ) : <p className="policy-disclosure__lead">No bundle contents were declared for this revision. The download's manifest.json lists what it contains{hasCheckpoint ? "" : "; no checkpoint file is recorded"}.</p>}
          <div className="policy-limitations policy-disclosure__card">
            <strong><CircleAlert />Known limitations</strong>
            {limitations.length ? <ul>{limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul> : <ul><li>None recorded for this revision.</li></ul>}
          </div>
        </PolicyDisclosure>
      </div>

      {revision?.source?.study_id && <StudyEvidence studyId={revision.source.study_id} />}

      {!IS_PUBLIC_MODE && (
        <footer className="policy-detail-footer">
          <details className="policy-technical">
            <summary>Technical details</summary>
            <dl>
              <div><dt>Policy id</dt><dd>{policy.id}</dd></div>
              <div><dt>Revision id</dt><dd>{revision.id}</dd></div>
            </dl>
          </details>
          {!humanoid && !microduck && <Link to={`/experiments?forkPolicy=${policy.id}`}>Use this lineage in a new experiment <ArrowRight /></Link>}
        </footer>
      )}
    </div>
  );
}
