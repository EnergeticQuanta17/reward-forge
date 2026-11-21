import { useDocumentTitle } from "@/hooks/use-document-title";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  Braces,
  CircleAlert,
  LockKeyhole,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useToast } from "@/hooks/use-toast";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import {
  compileRunPlan,
  formatConfidence,
  getPolicyCandidate,
  PolicyCandidate,
  promoteEvaluatedCandidate,
  RunPlan,
  saveRunPlanForHandoff,
} from "./policy-artifact-data";
import { PolicyRegistry } from "./PolicyRegistry";
import { gateLabel } from "./policy-evidence";
import { CheckpointArchive } from "./CheckpointArchive";
import "./policy-artifacts.css";

function EvidenceMetric({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <div className="policy-metric"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>;
}

export default function PolicyLibrary() {
  useDocumentTitle("Policy Library");
  const { toast } = useToast();
  const [searchParams] = useSearchParams();
  const candidateId = searchParams.get("candidate");
  const [, setPolicyTotal] = useState(0);
  const [, setCheckpointTotal] = useState(0);
  const [registryVersion, setRegistryVersion] = useState(0);
  const [promoting, setPromoting] = useState(false);
  const [candidate, setCandidate] = useState<PolicyCandidate | null>(null);
  const [candidateError, setCandidateError] = useState("");
  const [registeredId, setRegisteredId] = useState("");
  const [policyName, setPolicyName] = useState("");
  const [taskSummary, setTaskSummary] = useState("");
  const [description, setDescription] = useState("Balance CartPole for at least 195 steps across five evaluation seeds.");
  const [compiling, setCompiling] = useState(false);
  const [compileError, setCompileError] = useState("");
  const [runPlan, setRunPlan] = useState<RunPlan | null>(null);

  useEffect(() => {
    if (!candidateId) {
      setCandidate(null);
      setCandidateError("");
      return;
    }
    const controller = new AbortController();
    setCandidate(null);
    setCandidateError("");
    getPolicyCandidate(candidateId, controller.signal)
      .then((result) => {
        setCandidate(result);
        setPolicyName(`${result.environment?.id ?? result.source?.environment_id ?? "Policy"} ${result.run_id}`);
        setTaskSummary(`Policy trained in ${result.run_id} and evaluated against ${result.evaluation?.protocol_revision ?? "the declared protocol"}.`);
      })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setCandidateError(error instanceof Error ? error.message : "The candidate could not be loaded.");
      });
    return () => controller.abort();
  }, [candidateId]);

  const handlePromote = async () => {
    if (!candidate || candidate.status !== "eligible") return;
    setPromoting(true);
    try {
      const slug = `${candidate.environment?.id ?? candidate.source?.environment_id ?? "policy"}-${candidate.run_id}-${candidate.id}`
        .toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
      const policy = await promoteEvaluatedCandidate({
        candidate_id: candidate.id,
        slug,
        name: policyName.trim(),
        task_summary: taskSummary.trim(),
      });
      setRegistryVersion((current) => current + 1);
      setRegisteredId(policy.id);
      toast({ title: "Policy promoted privately", description: `${policy.name} v${policy.latest_revision.version} is now registered.` });
    } catch (error) {
      toast({
        title: "Promotion did not complete",
        description: error instanceof Error ? error.message : "The policy service could not register this checkpoint.",
        variant: "destructive",
      });
    } finally {
      setPromoting(false);
    }
  };

  const handleCompile = async () => {
    setCompiling(true);
    setCompileError("");
    try {
      const compiled = await compileRunPlan(description);
      saveRunPlanForHandoff(compiled);
      setRunPlan(compiled);
    } catch (error) {
      setRunPlan(null);
      setCompileError(error instanceof Error ? error.message : "The description could not be compiled.");
    } finally {
      setCompiling(false);
    }
  };

  return (
    <div className={`policy-page${candidateId ? " policy-page--candidate" : ""}`}>
      <div className="policy-hero">
        <div>
          <h1 className="font-heading text-2xl font-semibold tracking-tight text-foreground sm:text-[1.75rem]">Policy Library</h1>
          <p>Watch a skill. Inspect the evidence. Take the policy.</p>
        </div>
      </div>

      {(!candidateId || IS_PUBLIC_MODE) && <PolicyRegistry refreshToken={registryVersion} onTotalChange={setPolicyTotal} />}

      {candidateId && !IS_PUBLIC_MODE && <section className="policy-section" aria-labelledby="promotion-candidates-title">
        <div className="policy-section__heading">
          <div><span className="policy-eyebrow">From a training run</span><h2 id="promotion-candidates-title">Review policy candidate</h2></div>
          <p>Registration requires evaluation recorded by the server against a saved checkpoint.</p>
        </div>
        {candidateError ? (
          <div className="policy-empty" role="alert"><CircleAlert /><strong>Candidate unavailable</strong><span>{candidateError}</span></div>
        ) : !candidate ? (
          <div className="policy-empty"><RefreshCw className="animate-spin" /><strong>Loading candidate evidence</strong></div>
        ) : (
          <article className="policy-candidate-review">
            <div className="policy-candidate-review__top">
              <div>
                <span className="policy-eyebrow">{candidate.status === "eligible" ? "Eligible for private registration" : `Evaluation: ${gateLabel(candidate.status).toLowerCase()}`}</span>
                <h3>{candidate.environment?.id ?? candidate.source?.environment_id ?? "Saved checkpoint"} · {candidate.algorithm?.id ?? candidate.source?.algorithm_name ?? "Policy"}</h3>
                <p>Source run <strong>{candidate.run_id}</strong> · checkpoint <strong>{candidate.checkpoint_id}</strong></p>
              </div>
              {!IS_PUBLIC_MODE && <span className="policy-badge policy-badge--private"><LockKeyhole />Private</span>}
            </div>
            {candidate.evaluation ? (
              <div className="policy-candidate-review__evidence">
                <EvidenceMetric label="Mean return" value={candidate.evaluation.estimate != null ? candidate.evaluation.confidence_interval ? formatConfidence(candidate.evaluation as Parameters<typeof formatConfidence>[0]) : candidate.evaluation.estimate.toFixed(1) : "—"} detail="Declared evaluation protocol" />
                <EvidenceMetric label="Seed coverage" value={`${candidate.evaluation.completed_seeds ?? 0} / ${candidate.evaluation.planned_seeds ?? "—"} seeds`} detail={candidate.evaluation.protocol_revision ?? "Protocol pending"} />
                <EvidenceMetric label="Gate" value={gateLabel(candidate.evaluation.gate_decision ?? candidate.status)} detail={candidate.evaluation.threshold != null ? `Threshold ${candidate.evaluation.threshold}` : "Threshold pending"} />
              </div>
            ) : <p>Evaluation results are still pending.</p>}
            {candidate.evaluation?.episodes?.length ? (
              <section className="policy-candidate-review__episodes" aria-labelledby="candidate-episode-title">
                <h4 id="candidate-episode-title">Episode evidence</h4>
                <ul>
                  {candidate.evaluation.episodes.map((episode) => (
                    <li key={episode.seed}>
                      <strong>Seed {episode.seed}</strong>
                      <span>Return {Number.isFinite(episode.return) ? episode.return.toFixed(1) : "—"}</span>
                      <span>{episode.success ? "Target met" : episode.failure_label?.replace(/_/g, " ") ?? "Target missed"}</span>
                    </li>
                  ))}
                </ul>
              </section>
            ) : null}
            {candidate.status === "eligible" ? (
              <div className="policy-candidate-review__form">
                <label htmlFor="candidate-policy-name">Policy name</label>
                <input id="candidate-policy-name" value={policyName} onChange={(event) => setPolicyName(event.target.value)} />
                <label htmlFor="candidate-task-summary">Task and intended use</label>
                <textarea id="candidate-task-summary" value={taskSummary} onChange={(event) => setTaskSummary(event.target.value)} rows={2} />
                {registeredId ? <Button asChild><Link to={`/policies/${registeredId}`}>Open registered policy <ArrowRight /></Link></Button> : <Button onClick={handlePromote} disabled={promoting || policyName.trim().length < 3 || taskSummary.trim().length < 10}>{promoting ? "Registering…" : "Register policy"}</Button>}
              </div>
            ) : <p className="policy-candidate-review__notice">{candidate.status === "failed" ? "This checkpoint did not meet the declared gate. Review the results or train another run." : candidate.gate?.reason ?? "Registration becomes available after the full evaluation passes."}</p>}
          </article>
        )}
      </section>}

      {(candidateId && !IS_PUBLIC_MODE) && <PolicyRegistry refreshToken={registryVersion} onTotalChange={setPolicyTotal} />}

      {!IS_PUBLIC_MODE && <details className="policy-advanced"><summary>Checkpoint archive & baseline experiment tools</summary>
      <CheckpointArchive onTotalChange={setCheckpointTotal} />

      <section className="policy-section policy-compiler" aria-labelledby="describe-behavior-title">
        <div className="policy-compiler__prompt">
          <span className="policy-eyebrow"><Sparkles /> Intent to canonical config</span>
          <h2 id="describe-behavior-title">Describe behavior</h2>
          <p>State the outcome in plain language. RL Studio turns it into an explicit plan you can inspect before anything trains.</p>
          <label htmlFor="behavior-description">Behavior description</label>
          <Textarea
            id="behavior-description"
            value={description}
            onChange={(event) => setDescription(event.target.value)}
            rows={4}
          />
          <div className="policy-compiler__prompt-footer">
            <span>Current scope: CartPole + DQN</span>
            <Button onClick={handleCompile} disabled={compiling || description.trim().length < 10}>
              {compiling ? <RefreshCw className="animate-spin" /> : <Braces />}
              {compiling ? "Compiling…" : "Compile run plan"}
            </Button>
          </div>
          {compileError ? <div className="policy-compiler__error" role="alert"><CircleAlert />{compileError}</div> : null}
        </div>

        <div className="policy-compiler__result">
          {runPlan ? (
            <>
              <div className="policy-compiler__result-heading">
                <div><span className="policy-eyebrow">Compiled result</span><h3>Review the canonical plan</h3></div>
                <code>{runPlan.config_hash}</code>
              </div>
              <div className="policy-plan-grid">
                <div><span>Environment</span><strong>{runPlan.environment.id}</strong><small>The simulator and observation/action spaces.</small></div>
                <div><span>Algorithm</span><strong>{runPlan.algorithm.id}</strong><small>The learning rule used for discrete left/right actions.</small></div>
                <div><span>Training budget</span><strong>{runPlan.training.total_timesteps.toLocaleString()} steps</strong><small>The maximum learning interactions before evaluation.</small></div>
                <div><span>Success rule</span><strong>Pass at {runPlan.evaluation.threshold.toFixed(0)} return</strong><small>One return point per balanced timestep.</small></div>
                <div className="policy-plan-grid__wide"><span>Reproduction seeds</span><strong>Seeds {runPlan.evaluation.seeds.join(", ")}</strong><small>The exact starting conditions used for deterministic comparison.</small></div>
              </div>
              <div className="policy-compiler__notices">
                <strong>What RL Studio inferred</strong>
                <ul>{runPlan.compiler_notices.map((notice) => <li key={notice}>{notice}</li>)}</ul>
              </div>
              <Button asChild><Link to={`/experiments?runPlan=${runPlan.config_hash}`}>Open experiment with this plan <ArrowRight /></Link></Button>
            </>
          ) : (
            <div className="policy-compiler__placeholder">
              <Braces />
              <strong>Your reviewable run plan appears here</strong>
              <span>You will see the environment, algorithm, budget, success rule, fixed seeds, and every compiler assumption.</span>
            </div>
          )}
        </div>
      </section>

      </details>}
    </div>
  );
}
