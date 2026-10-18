import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { API_BASE, backendAsset } from "@/lib/backend";

type Summary = {
  estimate: number | null; confidence_interval: { lower: number; upper: number } | null;
  independent_training_runs: number; planned_training_runs: number; evaluation_episodes: number;
  failed_training_seeds: number[]; missing_training_seeds: number[]; incomplete_training_seeds: number[];
  comparable: boolean; claim_ready: boolean; issues: string[];
  robustness?: Record<string, Summary>; scenarios?: Record<string, Summary>;
  difference_from_baseline?: { comparable: boolean; estimate: number | null; confidence_interval: { lower: number; upper: number } | null; paired_training_seeds: number };
  recovery?: { training_seed: number; evaluation_seed: number; recovered: boolean | null; disturbance_reached: boolean | null; recovery_time_seconds: number | null }[];
};
type Study = { study_id: string; purpose: string; status: string; claim_ready: boolean };
type Run = { condition: string; training_seed: number; status: string; error?: string; checkpoint_sha256?: string;
  actual_timesteps?: number; training_steps_per_second?: number; execution_start?: { source?: { identity_sha256?: string; dirty?: boolean; git_revision?: string } } };
type Report = Study & { plan: { training_seeds: number[]; steps: number; validation: { seeds: number[] }; test: { seeds: number[] } };
  conditions: Record<string, Summary>; runs: Run[];
  test_report?: { conditions: Record<string, Summary>; selection: { selected_condition: string } } | null };
const format = (value: number | null | undefined) => value != null && Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "Unavailable";

export function StudyEvidence({ studyId }: { studyId?: string }) {
  const [studies, setStudies] = useState<Study[]>([]);
  const [selected, setSelected] = useState(studyId ?? "");
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_BASE}/api/studies`, { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error("Study evidence could not be loaded.");
      return response.json();
    }).then(data => setStudies(data.studies)).catch(err => { if (!controller.signal.aborted) setError(String(err.message)); });
    return () => controller.abort();
  }, [refresh]);
  useEffect(() => {
    if (!selected) return;
    const controller = new AbortController();
    setLoading(true); setReport(null); setError("");
    fetch(`${API_BASE}/api/studies/${encodeURIComponent(selected)}`, { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error("The selected study is unavailable.");
      return response.json();
    }).then(setReport).catch(err => { if (!controller.signal.aborted) setError(String(err.message)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [selected, refresh]);
  return <section className="rounded-xl border bg-card p-5 my-5" aria-label="Independent training evidence">
    <h2 className="text-lg font-semibold">Independent training comparison</h2>
    <p className="text-sm text-muted-foreground mt-1">Evaluation episodes are averaged within each checkpoint. Uncertainty is computed across independent training seeds.</p>
    <div className="flex flex-wrap gap-2 my-3">{studies.map(study => <Button key={study.study_id} variant={selected === study.study_id ? "secondary" : "outline"} size="sm" onClick={() => setSelected(study.study_id)}>Open {study.study_id}</Button>)}<Button variant="ghost" size="sm" onClick={() => setRefresh(v => v + 1)}>Refresh studies</Button></div>
    {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
    {loading && <p role="status">Loading study evidence…</p>}
    {!studies.length && !error && <p className="text-sm text-muted-foreground">No saved study reports yet. A single checkpoint’s evaluations do not measure training variability.</p>}
    {report && <>
      <p className="font-medium">{report.purpose === "smoke" ? "Smoke study · no improvement claim" : report.claim_ready ? "Predeclared runs and held-out evaluations complete" : "Complete-study claim unavailable"}</p>
      <p className="text-sm text-muted-foreground my-2">{report.plan.steps.toLocaleString()} requested steps per training seed · training seeds {report.plan.training_seeds.join(", ")} · validation seeds {report.plan.validation.seeds.join(", ")} · held-out seeds {report.plan.test.seeds.join(", ")}</p>
      <div className="overflow-x-auto"><table className="w-full text-sm text-left"><caption className="text-left py-2 font-medium">Validation scenarios · native episode return</caption><thead><tr><th className="p-2">Condition</th><th className="p-2">Training runs</th><th className="p-2">Mean / 95% interval</th><th className="p-2">Standing seconds</th><th className="p-2">Fall rate</th><th className="p-2">Completion rate</th><th className="p-2">Control effort</th></tr></thead><tbody>
        {Object.entries(report.conditions).map(([name, summary]) => <tr key={name} className="border-t align-top"><td className="p-2 font-medium">{name.replace(/_/g, " ")}</td><td className="p-2"><p>{summary.independent_training_runs} / {summary.planned_training_runs} independent training seeds</p><small>{summary.evaluation_episodes} evaluation episodes</small>{summary.failed_training_seeds.length > 0 && <p className="text-destructive">Failed training seeds: {summary.failed_training_seeds.join(", ")}</p>}{summary.missing_training_seeds.length > 0 && <p>Missing: {summary.missing_training_seeds.join(", ")}</p>}{summary.incomplete_training_seeds?.length > 0 && <p>In progress: {summary.incomplete_training_seeds.join(", ")}</p>}</td><td className="p-2"><p>{format(summary.estimate)}</p><small>{summary.confidence_interval ? `${format(summary.confidence_interval.lower)} – ${format(summary.confidence_interval.upper)}` : "Insufficient independent runs for an interval"}</small>{summary.difference_from_baseline?.comparable && <p className="text-xs mt-2">Δ baseline: {format(summary.difference_from_baseline.estimate)} · paired {summary.difference_from_baseline.paired_training_seeds} training seeds{summary.difference_from_baseline.confidence_interval ? ` · 95% interval ${format(summary.difference_from_baseline.confidence_interval.lower)} – ${format(summary.difference_from_baseline.confidence_interval.upper)}` : ""}</p>}{summary.issues.map(issue => <p key={issue} className="text-destructive">{issue}</p>)}</td><td className="p-2">{format(summary.robustness?.standing_duration_seconds?.estimate)}</td><td className="p-2">{format(summary.robustness?.fell?.estimate)}</td><td className="p-2">{format(summary.robustness?.task_completed?.estimate)}</td><td className="p-2">{format(summary.robustness?.control_effort_integral?.estimate)}</td></tr>)}
      </tbody></table></div>
      <p className="text-xs text-muted-foreground mt-2">Recovery requires 20 healthy steps with torso tilt ≤ 0.3 radians and lateral velocity within 0.25 m/s of its pre-push mean. Missing recovery times retain unrecovered episodes.</p>
      <p className="text-xs text-muted-foreground mt-2">Percentile bootstrap resamples whole trained policies. Small samples may understate uncertainty. Control effort is squared actuator commands integrated over time, not energy. Standing completion means healthy survival through the declared horizon.</p>
      {Object.entries(report.conditions).map(([name, summary]) => <details key={name} className="border-t mt-3 py-2"><summary className="cursor-pointer">{name.replace(/_/g, " ")} · controlled scenarios and recovery</summary><div className="overflow-x-auto"><table className="w-full text-sm text-left"><thead><tr><th className="p-2">Scenario</th><th className="p-2">Return</th><th className="p-2">Standing seconds</th><th className="p-2">Fall rate</th></tr></thead><tbody>{Object.entries(summary.scenarios ?? {}).map(([scenario, result]) => <tr key={scenario}><td className="p-2">{scenario}</td><td className="p-2">{format(result.estimate)}</td><td className="p-2">{format(result.robustness?.standing_duration_seconds?.estimate)}</td><td className="p-2">{format(result.robustness?.fell?.estimate)}</td></tr>)}</tbody></table></div>{summary.scenarios?.push?.recovery?.map(item => <p className="text-xs py-1" key={`${item.training_seed}-${item.evaluation_seed}`}>Training seed {item.training_seed} · evaluation seed {item.evaluation_seed} · {item.recovered ? `posture and velocity recovery in ${format(item.recovery_time_seconds)}s` : item.disturbance_reached ? "did not recover" : "terminated before disturbance"}</p>)}</details>)}
      <details className="border-t mt-3 py-2"><summary className="cursor-pointer">Every run · source, checkpoint, actual steps and incidents</summary>{report.runs.map(run => <article className="my-3 text-xs space-y-1" key={`${run.condition}-${run.training_seed}`}><strong>{run.condition.replace(/_/g, " ")} · training seed {run.training_seed} · {run.status}</strong>{run.error && <p className="text-destructive">{run.error}</p>}<p>Actual steps: {format(run.actual_timesteps)} · throughput: {format(run.training_steps_per_second)} steps/s</p><p className="break-all">Checkpoint: {run.checkpoint_sha256 ?? "No saved checkpoint"}</p><p className="break-all">Source: {run.execution_start?.source?.identity_sha256 ?? "Unrecorded"} · {run.execution_start?.source?.dirty ? "includes uncommitted source changes" : "source state recorded"}</p></article>)}</details>
      {report.test_report ? <div className="mt-3"><h3 className="font-semibold">Untouched test scenarios</h3><p className="text-sm">Selected on validation: {report.test_report.selection.selected_condition.replace(/_/g, " ")}</p>{Object.entries(report.test_report.conditions).map(([name, summary]) => <p className="text-sm" key={name}>{name.replace(/_/g, " ")}: {format(summary.estimate)} native return{summary.confidence_interval ? ` · 95% interval ${format(summary.confidence_interval.lower)} – ${format(summary.confidence_interval.upper)}` : ""}</p>)}</div> : <p className="text-sm mt-3">Test scenarios remain sealed until training completes and validation selection is frozen.</p>}
      <div className="flex gap-4 mt-4 text-sm"><a className="underline" href={backendAsset(`/api/studies/${encodeURIComponent(report.study_id)}/bundle`)}>Export study evidence</a><Link className="underline" to="/policies">Open checkpoints in Policy Library</Link></div>
      <p className="text-xs text-muted-foreground mt-2">Checkpoint replay does not reproduce training. Simulation results do not establish physical robot performance.</p>
    </>}
  </section>;
}
