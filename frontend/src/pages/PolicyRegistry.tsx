import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, CircleAlert, FileArchive, Filter, FlaskConical, PlayCircle, RefreshCw, Search } from "lucide-react";
import { Button } from "@/components/ui/button";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { backendAsset } from "@/lib/backend";
import { listPolicies, listPolicyCandidates, PolicyArtifact, PolicyCandidate } from "./policy-artifact-data";
import { gateLabel } from "./policy-evidence";
import { PlannedHumanoidSkills } from "./PlannedHumanoidSkills";

const PAGE_SIZE = 12;

function useDebounced(value: string): string {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), 250);
    return () => window.clearTimeout(timer);
  }, [value]);
  return debounced;
}

function PolicyRow({ policy }: { policy: PolicyArtifact }) {
  const evaluation = policy.latest_revision.evaluation;
  const preview = policy.latest_revision.preview;
  const verified = policy.verification_status === "verified";
  const latestEvaluation = preview?.evaluation;
  const locallyTrained = policy.latest_revision.evidence_provenance === "local_training_evaluation";
  const microduck = policy.environment.id.startsWith("Microduck");
  const gateBadge = latestEvaluation
    ? gateLabel(latestEvaluation.gate_decision)
    : verified ? "Server evaluated" : "Reference record";
  const status = microduck ? policy.latest_revision.model.format === "microduck-residual-package" ? "Local remix · simulated" : "Imported · simulated" : locallyTrained ? (latestEvaluation?.gate_decision ?? evaluation?.gate_decision) === "passed" ? "Locally evaluated" : "Early checkpoint" : gateBadge;
  return <article className="policy-registry-row">
    <div className="policy-registry-row__media" aria-label={`Rollout preview for ${policy.name}`}>
      {preview?.replay_url ? <video autoPlay muted loop playsInline preload="metadata"
        poster={preview.thumbnail_url ? backendAsset(preview.thumbnail_url) : undefined} src={backendAsset(preview.replay_url)} aria-label={`${policy.name} recorded rollout`} />
        : preview?.thumbnail_url ? <img src={backendAsset(preview.thumbnail_url)} alt={`${policy.name} rollout thumbnail`} loading="lazy" />
          : <div className="policy-registry-row__media-empty"><PlayCircle aria-hidden="true" /><span>Preview unavailable</span></div>}
      <span className="policy-registry-row__media-label">{status}</span>
    </div>
    <div className="policy-registry-row__main">
      <div className="policy-registry-row__title"><h3><Link to={`/policies/${policy.id}`} aria-label={`Open ${policy.name}`}>{policy.name}</Link></h3><ArrowRight aria-hidden="true" /></div>
      {microduck && <p>{policy.latest_revision.model.format === "microduck-residual-package" ? `Local residual experiment · ${policy.latest_revision.run_plan?.training?.total_timesteps?.toLocaleString() ?? "Unrecorded"} PPO steps · no demonstrated improvement over the frozen base.` : "Pollen Robotics pretrained weights · local integration and simulation evaluation."}</p>}
      <div className="policy-registry-row__tags"><span>{policy.environment.id}</span><span>{policy.algorithm.id} · v{policy.latest_revision.version}</span></div>
    </div>
  </article>;
}

function CandidateRow({ candidate }: { candidate: PolicyCandidate }) {
  const estimate = candidate.evaluation?.estimate;
  const source = candidate.source;
  return <li className="policy-candidate-row">
    <div className="policy-candidate-row__icon" aria-hidden="true"><FlaskConical /></div>
    <div className="policy-candidate-row__main">
      <strong>{candidate.environment?.id ?? source?.environment_id ?? "Saved checkpoint"} · {candidate.algorithm?.id ?? source?.algorithm_name ?? "Policy"}</strong>
      <span>Run {candidate.run_id} · {candidate.evaluation?.completed_seeds ?? 0} / {candidate.evaluation?.planned_seeds ?? "—"} evaluation seeds</span>
    </div>
    <div className="policy-candidate-row__outcome"><span className={`policy-candidate-status policy-candidate-status--${candidate.status}`}>{gateLabel(candidate.status)}</span><small>{typeof estimate === "number" ? `Mean return ${estimate.toFixed(1)}` : "Result pending"}</small></div>
    <Link to={`/policies?candidate=${encodeURIComponent(candidate.id)}`} aria-label={`Review candidate from ${candidate.run_id}`}>Review <ArrowRight /></Link>
  </li>;
}

export function PolicyRegistry({ refreshToken, onTotalChange }: { refreshToken: number; onTotalChange: (total: number) => void }) {
  const [query, setQuery] = useState("");
  const [collection, setCollection] = useState<"humanoid" | "microduck" | "baseline" | "all" | "planned">("humanoid");
  // Humanoid skills lead the page, but an empty humanoid tab should not hide other saved policies.
  const autoSwitched = useRef(false);
  const debouncedQuery = useDebounced(query);
  const [environment, setEnvironment] = useState("");
  const [verification, setVerification] = useState<"" | "verified" | "reference">("");
  const [sort, setSort] = useState<"recent" | "name" | "performance">("recent");
  const [offset, setOffset] = useState(0);
  const [policies, setPolicies] = useState<PolicyArtifact[]>([]);
  const [environments, setEnvironments] = useState<string[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [filtersOpen, setFiltersOpen] = useState(false);
  // Totals per collection, so pills only appear when they would actually split the list.
  const [familyTotals, setFamilyTotals] = useState<Record<string, number> | null>(null);
  // Total with no search/filter applied; filters are only worth showing for longer lists.
  const [baseTotal, setBaseTotal] = useState<number | null>(null);

  const [candidateQuery, setCandidateQuery] = useState("");
  const debouncedCandidateQuery = useDebounced(candidateQuery);
  const [candidateStatus, setCandidateStatus] = useState("");
  const [candidateOffset, setCandidateOffset] = useState(0);
  const [candidates, setCandidates] = useState<PolicyCandidate[]>([]);
  const [candidateTotal, setCandidateTotal] = useState(0);
  const [candidateLoading, setCandidateLoading] = useState(true);
  const visibleEnvironments = environments.filter(item => collection === "humanoid" ? item.startsWith("Humanoid") : collection === "microduck" ? item.startsWith("Microduck") : collection === "baseline" ? !item.startsWith("Humanoid") && !item.startsWith("Microduck") : true);
  const [candidateError, setCandidateError] = useState("");
  const [candidateFiltersOpen, setCandidateFiltersOpen] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    const families = ["humanoid", "microduck", "baseline"] as const;
    Promise.all(families.map((family) => listPolicies({ family, latest_per_skill: family !== "baseline", limit: 1 }, controller.signal).then((page) => page.total).catch(() => 0)))
      .then((totals) => { if (!controller.signal.aborted) setFamilyTotals(Object.fromEntries(families.map((family, index) => [family, totals[index]]))); });
    return () => controller.abort();
  }, [refreshToken]);

  useEffect(() => { setOffset(0); }, [debouncedQuery, environment, verification, sort, collection]);
  useEffect(() => { setCandidateOffset(0); }, [debouncedCandidateQuery, candidateStatus]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    listPolicies({ query: debouncedQuery, environment, verification, sort, family: collection === "humanoid" || collection === "microduck" || collection === "baseline" ? collection : "", latest_per_skill: collection === "humanoid" || collection === "microduck", limit: PAGE_SIZE, offset }, controller.signal)
      .then((page) => { if (collection === "humanoid" && page.total === 0 && !autoSwitched.current && !debouncedQuery && !environment && !verification) { autoSwitched.current = true; setCollection("all"); return; } autoSwitched.current = true; setPolicies(page.items); setTotal(page.total); if (page.facets) setEnvironments(page.facets.environments); if (!debouncedQuery && !environment && !verification) { onTotalChange(page.total); setBaseTotal(page.total); } })
      .catch((reason) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setError(reason instanceof Error ? reason.message : "The policy registry could not be loaded.");
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [debouncedQuery, environment, verification, sort, offset, refreshToken, retry, onTotalChange, collection]);

  useEffect(() => {
    const controller = new AbortController();
    setCandidateLoading(true);
    setCandidateError("");
    listPolicyCandidates({ query: debouncedCandidateQuery, status: candidateStatus, limit: PAGE_SIZE, offset: candidateOffset }, controller.signal)
      .then((page) => { setCandidates(page.items); setCandidateTotal(page.total); })
      .catch((reason) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setCandidateError(reason instanceof Error ? reason.message : "Evaluation candidates could not be loaded.");
      })
      .finally(() => { if (!controller.signal.aborted) setCandidateLoading(false); });
    return () => controller.abort();
  }, [debouncedCandidateQuery, candidateStatus, candidateOffset, refreshToken, retry]);

  const nonEmptyFamilies = familyTotals ? Object.values(familyTotals).filter((count) => count > 0).length : 0;
  // Only offer collections that hold something. "Planned skills" is roadmap content and always
  // has items, so the group is always shown; "All policies" only appears when it adds a view.
  const showCollectionPills = true;
  const showAllPill = nonEmptyFamilies !== 1;
  const filtersActive = Boolean(query || environment || verification);
  const showFilters = filtersActive || (baseTotal ?? total) > 6;
  const candidateFiltersActive = Boolean(candidateQuery || candidateStatus);
  const showCandidateFilters = candidateFiltersActive || candidateTotal > 6;

  return <>
    <section className="policy-section policy-registry" aria-labelledby="registered-policies-title">
      <div className="policy-section__heading policy-registry__heading">
        <div><h2 id="registered-policies-title">{collection === "humanoid" ? "Humanoid skills" : collection === "microduck" ? "Microduck skills" : collection === "baseline" ? "Baseline policies" : collection === "planned" ? "Planned applications" : "Saved policies"} {collection !== "planned" && <span className="policy-count">{total}</span>}</h2></div>
        {!IS_PUBLIC_MODE && <Button asChild><Link to="/dashboard">Train a policy <ArrowRight className="ml-2 size-4" /></Link></Button>}
      </div>
      {showCollectionPills && <div className="policy-collection-tabs" role="group" aria-label="Policy collections">
        {([ ["humanoid", "Humanoid skills"], ["microduck", "Microduck"], ["baseline", "Baselines"], ["all", "All policies"], ["planned", "Planned skills"] ] as const).filter(([value]) => (value === "all" ? showAllPill : value === "planned" || (familyTotals?.[value] ?? 0) > 0) || value === collection).map(([value, label]) => <button type="button" key={value} aria-pressed={collection === value} onClick={() => { setCollection(value); setEnvironment(""); setOffset(0); }}>{label}</button>)}
      </div>}
      {collection === "planned" ? <PlannedHumanoidSkills /> : <>
      {showFilters && <div className={`policy-registry__toolbar${filtersOpen ? " policy-registry__toolbar--open" : ""}`}>
        <label className="policy-registry__search"><Search aria-hidden="true" /><span className="sr-only">Search saved policies</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search names, tasks, environments…" /></label>
        <button className="policy-registry__filter-toggle" type="button" aria-expanded={filtersOpen} onClick={() => setFiltersOpen((value) => !value)}><Filter aria-hidden="true" /> Filters {environment || verification ? "· active" : ""}</button>
        <label className="policy-registry__filter-field"><span>Environment</span><select value={environment} onChange={(event) => setEnvironment(event.target.value)}><option value="">All environments</option>{visibleEnvironments.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
        <label className="policy-registry__filter-field"><span>Evidence</span><select value={verification} onChange={(event) => setVerification(event.target.value as "" | "verified" | "reference")}><option value="">All evidence</option><option value="verified">Server evaluated</option><option value="reference">Local & reference</option></select></label>
        <label className="policy-registry__filter-field"><span>Sort</span><select value={sort} onChange={(event) => setSort(event.target.value as "recent" | "name" | "performance")}><option value="recent">Recently updated</option><option value="name">Name A–Z</option><option value="performance">Highest mean return</option></select></label>
      </div>}
      {error ? <div className="policy-service-state policy-service-state--offline" role="alert"><CircleAlert /><div><strong>Policy service unavailable</strong><span>{IS_PUBLIC_MODE ? "The policy list could not be loaded right now. Try again in a moment." : "Promotion is disabled until the local backend reconnects. No artifact will be stored only in this page."}</span></div><Button variant="outline" onClick={() => setRetry((value) => value + 1)}><RefreshCw />Retry</Button></div>
      : loading ? <div className="policy-empty"><RefreshCw className="animate-spin" /><strong>Loading saved policies</strong></div>
      : policies.length ? <div className="policy-registry__list">{policies.map((policy) => <PolicyRow key={policy.id} policy={policy} />)}</div>
      : <div className="policy-empty"><FileArchive /><strong>{query || environment || verification ? "No policies match these filters" : collection === "humanoid" ? "No humanoid checkpoints yet" : "No registered policies yet"}</strong><span>{query || environment || verification ? "Try a broader search or clear the filters." : IS_PUBLIC_MODE ? "Policies appear here once a Reward Forge run has produced one. Browse the finished runs to see what has been learned so far." : collection === "humanoid" ? "Locally trained humanoid policies will appear here with their actual recorded rollouts." : "Promote a Reward Forge winner, or save and evaluate a training checkpoint."}</span>{query || environment || verification ? <Button variant="outline" onClick={() => { setQuery(""); setEnvironment(""); setVerification(""); }}>Clear filters</Button> : IS_PUBLIC_MODE ? <Button asChild variant="outline"><Link to="/forge">See Forge runs</Link></Button> : collection === "humanoid" ? <Button asChild variant="outline"><Link to="/dashboard">Open Training Studio</Link></Button> : <Button asChild variant="outline"><Link to="/forge">Open Reward Forge</Link></Button>}</div>}
      {!error && total > PAGE_SIZE && <div className="policy-pager"><span>Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}</span><div><Button variant="outline" disabled={offset === 0 || loading} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Previous</Button><Button variant="outline" disabled={offset + PAGE_SIZE >= total || loading} onClick={() => setOffset(offset + PAGE_SIZE)}>Next</Button></div></div>}
      </>}
    </section>

    {!IS_PUBLIC_MODE && <section className="policy-section policy-candidate-inbox" aria-labelledby="evaluated-checkpoints-title">
      <div className="policy-section__heading"><div><h2 id="evaluated-checkpoints-title">Evaluated checkpoints <span className="policy-count">{candidateTotal}</span></h2></div><p>Passed candidates can become reusable policies. Failed runs stay available for comparison.</p></div>
      {showCandidateFilters && <div className={`policy-registry__toolbar policy-registry__toolbar--candidates${candidateFiltersOpen ? " policy-registry__toolbar--open" : ""}`}>
        <label className="policy-registry__search"><Search aria-hidden="true" /><span className="sr-only">Search evaluated checkpoints</span><input value={candidateQuery} onChange={(event) => setCandidateQuery(event.target.value)} placeholder="Search run or environment…" /></label>
        <button className="policy-registry__filter-toggle" type="button" aria-expanded={candidateFiltersOpen} onClick={() => setCandidateFiltersOpen((value) => !value)}><Filter /> Results {candidateStatus ? "· active" : ""}</button>
        <label className="policy-registry__filter-field"><span>Result</span><select value={candidateStatus} onChange={(event) => setCandidateStatus(event.target.value)}><option value="">All results</option><option value="eligible">Eligible</option><option value="failed">Did not pass</option><option value="inconclusive">Exploratory</option><option value="running">Running</option></select></label>
      </div>}
      {candidateError ? <div className="policy-service-state policy-service-state--offline" role="alert"><CircleAlert /><div><strong>Evaluations unavailable</strong><span>{candidateError}</span></div><Button variant="outline" onClick={() => setRetry((value) => value + 1)}><RefreshCw />Retry</Button></div>
      : candidateLoading ? <div className="policy-empty"><RefreshCw className="animate-spin" /><strong>Loading evaluations</strong></div>
      : candidates.length ? <ul className="policy-candidate-list">{candidates.map((candidate) => <CandidateRow key={candidate.id} candidate={candidate} />)}</ul>
      : <div className="policy-empty"><FlaskConical /><strong>{candidateQuery || candidateStatus ? "No evaluations match these filters" : "No evaluated checkpoints yet"}</strong><span>{candidateQuery || candidateStatus ? "Try a broader search." : "Save a checkpoint in Training Studio and evaluate it across declared seeds."}</span></div>}
      {!candidateError && candidateTotal > PAGE_SIZE && <div className="policy-pager"><span>Showing {candidateOffset + 1}–{Math.min(candidateOffset + PAGE_SIZE, candidateTotal)} of {candidateTotal}</span><div><Button variant="outline" disabled={candidateOffset === 0 || candidateLoading} onClick={() => setCandidateOffset(Math.max(0, candidateOffset - PAGE_SIZE))}>Previous</Button><Button variant="outline" disabled={candidateOffset + PAGE_SIZE >= candidateTotal || candidateLoading} onClick={() => setCandidateOffset(candidateOffset + PAGE_SIZE)}>Next</Button></div></div>}
    </section>}
  </>;
}
