import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ArrowRight, CircleAlert, Download, FileArchive, RefreshCw, Search } from "lucide-react";
import { Button } from "@/components/ui/button";
import { checkpointDownloadUrl, evaluateSavedCheckpoint, listPolicyCheckpoints, SavedCheckpoint } from "./policy-artifact-data";

const PAGE_SIZE = 12;

function formatSize(bytes: number): string {
  return bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export function CheckpointArchive({ onTotalChange }: { onTotalChange: (total: number) => void }) {
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [items, setItems] = useState<SavedCheckpoint[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [evaluating, setEvaluating] = useState("");
  const [evaluationError, setEvaluationError] = useState("");

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedQuery(query), 250);
    return () => window.clearTimeout(timer);
  }, [query]);
  useEffect(() => { setOffset(0); }, [debouncedQuery]);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    listPolicyCheckpoints({ query: debouncedQuery, limit: PAGE_SIZE, offset }, controller.signal)
      .then((page) => {
        setItems(page.items);
        setTotal(page.total);
        if (!debouncedQuery) onTotalChange(page.total);
      })
      .catch((reason) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setError(reason instanceof Error ? reason.message : "Stored checkpoints could not be loaded.");
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [debouncedQuery, offset, retry, onTotalChange]);

  const evaluate = async (checkpoint: SavedCheckpoint) => {
    if (!checkpoint.checkpoint_id) return;
    setEvaluating(checkpoint.filename);
    setEvaluationError("");
    try {
      const candidate = await evaluateSavedCheckpoint(checkpoint.checkpoint_id);
      navigate(`/policies?candidate=${encodeURIComponent(candidate.id)}`);
    } catch (reason) {
      setEvaluationError(reason instanceof Error ? reason.message : "Evaluation could not start.");
    } finally {
      setEvaluating("");
    }
  };

  return <section className="policy-section policy-checkpoint-archive" aria-labelledby="stored-checkpoints-title">
    <div className="policy-section__heading"><div><span className="policy-eyebrow">Local artifact archive</span><h2 id="stored-checkpoints-title">Stored model files <span className="policy-count">{total}</span></h2></div><p>Older ZIP files remain discoverable here. A saved file alone does not prove performance or runtime compatibility.</p></div>
    <div className="policy-registry__toolbar policy-registry__toolbar--candidates"><label className="policy-registry__search"><Search aria-hidden="true" /><span className="sr-only">Search stored model files</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search model filename or run…" /></label></div>
    {evaluationError && <div className="policy-service-state policy-service-state--offline" role="alert"><CircleAlert /><div><strong>Evaluation did not complete</strong><span>{evaluationError}</span></div></div>}
    {error ? <div className="policy-service-state policy-service-state--offline" role="alert"><CircleAlert /><div><strong>Checkpoint archive unavailable</strong><span>{error}</span></div><Button variant="outline" onClick={() => setRetry((value) => value + 1)}>Retry</Button></div>
      : loading ? <div className="policy-empty"><RefreshCw className="animate-spin" /><strong>Loading stored files</strong></div>
      : items.length ? <div className="policy-checkpoint-list">{items.map((item) => <article className="policy-checkpoint-row" key={item.filename}>
          <div className="policy-candidate-row__icon" aria-hidden="true"><FileArchive /></div>
          <div className="policy-checkpoint-row__main"><strong title={item.filename}>{item.filename}</strong><span>{formatSize(item.size_bytes)} · {new Date(item.modified_at).toLocaleDateString()} {item.run_id ? `· run ${item.run_id}` : "· run metadata unavailable"}</span></div>
          <div className="policy-checkpoint-row__state"><strong>{item.registered_policy_id ? "Registered" : item.evidence_status === "saved_with_run_identity" ? "Ready to evaluate" : "Legacy file"}</strong><small>{item.evidence_status === "saved_with_run_identity" ? `${item.environment_id} · ${item.algorithm_id}` : item.registered_policy_id ? "File manifest absent; inspect policy evidence" : "No verified run identity"}</small></div>
          <div className="policy-checkpoint-row__actions">
            {item.registered_policy_id ? <Link to={`/policies/${item.registered_policy_id}`}>Open policy <ArrowRight /></Link>
              : item.checkpoint_id && item.environment_id === "CartPole-v1" && item.algorithm_id === "DQN" ? <Button variant="outline" disabled={Boolean(evaluating)} onClick={() => evaluate(item)}>{evaluating === item.filename ? "Evaluating…" : "Evaluate 5 seeds"}</Button>
              : <span className="policy-checkpoint-row__unavailable">Evaluation unavailable</span>}
            <a href={checkpointDownloadUrl(item.filename)} aria-label={`Download ${item.filename}`}><Download /> Download ZIP</a>
          </div>
        </article>)}</div>
      : <div className="policy-empty"><FileArchive /><strong>{query ? "No stored files match this search" : "No saved model files yet"}</strong><span>{query ? "Try another filename or run ID." : "Save a checkpoint from a training run to start this archive."}</span></div>}
    {!error && total > PAGE_SIZE && <div className="policy-pager"><span>Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}</span><div><Button variant="outline" disabled={offset === 0 || loading} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Previous</Button><Button variant="outline" disabled={offset + PAGE_SIZE >= total || loading} onClick={() => setOffset(offset + PAGE_SIZE)}>Next</Button></div></div>}
    <p className="policy-checkpoint-archive__note">The default evaluation runs CartPole-v1/DQN over seeds 11, 23, 37, 41, and 59 at a 195-return threshold. Legacy files need provenance before they can enter this gate.</p>
  </section>;
}
