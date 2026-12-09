import asyncio
import copy
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, Any, List, Optional

from core.config import (
    FORGE_DB_PATH,
    VIDEO_SAVE_PATH,
)
from database.forge_store import get_forge_store, ForgeStore
from database.lineage_store import get_lineage_store, LineageStore
from jobs.models import CreateJobRequest, JobStatus
from training.run_artifacts import RunArtifacts
from .config import (
    PRESETS,
    preset_config,
    SEARCH_TIMESTEPS,
    VALIDATION_TIMESTEPS,
    VALIDATION_SEEDS_ALL,
    MAX_REPAIR_ROUNDS,
    PROMPT_VERSION,
    FORGE_AGENT_JUDGE,
    FORGE_EVAL_MAX_STEPS,
)
from .agent_bridge import AgentTimeout, abort_all_waiters
from .designer import reflect_and_propose, repair
from .search_control import (average_evals, generation_best, plateau_reached, resolve_plateau,
                             resolve_search_seeds)
from .diagnostics import compute_diagnostics, rank_candidates, tiebreak_key, judge_uninformative, JUDGE_FLAG_CODE
from .feedback import build_generation_feedback
from .baselines import plan_baseline_arms, FAIR_ARMS
from . import stats as fstats
from .judge import evaluate_visual_alignment, evaluate_visual_alignment_batch, packet_image_paths
from .llm import get_llm_provider
from .models import (
    ForgeRecord,
    RewardCandidate,
    RewardCandidateDraft,
    RewardTerm,
    Diagnostics,
)
from .domain_randomization import aggregate_robustness, evaluation_fitness, plan_rungs, select_survivors
from .report import build_report_data
from .validator import (
    validate_candidate_static,
    validate_candidate_dry_run,
    persist_candidate_policy,
)

logger = logging.getLogger(__name__)


AUTO_ITERATE_EXTRA_GENERATIONS = 2


def best_meets_threshold(candidates: list, fitness: Any) -> bool:
    """True when an evaluated candidate without a high-severity flag reaches the success threshold."""
    threshold = getattr(fitness, "success_threshold", None)
    if threshold is None:
        return False
    maximize = getattr(fitness, "direction", "maximize") != "minimize"
    ignore_judge = judge_uninformative(candidates)
    for c in candidates:
        if c.score is None or any(f.severity == "high" and not (ignore_judge and f.code == JUDGE_FLAG_CODE)
                                  for f in (c.flags or [])):
            continue
        if (c.score >= threshold) if maximize else (c.score <= threshold):
            return True
    return False



def search_stop_candidate(candidates: list, direction: str = "maximize") -> Any:
    """The best full-budget candidate without a high-severity flag if it reached FORGE_STOP_SCORE, else None (or unset)."""
    raw = os.getenv("FORGE_STOP_SCORE", "").strip()
    if not raw:
        return None
    target, sign = float(raw), -1.0 if direction == "minimize" else 1.0
    ok = [c for c in candidates if c.score is not None and sign * c.score >= sign * target
          and not any(f.severity == "high" for f in (c.flags or []))
          and not ((c.evaluation or {}).get("halving") or {}).get("eliminated")]
    return max(ok, key=lambda c: (sign * c.score, *tiebreak_key(c))) if ok else None


MAX_INFRA_RETRIES = 2
_INFRA_CRASH_MARKERS = (
    "work-horse terminated unexpectedly", "waitpid returned", "worker died", "shutdown imminent",
    "abandonedjoberror",  # the worker process itself died or was killed mid-job
)


def is_infra_crash(reason: str) -> bool:
    """True when RQ reports the process died (signal/OOM) rather than the job raising."""
    r = (reason or "").lower()
    return any(m in r for m in _INFRA_CRASH_MARKERS)


def validation_wait_timeout(val_timesteps: float, n_jobs: int) -> float:
    """Seconds to wait for all validation jobs: the search rounds' per-job budget times the job count."""
    return max(600.0, float(val_timesteps) / 200.0 * 3.0) * max(1, n_jobs)


def pick_finalists(ranked: List[Any], max_finalists: int = 2) -> List[Any]:
    """Top search candidates to validate. A runner-up with a HIGH-severity flag is skipped."""
    # Candidates eliminated by successive halving only trained on a partial budget: never finalists.
    full = [c for c in ranked if not ((getattr(c, "evaluation", None) or {}).get("halving") or {}).get("eliminated")]
    ranked = full or ranked
    finalists = ranked[:1]
    # When the judge flagged every candidate its flag says nothing about which to skip.
    ignore_judge = judge_uninformative(ranked)
    for c in ranked[1:]:
        if len(finalists) >= max_finalists:
            break
        if any(getattr(f, "severity", None) == "high" and not (ignore_judge and f.code == JUDGE_FLAG_CODE)
               for f in (c.flags or [])):
            continue
        finalists.append(c)
    return finalists


def choose_validated_winner(results: List[tuple], direction: str) -> tuple:
    """Pick (candidate, summary) with the best validation estimate; ties/unknowns keep search order."""
    best = results[0]
    for cand, summ in results[1:]:
        est, best_est = summ.get("estimate"), best[1].get("estimate")
        if est is None:
            continue
        if best_est is None or (est > best_est if direction == "maximize" else est < best_est):
            best = (cand, summ)
    return best


def search_timesteps_for(forge) -> int:
    """Per-candidate PPO budget: the contract's goal-specific budget, else the env default."""
    from .config import GPU_SEARCH_TIMESTEPS_OPERATOR_SET
    from .env_facts import is_gpu_env_id
    if GPU_SEARCH_TIMESTEPS_OPERATOR_SET and is_gpu_env_id(forge.environment_id) and forge.environment_id in SEARCH_TIMESTEPS:
        return SEARCH_TIMESTEPS[forge.environment_id]  # the operator's FORGE_GPU_SEARCH_TIMESTEPS wins
    contract = getattr(forge, "contract", None)
    custom = getattr(contract, "training_timesteps", None) if contract else None
    return int(custom) if custom else SEARCH_TIMESTEPS.get(forge.environment_id, 30_000)


def validation_timesteps_for(forge) -> int:
    """Validation keeps the env's validation/search ratio applied to the chosen search budget."""
    env = forge.environment_id
    default_search = SEARCH_TIMESTEPS.get(env, 30_000)
    default_val = VALIDATION_TIMESTEPS.get(env, 60_000)
    search = search_timesteps_for(forge)
    if search == default_search:
        return default_val
    return int(round(search * default_val / default_search))


def contract_dr(forge) -> Optional[Dict[str, Any]]:
    """The contract's domain randomisation as a plain dict (None when unset/empty)."""
    dr = getattr(getattr(forge, "contract", None), "domain_randomization", None)
    if dr is None or dr.is_empty():
        return None
    return dr.model_dump()


def halving_enabled(forge) -> bool:
    h = getattr(getattr(forge, "contract", None), "successive_halving", None)
    return bool(h and h.enabled)


def halving_rungs(forge, preset_cfg: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """Rung count when successive halving applies, else None.

    An explicit contract setting wins (enabled or not); otherwise a preset with ``successive_halving`` turns it on for
    GPU (mjx) envs, which are the only ones that can resume from saved params.
    """
    h = getattr(getattr(forge, "contract", None), "successive_halving", None)
    if h is not None:
        return int(h.rungs) if h.enabled else None
    if (preset_cfg or {}).get("successive_halving"):
        from training.trainer_backends import is_gpu_env
        if is_gpu_env(forge.environment_id):
            return 3
    return None


def job_hyperparameters(forge, *, robustness: bool = True, extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Forge-level options carried to the GPU job (see jobs/gpu_training.py); None when there are none."""
    hp: Dict[str, Any] = dict(extra or {})
    dr = contract_dr(forge)
    if dr:
        hp["domain_randomization"] = dr
        hp["robustness_eval"] = bool(robustness and dr.get("robustness_eval", True))
    return hp or None


class ForgeOrchestrator:
    """Coordinates the end-to-end Forge generation loop, validation, and persistence."""

    def __init__(
        self,
        forge_store: Optional[ForgeStore] = None,
        queue_manager: Optional[Any] = None,
        lineage_store: Optional[LineageStore] = None,
    ):
        self.forge_store = forge_store or get_forge_store()
        self._queue_manager = queue_manager
        self.lineage_store = lineage_store or get_lineage_store()
        self.tasks: Dict[str, asyncio.Task] = {}
        self.pause_flags: Dict[str, bool] = {}
        self.job_completion_events: Dict[str, asyncio.Event] = {}
        self.job_results: Dict[str, Dict[str, Any]] = {}
        self._listener_registered = False
        self._shutting_down = False
        # Job ids whose candidate was already moved queued -> training.
        self._marked_training: set = set()
        self._infra_retries: Dict[str, int] = {}

        if self._queue_manager and hasattr(self._queue_manager, "add_completion_listener"):
            self._queue_manager.add_completion_listener(self._on_training_finished)
            self._listener_registered = True

    @property
    def queue_manager(self) -> Any:
        if self._queue_manager is not None:
            return self._queue_manager
        from app import state
        qm = getattr(state, "job_queue_manager", None)
        if qm and not self._listener_registered and hasattr(qm, "add_completion_listener"):
            qm.add_completion_listener(self._on_training_finished)
            self._listener_registered = True
        return qm

    def _on_training_finished(self, job_or_id: Any, *args, **kwargs) -> None:
        """Called by JobQueueManager when any job completes or fails."""
        if hasattr(job_or_id, "id"):
            job_id = str(job_or_id.id)
            status = getattr(job_or_id, "status", None)
            success = (status == JobStatus.COMPLETED)
            payload = args[0] if args else kwargs.get("payload", {})
        else:
            job_id = str(job_or_id)
            success = args[0] if len(args) > 0 else kwargs.get("success", True)
            payload = args[1] if len(args) > 1 else kwargs.get("payload", {})

        self.job_results[job_id] = {
            "success": success,
            "payload": payload,
        }
        event = self.job_completion_events.get(job_id)
        if event:
            event.set()

    def _broadcast(self, event_type: str, data: Dict[str, Any]) -> None:
        """Broadcast real-time WebSocket update to UI (safe from loop or worker threads)."""
        from app.websocket.broadcast import broadcast_event
        broadcast_event(event_type, data)

    def is_active(self, forge_id: str) -> bool:
        """True while a generation loop task for this forge is alive."""
        task = self.tasks.get(forge_id)
        return bool(task and not task.done())

    async def start(self, forge_id: str) -> None:
        """Start or resume the generation loop for a Forge."""
        forge = self.forge_store.get_forge(forge_id)
        if not forge:
            raise ValueError(f"Forge {forge_id} not found")

        self.pause_flags[forge_id] = False
        self.forge_store.update_forge_status(forge_id, "running")
        forge.status = "running"
        self._broadcast("forge_updated", forge.model_dump())

        # Spawn asynchronous task
        task = asyncio.create_task(self._run(forge_id))
        self.tasks[forge_id] = task

    def pause(self, forge_id: str) -> None:
        """Pause a running Forge."""
        self.pause_flags[forge_id] = True
        self.forge_store.update_forge_status(forge_id, "paused")
        forge = self.forge_store.get_forge(forge_id, include_children=False)
        if forge:
            forge.status = "paused"
            self._broadcast("forge_updated", forge.model_dump())

    def resume(self, forge_id: str) -> None:
        """Resume a paused Forge."""
        self.pause_flags[forge_id] = False
        self.forge_store.update_forge_status(forge_id, "running")
        if forge_id not in self.tasks or self.tasks[forge_id].done():
            self.tasks[forge_id] = asyncio.create_task(self._run(forge_id))
        forge = self.forge_store.get_forge(forge_id, include_children=False)
        if forge:
            forge.status = "running"
            self._broadcast("forge_updated", forge.model_dump())

    async def cancel(self, forge_id: str) -> None:
        """Cancel a running Forge and stop associated queued or running jobs."""
        self.pause_flags[forge_id] = False
        task = self.tasks.get(forge_id)
        if task and not task.done():
            task.cancel()

        # Stop candidate jobs (queued and running) and mark unfinished candidates.
        candidates = self.forge_store.list_candidates(forge_id)
        for cand in candidates:
            for jid in cand.job_ids:
                try:
                    await self.queue_manager.stop_job(jid)
                except Exception as e:
                    logger.debug(f"Could not stop job {jid}: {e}")
            if cand.status in ("draft", "validating", "queued", "training"):
                cand.status = "failed"
                cand.failure_reason = "Cancelled by user"
                try:
                    self.forge_store.save_candidate(cand)
                except Exception as e:
                    logger.debug(f"Could not mark candidate {cand.id} cancelled: {e}")

        # Validation-phase jobs are not attached to candidates; stop them via tags.
        try:
            for job in list(self.queue_manager.jobs.values()):
                if (job.tags or {}).get("forge_id") == forge_id:
                    await self.queue_manager.stop_job(job.id)
        except Exception as e:
            logger.debug(f"Could not stop validation jobs for {forge_id}: {e}")

        self.forge_store.update_forge_status(forge_id, "cancelled")
        forge = self.forge_store.get_forge(forge_id, include_children=False)
        if forge:
            forge.status = "cancelled"
            self._broadcast("forge_updated", forge.model_dump())

    def _preempting(self) -> bool:
        """True when this process is going away on purpose (server shutdown or a gflow preemption request).

        While preempting, anything that fails because its dependency is being torn down (llama-server, RQ worker
        killed) must neither be recorded against a candidate/seed nor flip the forge to failed: the step is redone
        after the restart.
        """
        if self._shutting_down:
            return True
        pf = os.getenv("GFLOW_PREEMPT_FILE")
        return bool(pf and os.path.exists(pf))

    async def _llm_thread(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """``asyncio.to_thread`` for designer/judge calls: a result produced while preempting is discarded.

        The judge swallows provider errors into fallback verdicts, and a killed llama-server makes every call
        fail, so a verdict obtained during preemption may be such a fallback. Raising CancelledError leaves the
        forge ``running`` and the step is re-asked on resume.
        """
        try:
            result = await asyncio.to_thread(fn, *args, **kwargs)
        except Exception as e:
            if self._preempting():
                raise asyncio.CancelledError() from e
            raise
        if self._preempting():
            raise asyncio.CancelledError()
        return result

    async def shutdown(self) -> None:
        """Stop forge loops so the process can exit promptly (server shutdown / hot reload).

        Forge state lives in forge.db and job state in Redis, so ``resume_all`` in the next
        process picks every forge up where it left off; training keeps running in the RQ
        workers meanwhile. The agent bridge blocks worker threads polling MCP agent tasks; those threads are released without
        cancelling the task rows, which the next process re-adopts.
        """
        self._shutting_down = True
        # Release worker threads blocked on MCP agent tasks; the task rows stay open so the
        # restarted process re-adopts them and an agent mid-task can still submit its result.
        abort_all_waiters()
        active = [fid for fid, t in self.tasks.items() if t and not t.done()]
        for fid in active:
            self.tasks[fid].cancel()
        if active:
            await asyncio.wait([self.tasks[fid] for fid in active], timeout=3.0)
            logger.info(f"Stopped forge loops for shutdown (will resume on restart): {active}")

    async def resume_all(self) -> None:
        """Reconcile active forges on server restart.

        Re-running ``_run`` is idempotent per step: evaluated candidates are kept, candidates
        whose training jobs are queued/running are re-attached via ``_wait_for_jobs`` (which
        also picks up jobs that finished while the server was down from Redis), reflection
        is skipped if the next generation was already seeded, and validation re-attaches to
        existing validation jobs.
        """
        forges = self.forge_store.list_forges()
        for f in forges:
            if f.get("status") not in ("running", "validating", "drafting"):
                # A finished/cancelled forge can never consume an agent result.
                try:
                    self.forge_store.cancel_agent_tasks_for_forge(f["id"])
                except Exception:
                    pass
        for f in forges:
            if f.get("status") in ("running", "validating"):
                fid = f["id"]
                logger.info(f"Resuming active Forge {fid} on startup")
                # Open agent tasks from the previous process are re-adopted by the agent bridge
                # when the resumed step asks for the same thing; leftovers are cleaned up below.
                await self.start(fid)

    def _find_candidate_for_job(self, job_id: str) -> Optional[RewardCandidate]:
        job = self.queue_manager.get_job(job_id)
        if not job or not job.tags:
            return None
        forge_id = job.tags.get("forge_id")
        candidate_id = job.tags.get("candidate_id")
        if forge_id and candidate_id:
            return self.forge_store.get_candidate(forge_id, candidate_id)
        return None

    # Seconds between reconciliation passes while waiting for training jobs. Completion
    # listeners wake the waiter immediately; the poll is the safety net. Tests patch this.
    POLL_INTERVAL_S = 2.0

    def _job_outcome(self, jid: str) -> Optional[Dict[str, Any]]:
        """Return ``{"success": bool, "reason": str|None}`` if job ``jid`` is finished, else None.

        Synchronous on purpose: it never awaits a side effect (broadcast, listener), so a
        stalled websocket client can't stop the forge from advancing. Sources, in order:
        1. the job's persisted record in Redis (written by the RQ worker process),
        2. RQ's own job status (catches worker crashes / import errors / stop commands),
        3. the in-memory record (set by the pub/sub completion path).
        Any terminal outcome is also applied to the queue manager's in-memory job, which is
        what the ingest step reads afterwards.
        """
        from rq.job import Job as RQJob
        from rq.exceptions import NoSuchJobError

        qm = self.queue_manager

        # 1. Persisted record (source of truth, independent of the in-memory object)
        record_missing = False
        try:
            raw = qm.redis.hget("job_queue:jobs", jid)
            if raw:
                stored = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                stored_status = stored.get("status")
                if stored_status == JobStatus.COMPLETED.value:
                    job = qm.get_job(jid)
                    if not job or job.status != JobStatus.COMPLETED:
                        qm.mark_job_terminal(jid, JobStatus.COMPLETED, video_path=stored.get("videoPath"))
                    return {"success": True, "reason": None}
                if stored_status in (JobStatus.FAILED.value, "cancelled", "canceled", "stopped"):
                    reason = stored.get("errorMessage") or f"Training job {stored_status}"
                    job = qm.get_job(jid)
                    if not job or job.status != JobStatus.FAILED:
                        qm.mark_job_terminal(jid, JobStatus.FAILED, error_message=reason)
                    return {"success": False, "reason": reason}
            else:
                record_missing = True
        except Exception:
            logger.exception(f"Forge poll: could not read Redis record for job {jid}")

        job = qm.get_job(jid)
        if record_missing and job is None:
            return {"success": False, "reason": "Training job record disappeared"}

        # 2. RQ status
        if job is not None and job.rqJobId:
            try:
                rq_job = RQJob.fetch(job.rqJobId, connection=qm.redis)
                rq_status = rq_job.get_status(refresh=True)
                rq_status = getattr(rq_status, "value", rq_status)
            except NoSuchJobError:
                if job.status not in (JobStatus.COMPLETED, JobStatus.FAILED):
                    reason = "Training job record disappeared (RQ job no longer exists)"
                    qm.mark_job_terminal(jid, JobStatus.FAILED, error_message=reason)
                    return {"success": False, "reason": reason}
                rq_status = None
            except Exception:
                logger.exception(f"Forge poll: could not fetch RQ status for job {jid}")
                rq_status = None

            if rq_status in ("failed", "stopped", "canceled"):
                exc = (rq_job.exc_info or "").strip()
                reason = exc.splitlines()[-1] if exc else f"RQ job marked {rq_status}"
                if self._preempting() and rq_status == "failed" and is_infra_crash(reason):
                    # Killed because the whole job is being preempted: not a training failure. Leave it
                    # non-terminal; the restarted stack re-enqueues it (JobQueueManager requeue_orphans).
                    return None
                # A work-horse killed by a signal (OOM, macOS fork-safety abort, worker restart)
                # is an infrastructure failure, not a bad reward: retry it on another worker
                # instead of discarding the candidate.
                if (
                    rq_status == "failed"
                    and is_infra_crash(reason)
                    and self._infra_retries.get(jid, 0) < MAX_INFRA_RETRIES
                ):
                    try:
                        rq_job.requeue()
                        self._infra_retries[jid] = self._infra_retries.get(jid, 0) + 1
                        self._marked_training.discard(jid)
                        job.status = JobStatus.QUEUED
                        job.errorMessage = None
                        logger.warning(f"Forge job {jid} lost its worker ({reason}); requeued (retry {self._infra_retries[jid]})")
                        return None
                    except Exception:
                        logger.exception(f"Could not requeue crashed job {jid}")
                qm.mark_job_terminal(jid, JobStatus.FAILED, error_message=reason)
                return {"success": False, "reason": reason}
            if rq_status == "finished":
                # The worker function returned normally (it raises on failure). Whether the
                # run produced a usable evaluation is checked by the ingest step, which only
                # takes fitness from forge_evaluation.json.
                qm.mark_job_terminal(jid, JobStatus.COMPLETED, video_path=job.videoPath)
                return {"success": True, "reason": None}
            # The queue manager's pub/sub start handler usually flips the job to RUNNING before
            # this poll sees it, so the candidate update can't be keyed on job.status == QUEUED
            # (that left candidates showing "queued" for their whole training run).
            if rq_status == "started" and jid not in self._marked_training:
                if job.status == JobStatus.QUEUED:
                    job.status = JobStatus.RUNNING
                self._marked_training.add(jid)
                try:
                    cand = self._find_candidate_for_job(jid)
                    if cand and cand.status == "queued":
                        cand.status = "training"
                        self.forge_store.save_candidate(cand)
                        self._broadcast("forge_candidate_updated", {"forge_id": cand.forge_id, "candidate": cand.model_dump()})
                except Exception:
                    logger.exception(f"Forge poll: could not mark candidate for job {jid} as training")

        # 3. In-memory record
        if job is not None and job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
            return {"success": job.status == JobStatus.COMPLETED, "reason": job.errorMessage}
        return None

    async def _wait_for_jobs(self, job_ids: List[str], timeout: float = 3600.0) -> Dict[str, Dict[str, Any]]:
        """Wait for a batch of queue jobs to finish (complete, fail, or disappear).

        Every pass reconciles each pending job against Redis/RQ (``_job_outcome``), so the
        forge advances even if the pub/sub completion event was missed, the completion
        broadcast hangs, or this process restarted while the jobs ran. Between passes it
        sleeps on the jobs' completion events (set by the queue manager's listener) for at
        most ``POLL_INTERVAL_S``.
        """
        loop = asyncio.get_running_loop()
        results: Dict[str, Dict[str, Any]] = {}
        pending: List[str] = list(dict.fromkeys(job_ids))
        for jid in pending:
            self.job_completion_events.setdefault(jid, asyncio.Event())
        start_time = loop.time()

        while True:
            for jid in list(pending):
                try:
                    outcome = self._job_outcome(jid)
                except Exception:
                    logger.exception(f"Forge poll failed for job {jid}")
                    outcome = None
                if outcome is not None:
                    results[jid] = {**outcome, "job": self.queue_manager.get_job(jid)}
                    self.job_completion_events[jid].set()
                    pending.remove(jid)
                    logger.info(
                        f"Forge job {jid} finished: "
                        f"{'success' if outcome['success'] else 'failed (' + str(outcome['reason']) + ')'}"
                    )

            if not pending:
                break

            elapsed = loop.time() - start_time
            if elapsed > timeout:
                logger.error(f"Timed out after {elapsed:.0f}s (limit {timeout:.0f}s) waiting for jobs: {pending}")
                for jid in list(pending):
                    reason = "Training timed out (wall-clock limit exceeded)"
                    try:
                        self.queue_manager.mark_job_terminal(jid, JobStatus.FAILED, error_message=reason)
                    except Exception:
                        logger.exception(f"Could not mark timed-out job {jid} failed")
                    try:
                        await asyncio.wait_for(self.queue_manager.stop_job(jid), timeout=5.0)
                    except Exception as e:
                        logger.debug(f"Could not stop timed-out job {jid}: {e}")
                    results[jid] = {"success": False, "reason": reason, "job": self.queue_manager.get_job(jid)}
                    self.job_completion_events[jid].set()
                break

            # Sleep until any completion event fires or the poll interval elapses
            wait_tasks = [asyncio.ensure_future(self.job_completion_events[jid].wait()) for jid in pending]
            try:
                await asyncio.wait(
                    wait_tasks,
                    timeout=min(self.POLL_INTERVAL_S, max(0.0, timeout - elapsed) + 0.01),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for t in wait_tasks:
                    t.cancel()

        for jid in job_ids:
            self.job_completion_events.pop(jid, None)
        return results

    def _fail_candidates_for_missing_jobs(self, candidates: List[RewardCandidate], results: Dict[str, Dict[str, Any]]) -> None:
        """Record the wait outcome's failure reason on candidates whose job did not succeed."""
        for cand in candidates:
            if cand.status not in ("queued", "training") or not cand.job_ids:
                continue
            res = results.get(cand.job_ids[-1])
            if res and not res.get("success"):
                cand.status = "failed"
                cand.failure_reason = res.get("reason") or "Training failed or incomplete"
                self.forge_store.save_candidate(cand)
                self._broadcast("forge_candidate_updated", {"forge_id": cand.forge_id, "candidate": cand.model_dump()})

    @staticmethod
    def _job_evaluation(job: Any) -> Optional[Dict[str, Any]]:
        """``forge_evaluation.json`` of a finished job (None when missing)."""
        if not job or not getattr(job, "sessionId", None):
            return None
        try:
            art = RunArtifacts().latest(job.sessionId)
            if not art:
                return None
            f = RunArtifacts().file(job.sessionId, art["run_id"], "forge_evaluation.json")
            return json.loads(f.read_text()) if f.is_file() else None
        except Exception:  # noqa: BLE001
            return None

    async def _run_halving(self, forge: Any, gen: int, candidates: List[RewardCandidate], plan: List[Dict[str, int]],
                           preset_cfg: Dict[str, Any], full_timesteps: int) -> Dict[str, Dict[str, Any]]:
        """Successive halving over this generation's candidates (rung 0 jobs already ran).

        After each rung the worse half (by evaluated fitness at the same cumulative budget) is eliminated and
        the survivors continue from their saved params (``resume_params_path``) for the next rung's increment.
        Returns ``{candidate_id: halving mark}`` and appends the schedule to ``forge.settings['halving_log']``.
        """
        direction = forge.contract.fitness.direction
        marks: Dict[str, Dict[str, Any]] = {}
        log: Dict[str, Any] = {"generation": gen, "full_budget_steps": int(full_timesteps), "rungs": []}
        alive = [c for c in candidates if c.status in ("queued", "training") and c.job_ids]
        # Extra search seeds (search_seeds > 1): each candidate also runs one job per extra seed at every rung and is
        # scored on the mean. {candidate_id: {seed index k: latest job id}}, read from the rung-0 jobs' tags.
        seed_jobs: Dict[str, Dict[str, str]] = {}
        for c in alive:
            for jid in c.job_ids[:-1]:
                j = self.queue_manager.get_job(jid)
                if j is not None and "search_seed" in (j.tags or {}):
                    seed_jobs.setdefault(c.id, {})[j.tags["search_seed"]] = jid
        for r in range(1, len(plan)):
            scores: Dict[str, float] = {}
            evals: Dict[str, Dict[str, Any]] = {}
            progress: Dict[str, float] = {}
            funnel: Dict[str, float] = {}
            seed_evals: Dict[str, Dict[str, Dict[str, Any]]] = {}   # extra seeds' evaluations (for their resume params)
            for c in alive:
                ev = self._job_evaluation(self.queue_manager.get_job(c.job_ids[-1]))
                fit = evaluation_fitness(ev)
                if fit is not None:
                    xev = {k: self._job_evaluation(self.queue_manager.get_job(jid)) for k, jid in seed_jobs.get(c.id, {}).items()}
                    seed_evals[c.id] = {k: e for k, e in xev.items() if e and evaluation_fitness(e) is not None}
                    avg = average_evals([ev, *seed_evals[c.id].values()], evaluation_fitness)
                    scores[c.id] = avg["fitness"]
                    for d, k in ((progress, "progress_mean"), (funnel, "funnel_depth_mean")):
                        if avg.get(k) is not None:
                            d[c.id] = avg[k]
                    evals[c.id] = ev
                else:  # no measured fitness: cannot keep it alive (never invent a score)
                    c.status = "failed"
                    c.failure_reason = "Evaluation artifact (forge_evaluation.json) missing after halving rung"
                    self.forge_store.save_candidate(c)
            alive = [c for c in alive if c.id in scores]
            if not alive:
                break
            kept, dropped = select_survivors(scores, direction, progress, funnel)
            prev = plan[r - 1]
            log["rungs"].append({"rung": r - 1, "cumulative_steps": prev["cumulative_steps"], "scores": scores,
                                 "progress": progress, "funnel": funnel, "kept": kept, "eliminated": dropped, "direction": direction,
                                 "job_ids": {c.id: c.job_ids[-1] for c in alive}})
            for cid in dropped:
                marks[cid] = {"eliminated": True, "eliminated_at_rung": r - 1,
                              "trained_steps": prev["cumulative_steps"], "full_budget_steps": int(full_timesteps),
                              "fitness_at_elimination": scores[cid],
                              **({"seed_job_ids": dict(seed_jobs[cid])} if seed_jobs.get(cid) else {})}
            survivors = [c for c in alive if c.id in kept]
            job_ids: List[str] = []
            for c in survivors:
                params_path = evals[c.id].get("params_msgpack")
                if not params_path or not Path(params_path).is_file():
                    c.status = "failed"
                    c.failure_reason = "Saved params for halving resume are missing"
                    self.forge_store.save_candidate(c)
                    continue
                last = r == len(plan) - 1
                req = CreateJobRequest(
                    name=f"Forge {forge.id[:8]} G{gen} - {c.label} (rung {r})",
                    environment=forge.environment_id, algorithm=forge.algorithm_id, episodes=20,
                    totalTimesteps=plan[r]["increment_steps"], rewardPolicyId=c.policy_id, seed=42 + 1000 * r,
                    hyperparameters=job_hyperparameters(
                        forge, robustness=last,
                        extra={"resume_params_path": params_path, "resume_steps_before": prev["cumulative_steps"]}),
                    tags={"forge_id": forge.id, "candidate_id": c.id, "role": "search", "evaluate": "forge",
                          "eval_episodes": str(preset_cfg.get("eval_episodes", 5)), "rung": str(r)},
                )
                for k, xev in seed_evals.get(c.id, {}).items():   # same rung for each extra seed, from its own params
                    xp = xev.get("params_msgpack")
                    if not xp or not Path(xp).is_file():
                        seed_jobs[c.id].pop(k, None)   # this seed cannot continue: the mean uses the others
                        continue
                    xreq = copy.deepcopy(req)
                    xreq.seed = req.seed + 100 * int(k)
                    xreq.name = f"{req.name} (search seed {xreq.seed})"
                    xreq.hyperparameters = {**xreq.hyperparameters, "resume_params_path": xp}
                    xreq.tags = {**(req.tags or {}), "search_seed": k}
                    xjob = self.queue_manager.create_job(xreq)
                    seed_jobs[c.id][k] = xjob.id
                    job_ids.append(xjob.id)
                job = self.queue_manager.create_job(req)
                c.job_ids = list(c.job_ids) + [job.id]
                c.status = "queued"
                self.forge_store.save_candidate(c)
                job_ids.append(job.id)
            survivors = [c for c in survivors if c.status == "queued"]
            if job_ids:
                timeout = max(600.0, float(plan[r]["increment_steps"]) / 200.0 * 3.0) * len(job_ids)
                results = await self._wait_for_jobs(job_ids, timeout=timeout)
                self._fail_candidates_for_missing_jobs(survivors, results)
            alive = [c for c in survivors if c.status in ("queued", "training")]
            log["rungs"][-1]["next_rung_job_ids"] = {c.id: c.job_ids[-1] for c in alive}
        for c in alive:  # finished every rung: carries the full-budget result
            marks[c.id] = {"eliminated": False, "trained_steps": int(full_timesteps),
                           "full_budget_steps": int(full_timesteps),
                           **({"seed_job_ids": dict(seed_jobs[c.id])} if seed_jobs.get(c.id) else {})}
        log["survivors"] = [c.id for c in alive]
        settings = dict(forge.settings or {})
        prior = settings.get("halving_log") or {"generations": []}
        prior["schedule"] = plan
        prior["generations"] = [g for g in prior.get("generations", []) if g.get("generation") != gen] + [log]
        prior["method"] = ("sequential successive halving (eta=2): rung i trains alive candidates to the cumulative "
                           "budget, the worse half by evaluated fitness is eliminated, survivors resume from params "
                           "(optimizer state and LR schedule restart; observation normalizer is restored)")
        settings["halving_log"] = prior
        forge.settings = settings
        self.forge_store.update_forge(forge)
        return marks

    @staticmethod
    def _eval_fitness(ev: Optional[Dict[str, Any]]) -> Optional[float]:
        v = evaluation_fitness(ev)
        if v is not None:
            return v
        vals = [float(e["fitness"]) for e in (ev or {}).get("episodes", []) if isinstance(e.get("fitness"), (int, float))]
        return sum(vals) / len(vals) if vals else None

    def _search_seed_fitness(self, cand: RewardCandidate, primary_eval: Dict[str, Any],
                             seed_job_ids: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
        """Fitness per search seed when the candidate trained on several seeds (None for a single-seed search).

        ``seed_job_ids`` = the extra seeds' jobs at the candidate's last halving rung; without it (no halving) they are
        the search_seed-tagged jobs among ``job_ids``. Also carries ``aggregate``: funnel / progress / exploit means.
        """
        extras = []
        jids = list((seed_job_ids or {}).values()) if seed_job_ids is not None else cand.job_ids[:-1]
        for jid in jids:
            job = self.queue_manager.get_job(jid)
            if job is None or "search_seed" not in (job.tags or {}):
                continue
            ev = self._job_evaluation(job)
            f = self._eval_fitness(ev)
            if f is not None:
                extras.append((job.seed, f, ev))
        if not extras:
            return None
        main = self._eval_fitness(primary_eval)
        pairs = ([(42, main, primary_eval)] if main is not None else []) + extras
        vals = [f for _, f, _ in pairs]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        return {"seeds": [sd for sd, _, _ in pairs], "fitness_per_seed": vals, "mean": mean, "std": std,
                "aggregate": average_evals([e for _, _, e in pairs], self._eval_fitness)}

    @staticmethod
    def _search_noise_note(forge: Any) -> str:
        return ((forge.settings or {}).get("search_protocol") or {}).get("caveat", "")

    def _record_search_protocol(self, forge: Any, search_seeds: int, halving: bool, preset_cfg: Dict[str, Any]) -> None:
        """Write down how search candidates were scored, including the noise caveat, in forge.settings."""
        n_eval = preset_cfg.get("eval_episodes", 5)
        if halving and search_seeds > 1:
            how = (f"Candidates were scored on the mean of {search_seeds} training seeds at partial budgets and cut by "
                   "successive halving; early rungs are noisy and may drop a late bloomer.")
        elif halving:
            how = ("Candidates were scored on ONE training seed (42) at partial budgets and cut by successive halving; "
                   "early rungs are noisy and may drop a late bloomer.")
        elif search_seeds > 1:
            how = f"Candidates were scored on the mean of {search_seeds} training seeds ({n_eval} eval episodes each)."
        else:
            how = (f"Candidates were scored on ONE training seed (42) and {n_eval} eval episodes: scores closer than "
                   "their episode std are not distinguishable and the ranking is noisy.")
        proto = {"search_seeds": search_seeds, "successive_halving": halving,
                 "eval_episodes": n_eval, "ranking_seed": 42,
                 "caveat": how + " Only the multi-seed validation numbers are evidence; search scores are for selection."}
        settings = dict(forge.settings or {})
        if settings.get("search_protocol") != proto:
            settings["search_protocol"] = proto
            forge.settings = settings
            self.forge_store.update_forge(forge)

    def _mark_judge_uninformative(self, forge: Any, gen: int) -> None:
        settings = dict(forge.settings or {})
        gens = list(settings.get("judge_uninformative_generations") or [])
        if gen not in gens:
            gens.append(gen)
            settings["judge_uninformative_generations"] = gens
            forge.settings = settings
            self.forge_store.update_forge(forge)

    async def _validate(self, forge: Any, ranked: List[Any], preset_cfg: Dict[str, Any], provider: Any) -> None:
        """Multi-seed validation: treatment finalists vs the baseline arms, then stats and the final-policy judge."""
        forge_id = forge.id
        finalists = pick_finalists(ranked, int(preset_cfg.get("finalists", 2) or 2))
        val_timesteps = validation_timesteps_for(forge)
        val_seeds = VALIDATION_SEEDS_ALL[:preset_cfg["validation_seeds"]]
        fitness_tag = json.dumps(forge.contract.fitness.model_dump()) if forge.contract and forge.contract.fitness else ""
        direction = forge.contract.fitness.direction

        # Baseline arms: same timesteps, seeds, PPO config and fitness spec as the treatment.
        arms = plan_baseline_arms(forge)
        for arm in arms:
            arm["policy_id"] = None
            if arm["draft"] is not None and not arm["skipped"]:
                errs = validate_candidate_static(arm["draft"], forge.environment_id)
                if errs:
                    arm["skipped"], arm["reason"] = True, "fitness expression is not usable as a reward: " + "; ".join(errs[:2])
                else:
                    arm["policy_id"] = persist_candidate_policy(
                        forge_id=forge_id, candidate_id=f"{forge_id}_arm_{arm['arm']}", candidate=arm["draft"],
                        environment_id=forge.environment_id, fitness_spec=forge.contract.fitness)
        active_arms = [a for a in arms if not a["skipped"]]
        skipped_arms = [{"arm": a["arm"], "reason": a["reason"]} for a in arms if a["skipped"]]

        # Re-attach to validation jobs submitted before a server restart instead of training every seed again.
        # Keyed by (arm, seed, reward policy); jobs from before the arm tag existed map to treatment / default.
        existing_val_jobs: Dict[tuple, str] = {}
        for vjob in list(getattr(self.queue_manager, "jobs", {}).values()):
            vtags = vjob.tags or {}
            if (
                vtags.get("forge_id") == forge_id
                and vtags.get("role") in ("validation", "baseline")
                and vjob.status != JobStatus.FAILED
            ):
                arm_name = vtags.get("arm") or ("treatment" if vtags.get("role") == "validation" else "default")
                existing_val_jobs[(arm_name, vtags.get("seed"), vjob.rewardPolicyId)] = vjob.id

        def submit(arm_name: str, seed: int, cand: Optional[RewardCandidate] = None, policy_id: Optional[str] = None,
                   extra_hp: Optional[Dict[str, Any]] = None) -> str:
            pol = cand.policy_id if cand else policy_id
            key = (arm_name, str(seed), pol)
            if key in existing_val_jobs:
                logger.info(f"Forge {forge_id}: re-attaching to existing {arm_name} job for seed {seed}")
                return existing_val_jobs[key]
            label = cand.label if cand else arm_name
            req = CreateJobRequest(
                name=f"Val {arm_name} Seed {seed} - {label}",
                environment=forge.environment_id,
                algorithm=forge.algorithm_id,
                episodes=20,
                totalTimesteps=val_timesteps,
                rewardPolicyId=pol,
                seed=seed,
                # Arms without a reward policy carry the fitness spec in the tags; without it the evaluator
                # would score the default env return as "fitness".
                hyperparameters=job_hyperparameters(forge, extra=extra_hp),
                tags={"forge_id": forge_id, "role": "validation" if cand else "baseline", "arm": arm_name,
                      "seed": str(seed), "evaluate": "forge", "fitness_spec": fitness_tag},
            )
            return self.queue_manager.create_job(req).id

        treatment_job_ids: Dict[str, List[str]] = {c.id: [] for c in finalists}
        arm_job_ids: Dict[str, List[str]] = {a["arm"]: [] for a in active_arms}
        for sd in val_seeds:
            for c in finalists:
                treatment_job_ids[c.id].append(submit("treatment", sd, c))
            for a in active_arms:
                arm_job_ids[a["arm"]].append(submit(a["arm"], sd, None, a["policy_id"], a["extra_hp"]))

        all_val_jobs = [j for ids in treatment_job_ids.values() for j in ids] + [j for ids in arm_job_ids.values() for j in ids]
        await self._release_model(provider)
        # Same per-job budget as the search rounds, scaled by how many validation jobs run back to back.
        # The 3600 s default killed the last seed of every 20-job validation (forges 250, 262, 404).
        await self._wait_for_jobs(all_val_jobs, timeout=validation_wait_timeout(val_timesteps, len(all_val_jobs)))

        from policy_loop.study_statistics import summarize_condition

        robustness_by_job: Dict[str, Dict[str, Any]] = {}

        def collect_runs(jids: List[str]) -> List[Dict[str, Any]]:
            runs = []
            for jid in jids:
                job = self.queue_manager.get_job(jid)
                if not job:
                    continue
                episodes = []
                video_url = None
                edata: Dict[str, Any] = {}
                if job.sessionId:
                    try:
                        art = RunArtifacts().latest(job.sessionId)
                        if art:
                            try:
                                efile = RunArtifacts().file(job.sessionId, art["run_id"], "forge_evaluation.json")
                                if efile.is_file():
                                    edata = json.loads(efile.read_text())
                                    episodes = edata.get("episodes", [])
                                    video_url = edata.get("video_url")
                                    if edata.get("robustness"):
                                        robustness_by_job[jid] = edata["robustness"]
                            except (FileNotFoundError, ValueError):
                                pass
                    except Exception:
                        pass
                # No evaluation artifact -> no episodes; summarize_condition then reports the
                # seed as incomplete instead of us inventing a fitness from training reward.
                runs.append({
                    "training_seed": job.seed,
                    "checkpoint_sha256": f"chk_{job.id[:8]}",
                    "contract_hash": "forge_contract",
                    "actual_timesteps": job.totalTimesteps,
                    "evaluation_protocol_hash": "generic_eval",
                    "status": "completed" if job.status == JobStatus.COMPLETED else "failed",
                    "episodes": episodes,
                    "video_url": video_url,
                    "_eval": edata,
                })
            return runs

        def summarize(jids: List[str], runs: List[Dict[str, Any]]) -> Dict[str, Any]:
            summ = summarize_condition(runs, val_seeds, metric="fitness")
            # The bootstrap CI over a handful of seeds is anti-conservative: use a t-interval over training seeds.
            scores = [x["estimate"] for x in summ.get("per_training_seed", [])]
            summ["confidence_interval"] = fstats.t_interval(scores)
            summ["limitations"] = [
                "Intervals are t-based over independent training seeds; with few seeds they are wide.",
                "Failed training runs are retained and prevent a claim-ready study.",
                "Evaluation episodes are averaged within each trained policy before aggregation.",
            ]
            summ["robustness"] = aggregate_robustness([robustness_by_job[j] for j in jids if j in robustness_by_job])
            summ["video_url"] = next((r["video_url"] for r in runs if r.get("video_url")), None)
            evs = [r["_eval"] for r in runs if (r.get("_eval") or {}).get("milestones")]
            if evs:   # milestone funnel (and exploit-check rates) averaged over the training seeds
                agg = average_evals(evs, lambda e: None)
                summ["funnel"] = {k: agg.get(k) for k in ("funnel_depth_mean", "milestones", "exploit_checks")}
            return summ

        arm_summaries: Dict[str, Dict[str, Any]] = {}
        for a in active_arms:
            summ = summarize(arm_job_ids[a["arm"]], collect_runs(arm_job_ids[a["arm"]]))
            summ.update({"arm": a["arm"], "label": a["label"], "fair": a["fair"],
                         "reference_only": not a["fair"], "job_ids": arm_job_ids[a["arm"]]})
            if a.get("native_command"):
                summ["native_command"] = a["native_command"]
                summ["native_command_rationale"] = a.get("rationale", "")
            arm_summaries[a["arm"]] = summ

        finalist_results = []
        runs_by_cand: Dict[str, List[Dict[str, Any]]] = {}
        for c in finalists:
            runs = collect_runs(treatment_job_ids[c.id])
            runs_by_cand[c.id] = runs
            finalist_results.append((c, summarize(treatment_job_ids[c.id], runs)))

        # Single-seed search scores are noisy (a lucky seed can top the table and then lose on
        # fresh seeds), so the winner is the finalist with the best multi-seed validation mean.
        chosen, t_summary = choose_validated_winner(finalist_results, direction)
        comparison = fstats.build_comparison(
            t_summary, {n: {"summary": sm, "fair": sm["fair"], "label": sm["label"]} for n, sm in arm_summaries.items()},
            direction, skipped_arms)
        t_summary["arm"] = "treatment"
        t_summary["candidate_id"] = chosen.id
        t_summary["finalists"] = [
            {"candidate_id": c.id, "label": c.label, "search_score": c.score, "validation_estimate": summ.get("estimate")}
            for c, summ in finalist_results
        ]
        if len(finalist_results) > 1:
            t_summary.setdefault("limitations", []).append(
                f"The winner was chosen from {len(finalist_results)} finalists on these same validation seeds, "
                "so the gap to the baselines may be slightly optimistic."
            )
        t_summary["judge"] = await self._judge_final_policy(forge, chosen, runs_by_cand.get(chosen.id, []), provider)

        primary = comparison.get("primary_arm")
        baseline_summary = arm_summaries.get(primary) or {}
        baselines = {n: sm for n, sm in arm_summaries.items()}
        self.forge_store.save_validation(forge_id, baseline_summary, t_summary, comparison, baselines=baselines)
        self.forge_store.update_forge(forge)  # persists usage added by the final-policy judge

    async def _judge_final_policy(self, forge: Any, chosen: RewardCandidate, runs: List[Dict[str, Any]], provider: Any) -> Dict[str, Any]:
        """Run the visual judge on the VALIDATED policy (full validation budget), not the short search policy."""
        run = next((r for r in runs if (r.get("_eval") or {}).get("keyframe_paths") or (r.get("_eval") or {}).get("judge_packet_path")), None)
        if run is None:
            return {"skipped": "no_keyframes", "policy": "validated_final",
                    "note": "The validation runs produced no keyframes to judge."}
        ev = run["_eval"]
        try:
            verdict, usage = await self._llm_thread(
                evaluate_visual_alignment,
                goal=forge.goal,
                environment_id=forge.environment_id,
                keyframe_paths=ev.get("keyframe_paths", []),
                telemetry=ev,
                provider=provider,
                judge_packet_path=ev.get("judge_packet_path"),
                random_fitness=(forge.settings or {}).get("random_baseline_fitness"),
            )
        except Exception as e:  # noqa: BLE001  the judge must never fail the forge
            logger.warning(f"Final-policy judge failed: {e}")
            return {"skipped": "error", "policy": "validated_final", "note": str(e)[:200]}
        forge.usage.prompt_tokens += usage.prompt_tokens
        forge.usage.completion_tokens += usage.completion_tokens
        forge.usage.total_tokens += usage.total_tokens
        if usage.cost_usd is not None:
            forge.usage.cost_usd = (forge.usage.cost_usd or 0.0) + usage.cost_usd
        out = verdict.model_dump()
        out.update({"policy": "validated_final", "training_seed": run.get("training_seed"),
                    "timesteps": run.get("actual_timesteps"),
                    "search_judge_alignment": chosen.judge.alignment if chosen.judge else None})
        return out

    async def _release_model(self, provider: Any) -> None:
        """Local provider: stop (or keep alive) the model server and free the GPU before training."""
        end = getattr(provider, "end_generation", None)
        if callable(end):
            try:
                await asyncio.to_thread(end)
            except Exception as e:
                logger.warning(f"Releasing the local model failed: {e}")

    async def _run(self, forge_id: str) -> None:
        """Core async generation loop."""
        provider = None
        try:
            forge = self.forge_store.get_forge(forge_id)
            if not forge:
                return

            preset_cfg = preset_config(forge.preset, (forge.settings or {}).get("preset_overrides"), PRESETS)
            total_generations = preset_cfg["generations"]
            candidate_count = preset_cfg["candidates"]
            timesteps = search_timesteps_for(forge)
            provider = get_llm_provider(forge.engine, forge_id=forge_id)

            # 1. Initialize Lineage root if needed
            if not forge.lineage_root_id:
                try:
                    root = self.lineage_store.create_root({
                        "hypothesis": forge.goal,
                        "environment_id": forge.environment_id,
                        "algorithm_id": forge.algorithm_id,
                        "config_snapshot": {
                            "environment_id": forge.environment_id,
                            "algorithm_id": forge.algorithm_id,
                            "preset": forge.preset,
                            "contract": forge.contract.model_dump() if forge.contract else {},
                        },
                    })
                    forge.lineage_root_id = root["id"]
                    self.forge_store.update_forge(forge)
                except Exception as e:
                    logger.warning(f"Could not create lineage root: {e}")

            # 2. Main generation loop
            auto_iterate = bool((forge.settings or {}).get("auto_iterate"))
            max_generations = total_generations + AUTO_ITERATE_EXTRA_GENERATIONS if auto_iterate else total_generations
            if auto_iterate:
                # Resumed after extra generations were already seeded.
                seeded = max((c.generation for c in self.forge_store.list_candidates(forge_id)), default=0) + 1
                total_generations = min(max(total_generations, seeded), max_generations)

            gen = -1
            while True:
                gen += 1
                if gen >= total_generations:
                    break
                forge.current_generation = gen
                forge.total_generations = total_generations
                self.forge_store.update_forge(forge)
                self._broadcast("forge_updated", forge.model_dump())

                # Check pause / cancel
                while self.pause_flags.get(forge_id, False):
                    await asyncio.sleep(2)
                if forge.status == "cancelled":
                    return

                # Get existing candidates for this generation
                candidates = [c for c in self.forge_store.list_candidates(forge_id) if c.generation == gen]

                # If gen 0 and no candidates in DB, populate from approved contract
                if gen == 0 and not candidates and forge.contract and forge.contract.candidates:
                    for idx, draft in enumerate(forge.contract.candidates):
                        cand = RewardCandidate(
                            id=f"{forge_id}_c_g0_{idx}",
                            forge_id=forge_id,
                            generation=0,
                            parent_id=None,
                            label=draft.label,
                            strategy=draft.strategy,
                            base_reward_mode=draft.base_reward_mode,
                            terms=draft.terms,
                            status="draft",
                        )
                        self.forge_store.save_candidate(cand)
                    candidates = [c for c in self.forge_store.list_candidates(forge_id) if c.generation == 0]

                # Successive halving (opt-in, GPU envs): rung budgets for this generation.
                gen_plan = None
                rungs = halving_rungs(forge, preset_cfg)
                if rungs:
                    gen_plan = plan_rungs(timesteps, len(candidates), rungs)
                halving_marks: Dict[str, Dict[str, Any]] = {}
                search_seeds = resolve_search_seeds(preset_cfg)
                self._record_search_protocol(forge, search_seeds, bool(gen_plan), preset_cfg)

                # Step 2a: Validate, repair, and persist policies for draft candidates
                job_ids_to_await: List[str] = []
                for cand in candidates:
                    if cand.status == "draft":
                        draft = RewardCandidateDraft(
                            label=cand.label,
                            strategy=cand.strategy,
                            base_reward_mode=cand.base_reward_mode,
                            terms=cand.terms,
                            parent_candidate_id=cand.parent_id,
                        )

                        # Static validation & repair loop
                        static_errs = validate_candidate_static(draft, forge.environment_id)
                        repair_round = 0
                        while static_errs and repair_round < MAX_REPAIR_ROUNDS:
                            try:
                                draft, usage = await self._llm_thread(
                                    repair, draft, static_errs, forge.environment_id, provider=provider
                                )
                                forge.usage.prompt_tokens += usage.prompt_tokens
                                forge.usage.completion_tokens += usage.completion_tokens
                                forge.usage.total_tokens += usage.total_tokens
                                if usage.cost_usd is not None:
                                    forge.usage.cost_usd = (forge.usage.cost_usd or 0.0) + usage.cost_usd
                                static_errs = validate_candidate_static(draft, forge.environment_id)
                            except Exception:
                                break
                            repair_round += 1

                        if static_errs:
                            cand.status = "invalid"
                            cand.validation_errors = static_errs
                            self.forge_store.save_candidate(cand)
                            self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})
                            continue

                        # Dry-run validation
                        dry_errs, dry_warns, rand_fit = await asyncio.to_thread(
                            validate_candidate_dry_run,
                            draft,
                            forge.environment_id,
                            forge.contract.fitness if forge.contract else None,
                        )
                        cand.validation_errors = dry_warns

                        if dry_errs:
                            cand.status = "invalid"
                            # Real errors first so the card's headline is the actual rejection reason.
                            cand.validation_errors = list(dry_errs) + list(dry_warns)
                            self.forge_store.save_candidate(cand)
                            self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})
                            continue

                        # Update candidate with repaired terms
                        cand.terms = draft.terms
                        cand.label = draft.label
                        cand.strategy = draft.strategy
                        cand.base_reward_mode = draft.base_reward_mode

                        # Persist valid policy
                        policy_id = persist_candidate_policy(
                            forge_id=forge_id,
                            candidate_id=cand.id,
                            candidate=draft,
                            environment_id=forge.environment_id,
                            fitness_spec=forge.contract.fitness if forge.contract else None,
                        )
                        cand.policy_id = policy_id

                        # Create Lineage branch
                        if forge.lineage_root_id:
                            try:
                                parent_lineage = None
                                if cand.parent_id:
                                    parent_c = self.forge_store.get_candidate(forge_id, cand.parent_id)
                                    if parent_c:
                                        parent_lineage = parent_c.lineage_node_id
                                parent_lineage = parent_lineage or forge.lineage_root_id

                                node = self.lineage_store.create_branch(parent_lineage, {
                                    "hypothesis": cand.strategy,
                                    "environment_id": forge.environment_id,
                                    "algorithm_id": forge.algorithm_id,
                                    "config_snapshot": {
                                        "policy_id": policy_id,
                                        "base_reward_mode": cand.base_reward_mode,
                                        "terms": [t.model_dump() for t in cand.terms],
                                        "timesteps": timesteps,
                                        "seed": 42,
                                    },
                                })
                                cand.lineage_node_id = node["id"]
                            except Exception as e:
                                logger.warning(f"Could not branch lineage: {e}")

                        # Submit training job to queue
                        req = CreateJobRequest(
                            name=f"Forge {forge.id[:8]} G{gen} - {cand.label}",
                            environment=forge.environment_id,
                            algorithm=forge.algorithm_id,
                            episodes=20,
                            totalTimesteps=gen_plan[0]["cumulative_steps"] if gen_plan else timesteps,
                            rewardPolicyId=policy_id,
                            seed=42,
                            hyperparameters=job_hyperparameters(forge, robustness=not gen_plan),
                            tags={
                                "forge_id": forge_id,
                                "candidate_id": cand.id,
                                "role": "search",
                                "evaluate": "forge",
                                "eval_episodes": str(preset_cfg.get("eval_episodes", 5)),
                                **({"rung": "0"} if gen_plan else {}),
                            },
                        )
                        # Extra search seeds (rotation): the primary seed-42 job is created LAST so job_ids[-1] stays
                        # the candidate's main run (video, judge, diagnostics); the others only feed the mean score.
                        extra_job_ids: List[str] = []
                        for k in range(1, search_seeds):
                            xreq = copy.deepcopy(req)
                            xreq.seed = 42 + 100 * k
                            xreq.name = f"{req.name} (search seed {xreq.seed})"
                            xreq.tags = {**(req.tags or {}), "search_seed": str(k)}
                            extra_job_ids.append(self.queue_manager.create_job(xreq).id)
                        job = self.queue_manager.create_job(req)
                        cand.job_ids = extra_job_ids + [job.id]
                        cand.status = "queued"
                        self.forge_store.save_candidate(cand)
                        job_ids_to_await.extend(extra_job_ids + [job.id])
                        self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})

                    elif cand.status in ("queued", "training") and cand.job_ids:
                        job_ids_to_await.extend(cand.job_ids)

                # Step 2b: Await training jobs. A local model server (used for repairs or the
                # previous generation's judge/reflection) must leave the GPU before training runs.
                await self._release_model(provider)
                if job_ids_to_await:
                    # Safety net only (RQ enforces the hard per-job limit). Scale by the number of
                    # jobs because the wait includes time spent queued behind sibling candidates.
                    first_budget = gen_plan[0]["cumulative_steps"] if gen_plan else timesteps
                    cand_timeout = max(600.0, float(first_budget) / 200.0 * 3.0) * len(job_ids_to_await)
                    wait_results = await self._wait_for_jobs(job_ids_to_await, timeout=cand_timeout)
                    self._fail_candidates_for_missing_jobs(candidates, wait_results)
                    if gen_plan:
                        halving_marks = await self._run_halving(forge, gen, candidates, gen_plan, preset_cfg, timesteps)

                # Step 2c: Ingest results, run visual judge, and compute diagnostics
                # Pre-collect completed jobs and evaluation artifacts
                training_history_by_cand: Dict[str, List[Dict[str, Any]]] = {}
                for cand in candidates:
                    if cand.status in ("queued", "training"):
                        job_id = cand.job_ids[-1] if cand.job_ids else None
                        job = self.queue_manager.get_job(job_id) if job_id else None

                        if not job or job.status != JobStatus.COMPLETED:
                            cand.status = "failed"
                            cand.failure_reason = job.errorMessage if job and job.errorMessage else "Training failed or incomplete"
                            self.forge_store.save_candidate(cand)
                            self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})
                            continue

                        cand.session_ids = [job.sessionId] if job.sessionId else []
                        if cand.lineage_node_id and job.sessionId:
                            try:
                                self.lineage_store.attach_session(cand.lineage_node_id, job.sessionId, "completed")
                            except Exception:
                                pass

                        eval_data = None
                        training_history: List[Dict[str, Any]] = []
                        if job.sessionId:
                            try:
                                artifacts = RunArtifacts().latest(job.sessionId)
                                if artifacts:
                                    try:
                                        eval_file = RunArtifacts().file(job.sessionId, artifacts["run_id"], "forge_evaluation.json")
                                        if eval_file.is_file():
                                            eval_data = json.loads(eval_file.read_text())
                                    except (FileNotFoundError, ValueError):
                                        pass
                                    # Per-episode training log (shaped reward, fitness, length) feeds the
                                    # train curve and the reward/fitness divergence detector.
                                    try:
                                        terms_file = RunArtifacts().file(job.sessionId, artifacts["run_id"], "episode_terms.jsonl")
                                        if terms_file.is_file():
                                            for line in terms_file.read_text().splitlines():
                                                if line.strip():
                                                    training_history.append(json.loads(line))
                                    except (FileNotFoundError, ValueError):
                                        pass
                            except Exception:
                                pass

                        if not eval_data:
                            # Never substitute training reward for fitness: without the evaluation
                            # artifact there is no measured fitness for this candidate.
                            cand.status = "failed"
                            cand.failure_reason = "Evaluation artifact (forge_evaluation.json) missing after training"
                            self.forge_store.save_candidate(cand)
                            self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})
                            continue
                        if cand.id in halving_marks:
                            eval_data["halving"] = halving_marks[cand.id]
                        seed_fit = self._search_seed_fitness(
                            cand, eval_data, (halving_marks.get(cand.id) or {}).get("seed_job_ids", {}) if gen_plan else None)
                        if seed_fit:
                            agg = seed_fit.pop("aggregate")
                            eval_data["search_seeds"] = seed_fit
                            # the search score is the seed mean: funnel / progress / milestone / exploit rates too
                            for k in ("funnel_depth_mean", "progress_mean", "milestones", "exploit_checks"):
                                if agg.get(k) is not None:
                                    eval_data[k] = agg[k]
                        cand.evaluation = eval_data
                        training_history_by_cand[cand.id] = training_history
                        # Persist the measured evaluation now: the judge step below can wait a
                        # long time on an agent, and the stored row must not keep saying "queued"
                        # for a job that already finished.
                        cand.status = "training"
                        self.forge_store.save_candidate(cand)
                        self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})

                # In agent mode, batch visual judge calls into a single task per generation
                judge_map: Dict[str, Any] = {}
                completed_cands = [c for c in candidates if c.status in ("queued", "training") and c.evaluation]
                if forge.engine == "agent" and FORGE_AGENT_JUDGE and completed_cands:
                    batch_items = [
                        {
                            "candidate_id": c.id,
                            "label": c.label,
                            # Telemetry-overlaid composites when available (same schema/images API).
                            "keyframe_paths": packet_image_paths(c.evaluation or {}) or (c.evaluation or {}).get("keyframe_paths", []),
                            "telemetry": c.evaluation or {},
                        }
                        for c in completed_cands
                    ]
                    batch_verdict, judge_usage = await self._llm_thread(
                        evaluate_visual_alignment_batch,
                        goal=forge.goal,
                        environment_id=forge.environment_id,
                        candidates_data=batch_items,
                        provider=provider,
                    )
                    forge.usage.prompt_tokens += judge_usage.prompt_tokens
                    forge.usage.completion_tokens += judge_usage.completion_tokens
                    forge.usage.total_tokens += judge_usage.total_tokens
                    if judge_usage.cost_usd is not None:
                        forge.usage.cost_usd = (forge.usage.cost_usd or 0.0) + judge_usage.cost_usd

                    from .models import JudgeVerdict
                    for v in batch_verdict.verdicts:
                        judge_map[v.candidate_id] = JudgeVerdict(
                            alignment=v.alignment,
                            behavior_summary=v.behavior_summary,
                            matches_goal=v.matches_goal,
                            concerns=v.concerns,
                        )

                for cand in candidates:
                    if cand.status in ("queued", "training") and cand.evaluation:
                        eval_data = cand.evaluation
                        if cand.id in judge_map:
                            judge_verdict = judge_map[cand.id]
                        else:
                            keyframe_paths = eval_data.get("keyframe_paths", [])
                            judge_verdict, judge_usage = await self._llm_thread(
                                evaluate_visual_alignment,
                                goal=forge.goal,
                                environment_id=forge.environment_id,
                                keyframe_paths=keyframe_paths,
                                telemetry=eval_data,
                                provider=provider,
                                judge_packet_path=eval_data.get("judge_packet_path"),
                                random_fitness=(forge.settings or {}).get("random_baseline_fitness"),
                            )
                            forge.usage.prompt_tokens += judge_usage.prompt_tokens
                            forge.usage.completion_tokens += judge_usage.completion_tokens
                            forge.usage.total_tokens += judge_usage.total_tokens
                            if judge_usage.cost_usd is not None:
                                forge.usage.cost_usd = (forge.usage.cost_usd or 0.0) + judge_usage.cost_usd

                        cand.judge = judge_verdict

                        # Diagnostics & reward hacking detection
                        draft_cand = RewardCandidateDraft(
                            label=cand.label,
                            strategy=cand.strategy,
                            base_reward_mode=cand.base_reward_mode,
                            terms=cand.terms,
                        )
                        diagnostics, flags = compute_diagnostics(
                            eval_result=eval_data,
                            candidate=draft_cand,
                            fitness_spec=forge.contract.fitness,
                            training_history=training_history_by_cand.get(cand.id) or None,
                            random_fitness=float((forge.settings or {}).get("random_baseline_fitness") or 0.0),
                            judge_verdict=judge_verdict,
                            max_steps=int(eval_data.get("horizon") or FORGE_EVAL_MAX_STEPS),
                        )
                        ss = eval_data.get("search_seeds")
                        if ss and len(ss.get("fitness_per_seed", [])) > 1:
                            # Rank on the mean over the search seeds, not the single primary run.
                            diagnostics.fitness_mean = round(float(ss["mean"]), 4)
                        cand.diagnostics = diagnostics
                        cand.flags = flags
                        cand.score = diagnostics.fitness_mean
                        cand.status = "evaluated"

                        self.forge_store.save_candidate(cand)
                        self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})

                # Check generation progress
                evaluated_this_gen = [c for c in self.forge_store.list_candidates(forge_id) if c.generation == gen and c.status == "evaluated"]
                if not evaluated_this_gen:
                    forge.status = "failed"
                    forge.error = f"Generation {gen} produced zero successful candidates."
                    self.forge_store.update_forge(forge)
                    self._broadcast("forge_updated", forge.model_dump())
                    return

                if judge_uninformative(evaluated_this_gen):
                    self._mark_judge_uninformative(forge, gen)

                # Search early stop: a full-budget, unflagged candidate already reached FORGE_STOP_SCORE, so more
                # rounds cannot show much. Validation still runs on fresh seeds. Idempotent on resume.
                stop = search_stop_candidate(
                    [c for c in self.forge_store.list_candidates(forge_id) if c.status == "evaluated" and c.generation <= gen],
                    forge.contract.fitness.direction)
                if stop is not None and gen < total_generations - 1:
                    settings = dict(forge.settings or {})
                    settings["search_early_stop"] = {"after_generation": gen, "planned_generations": total_generations,
                                                     "candidate_id": stop.id, "score": stop.score,
                                                     "stop_score": float(os.environ["FORGE_STOP_SCORE"])}
                    forge.settings = settings
                    total_generations = gen + 1
                    forge.total_generations = total_generations
                    self.forge_store.update_forge(forge)
                    break

                # Plateau stop (opt-in via FORGE_PLATEAU_PATIENCE / plateau_patience): the best (fitness, funnel depth)
                # has not improved for N consecutive generations, so more rounds are unlikely to help.
                patience, min_delta = resolve_plateau(preset_cfg)
                if patience and gen < total_generations - 1:
                    all_ev = [c for c in self.forge_store.list_candidates(forge_id) if c.status == "evaluated" and c.generation <= gen]
                    direction = forge.contract.fitness.direction
                    hist = [generation_best([c for c in all_ev if c.generation == g], direction) for g in range(gen + 1)]
                    hist = [h for h in hist if h is not None]
                    if plateau_reached(hist, patience, min_delta):
                        best_f, best_d = max(hist)
                        settings = dict(forge.settings or {})
                        settings["search_plateau_stop"] = {"after_generation": gen, "planned_generations": total_generations,
                                                           "patience": patience, "min_delta": min_delta,
                                                           "best_fitness": best_f * (-1.0 if direction == "minimize" else 1.0),
                                                           "best_funnel_depth": best_d}
                        forge.settings = settings
                        total_generations = gen + 1
                        forge.total_generations = total_generations
                        self.forge_store.update_forge(forge)
                        break

                # Step 2d: Reflection and next generation proposal. Skipped when the next
                # generation already exists (forge resumed after a restart): re-seeding would
                # overwrite in-flight candidates and orphan their training jobs.
                if auto_iterate:
                    all_evaluated = [c for c in self.forge_store.list_candidates(forge_id) if c.status == "evaluated"]
                    if best_meets_threshold(all_evaluated, forge.contract.fitness):
                        total_generations = gen + 1
                        forge.total_generations = total_generations
                        self.forge_store.update_forge(forge)
                        break
                    if gen == total_generations - 1 and total_generations < max_generations:
                        total_generations += 1
                        forge.total_generations = total_generations
                        self.forge_store.update_forge(forge)
                next_gen_exists = any(c.generation == gen + 1 for c in self.forge_store.list_candidates(forge_id))
                if gen < total_generations - 1 and not next_gen_exists:
                    gen_judge_uninformative = judge_uninformative(evaluated_this_gen)
                    if gen_judge_uninformative:
                        self._mark_judge_uninformative(forge, gen)
                    horizons = [int((c.evaluation or {}).get("horizon") or 0) for c in evaluated_this_gen]
                    cands_summary = build_generation_feedback(
                        rank_candidates(evaluated_this_gen, direction=forge.contract.fitness.direction),
                        forge.contract.fitness,
                        horizon=max(horizons) if any(horizons) else None,
                        judge_uninformative=gen_judge_uninformative,
                        search_note=self._search_noise_note(forge),
                    )

                    reflection_draft = None
                    try:
                        reflection_draft, usage = await self._llm_thread(
                            reflect_and_propose,
                            goal=forge.goal,
                            environment_id=forge.environment_id,
                            fitness=forge.contract.fitness,
                            generation=gen,
                            candidates_summary=cands_summary,
                            candidate_count=candidate_count,
                            provider=provider,
                        )
                        forge.usage.prompt_tokens += usage.prompt_tokens
                        forge.usage.completion_tokens += usage.completion_tokens
                        forge.usage.total_tokens += usage.total_tokens
                        if usage.cost_usd is not None:
                            forge.usage.cost_usd = (forge.usage.cost_usd or 0.0) + usage.cost_usd
                    except Exception as e:
                        if self._preempting():
                            # The agent task was cancelled because this process is exiting;
                            # the restarted server redoes the reflection for real.
                            raise asyncio.CancelledError() from e
                        logger.warning(f"Reflection LLM call failed, using deterministic fallback: {e}")
                        is_agent_timeout = isinstance(e, AgentTimeout) or "Agent task" in str(e) or "timed out" in str(e).lower()
                        fallback_label = "fallback: agent did not respond" if is_agent_timeout else "fallback: weight perturbation (LLM unavailable)"
                        # Deterministic mutation fallback: ±30% weight perturbation
                        best = rank_candidates(evaluated_this_gen)[0]
                        mutated_terms = []
                        for t in best.terms:
                            factor = random.choice([0.7, 1.3])
                            mutated_terms.append(RewardTerm(
                                name=t.name,
                                expression=t.expression,
                                weight=round(t.weight * factor, 3),
                                intent=t.intent,
                            ))
                        fallback_cand = RewardCandidateDraft(
                            label=f"Refined {best.label[:25]}",
                            strategy=fallback_label,
                            base_reward_mode=best.base_reward_mode,
                            terms=mutated_terms,
                            parent_candidate_id=best.id,
                        )
                        from .models import ReflectionDraft, CandidateVerdict
                        analysis_msg = (
                            "Automatic reflection fallback applied: MCP agent did not respond within timeout."
                            if is_agent_timeout
                            else "Automatic reflection fallback applied due to LLM provider unavailability."
                        )
                        reflection_draft = ReflectionDraft(
                            analysis=analysis_msg,
                            per_candidate=[
                                CandidateVerdict(candidate_id=c.id, verdict="promising" if not c.flags else "hacking", reason="Automated verdict")
                                for c in evaluated_this_gen
                            ],
                            next_candidates=[fallback_cand],
                        )

                    self.forge_store.save_reflection(forge_id, gen, reflection_draft.model_dump())
                    self._broadcast("forge_reflection", {"forge_id": forge_id, "generation": gen, "reflection": reflection_draft.model_dump()})

                    # Seed next generation candidates as drafts
                    for idx, next_draft in enumerate(reflection_draft.next_candidates):
                        next_c = RewardCandidate(
                            id=f"{forge_id}_c_g{gen+1}_{idx}",
                            forge_id=forge_id,
                            generation=gen + 1,
                            parent_id=next_draft.parent_candidate_id,
                            label=next_draft.label,
                            strategy=next_draft.strategy,
                            base_reward_mode=next_draft.base_reward_mode,
                            terms=next_draft.terms,
                            status="draft",
                        )
                        self.forge_store.save_candidate(next_c)

            # 3. Final Multi-Seed Validation
            forge.status = "validating"
            self.forge_store.update_forge(forge)
            self._broadcast("forge_updated", forge.model_dump())

            all_candidates = self.forge_store.list_candidates(forge_id)
            evaluated = [c for c in all_candidates if c.status == "evaluated" and c.score is not None]
            ranked = rank_candidates(evaluated, direction=forge.contract.fitness.direction)

            if ranked:
                await self._validate(forge, ranked, preset_cfg, provider)

            # 4. Finalize & report
            forge = self.forge_store.get_forge(forge_id)
            forge.status = "completed"
            report_data = build_report_data(forge)
            forge.report = report_data
            self.forge_store.update_forge(forge)
            self._broadcast("forge_updated", forge.model_dump())
            logger.info(f"Forge {forge_id} completed successfully")

        except asyncio.CancelledError:
            logger.info(f"Forge {forge_id} task was cancelled")
        except Exception as e:
            if self._preempting():
                logger.warning(f"Forge {forge_id} step interrupted by preemption/shutdown ({e!r}); stays running for resume")
                return
            logger.error(f"Forge {forge_id} encountered fatal error: {e}", exc_info=True)
            self.forge_store.update_forge_status(forge_id, "failed", error=str(e))
            forge = self.forge_store.get_forge(forge_id, include_children=False)
            if forge:
                forge.status = "failed"
                forge.error = str(e)
                self._broadcast("forge_updated", forge.model_dump())
        finally:
            if provider is not None:
                end = getattr(provider, "end_generation", None)
                if callable(end):
                    try:
                        end()
                    except Exception as e:
                        logger.warning(f"Releasing the local model at forge end failed: {e}")


_forge_orchestrator: Optional[ForgeOrchestrator] = None


def get_forge_orchestrator() -> ForgeOrchestrator:
    global _forge_orchestrator
    if _forge_orchestrator is None:
        _forge_orchestrator = ForgeOrchestrator()
    return _forge_orchestrator
