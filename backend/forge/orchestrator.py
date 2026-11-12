import asyncio
import copy
import json
import logging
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
    SEARCH_TIMESTEPS,
    VALIDATION_TIMESTEPS,
    VALIDATION_SEEDS,
    MAX_REPAIR_ROUNDS,
    PROMPT_VERSION,
    FORGE_AGENT_JUDGE,
)
from .agent_bridge import AgentTimeout
from .designer import reflect_and_propose, repair
from .diagnostics import compute_diagnostics, rank_candidates
from .judge import evaluate_visual_alignment, evaluate_visual_alignment_batch
from .llm import get_llm_provider
from .models import (
    ForgeRecord,
    RewardCandidate,
    RewardCandidateDraft,
    RewardTerm,
    Diagnostics,
)
from .report import build_report_data
from .validator import (
    validate_candidate_static,
    validate_candidate_dry_run,
    persist_candidate_policy,
)

logger = logging.getLogger(__name__)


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

    async def resume_all(self) -> None:
        """Reconcile active forges on server restart."""
        forges = self.forge_store.list_forges()
        for f in forges:
            if f.get("status") in ("running", "validating"):
                fid = f["id"]
                logger.info(f"Resuming active Forge {fid} on startup")
                # Agent tasks from the previous process have no live waiter anymore.
                try:
                    self.forge_store.cancel_agent_tasks_for_forge(fid)
                except Exception:
                    pass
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

    async def _wait_for_jobs(self, job_ids: List[str], timeout: float = 3600.0) -> Dict[str, Dict[str, Any]]:
        """Wait for a batch of queue jobs to finish."""
        from rq.job import Job as RQJob
        results: Dict[str, Dict[str, Any]] = {}
        for jid in job_ids:
            if jid not in self.job_completion_events:
                self.job_completion_events[jid] = asyncio.Event()

        # Check existing status first
        for jid in job_ids:
            job = self.queue_manager.get_job(jid)
            if job and job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                results[jid] = {
                    "success": job.status == JobStatus.COMPLETED,
                    "job": job,
                }
                self.job_completion_events[jid].set()

        pending = [jid for jid in job_ids if jid not in results]
        start_time = asyncio.get_event_loop().time()

        while pending:
            # Check for timeout
            if (asyncio.get_event_loop().time() - start_time) > timeout:
                logger.error(f"Timed out waiting for jobs: {pending}")
                for jid in list(pending):
                    await self.queue_manager.on_training_failed(jid, "Training timed out (wall-clock limit exceeded)")
                    self.job_completion_events[jid].set()
                break

            # Poll RQ jobs directly in Redis as safety net to catch worker import errors / crashes
            for jid in list(pending):
                job = self.queue_manager.get_job(jid)
                if job and job.rqJobId:
                    try:
                        rq_job = RQJob.fetch(job.rqJobId, connection=self.queue_manager.redis)
                        rq_status = rq_job.get_status()
                        if rq_status in ("failed", "stopped", "canceled"):
                            exc = rq_job.exc_info or f"RQ job marked {rq_status}"
                            await self.queue_manager.on_training_failed(jid, str(exc))
                            self.job_completion_events[jid].set()
                        elif rq_status == "finished":
                            try:
                                redis_data = self.queue_manager.redis.hget("job_queue:jobs", jid)
                                if redis_data:
                                    from jobs.models import Job
                                    raw_str = redis_data.decode("utf-8") if isinstance(redis_data, bytes) else redis_data
                                    updated_job = Job.from_json(raw_str)
                                    self.queue_manager.jobs[jid] = updated_job
                                    job = updated_job
                            except Exception as re_err:
                                logger.warning(f"Could not reload finished job {jid} from Redis: {re_err}")
                            if job and job.status != JobStatus.COMPLETED:
                                job.status = JobStatus.COMPLETED
                            await self.queue_manager.on_training_completed(jid, {}, job.videoPath if job else None, None)
                            self.job_completion_events[jid].set()
                        elif rq_status == "started" and job.status == JobStatus.QUEUED:
                            job.status = JobStatus.RUNNING
                            cand = self._find_candidate_for_job(jid)
                            if cand and cand.status == "queued":
                                cand.status = "training"
                                self.forge_store.save_candidate(cand)
                                self._broadcast("forge_candidate_updated", {"forge_id": cand.forge_id, "candidate": cand.model_dump()})
                    except Exception:
                        pass

            # Wait on any event with 2s timeout safety net
            wait_tasks = [asyncio.create_task(self.job_completion_events[jid].wait()) for jid in pending]
            done, not_done = await asyncio.wait(wait_tasks, timeout=2.0, return_when=asyncio.FIRST_COMPLETED)
            for t in not_done:
                t.cancel()

            for jid in list(pending):
                job = self.queue_manager.get_job(jid)
                if self.job_completion_events[jid].is_set() or (job and job.status in (JobStatus.COMPLETED, JobStatus.FAILED)):
                    results[jid] = {
                        "success": job.status == JobStatus.COMPLETED if job else False,
                        "job": job,
                    }
                    pending.remove(jid)

        return results

    async def _run(self, forge_id: str) -> None:
        """Core async generation loop."""
        try:
            forge = self.forge_store.get_forge(forge_id)
            if not forge:
                return

            preset_cfg = PRESETS.get(forge.preset) or PRESETS.get("standard") or {"generations": 1, "candidates": 1, "validation_seeds": 1}
            total_generations = preset_cfg["generations"]
            candidate_count = preset_cfg["candidates"]
            timesteps = SEARCH_TIMESTEPS.get(forge.environment_id, 30_000)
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
            for gen in range(total_generations):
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
                                draft, usage = await asyncio.to_thread(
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
                            cand.validation_errors.extend(dry_errs)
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
                            totalTimesteps=timesteps,
                            rewardPolicyId=policy_id,
                            seed=42,
                            tags={
                                "forge_id": forge_id,
                                "candidate_id": cand.id,
                                "role": "search",
                                "evaluate": "forge",
                                "eval_episodes": str(preset_cfg.get("eval_episodes", 5)),
                            },
                        )
                        job = self.queue_manager.create_job(req)
                        cand.job_ids = [job.id]
                        cand.status = "queued"
                        self.forge_store.save_candidate(cand)
                        job_ids_to_await.append(job.id)
                        self._broadcast("forge_candidate_updated", {"forge_id": forge_id, "candidate": cand.model_dump()})

                    elif cand.status in ("queued", "training") and cand.job_ids:
                        job_ids_to_await.extend(cand.job_ids)

                # Step 2b: Await training jobs
                if job_ids_to_await:
                    cand_timeout = max(180.0, float(timesteps) / 200.0 * 3.0)
                    await self._wait_for_jobs(job_ids_to_await, timeout=cand_timeout)

                # Step 2c: Ingest results, run visual judge, and compute diagnostics
                # Pre-collect completed jobs and evaluation artifacts
                training_history_by_cand: Dict[str, List[Dict[str, Any]]] = {}
                for cand in candidates:
                    if cand.status in ("queued", "training"):
                        job_id = cand.job_ids[0] if cand.job_ids else None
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
                        cand.evaluation = eval_data
                        training_history_by_cand[cand.id] = training_history

                # In agent mode, batch visual judge calls into a single task per generation
                judge_map: Dict[str, Any] = {}
                completed_cands = [c for c in candidates if c.status in ("queued", "training") and c.evaluation]
                if forge.engine == "agent" and FORGE_AGENT_JUDGE and completed_cands:
                    batch_items = [
                        {
                            "candidate_id": c.id,
                            "label": c.label,
                            "keyframe_paths": (c.evaluation or {}).get("keyframe_paths", []),
                            "telemetry": c.evaluation or {},
                        }
                        for c in completed_cands
                    ]
                    batch_verdict, judge_usage = await asyncio.to_thread(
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
                            judge_verdict, judge_usage = await asyncio.to_thread(
                                evaluate_visual_alignment,
                                goal=forge.goal,
                                environment_id=forge.environment_id,
                                keyframe_paths=keyframe_paths,
                                telemetry=eval_data,
                                provider=provider,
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
                        )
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

                # Step 2d: Reflection and next generation proposal
                if gen < total_generations - 1:
                    summary_lines = []
                    for c in evaluated_this_gen:
                        flag_summary = ", ".join(f.code for f in c.flags) if c.flags else "clean"
                        summary_lines.append(
                            f"- Candidate '{c.label}' (id: {c.id}): fitness_mean={c.diagnostics.fitness_mean if c.diagnostics else c.score:.2f}, flags=[{flag_summary}], strategy={c.strategy}"
                        )
                    cands_summary = "\n".join(summary_lines)

                    reflection_draft = None
                    try:
                        reflection_draft, usage = await asyncio.to_thread(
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
                winner = ranked[0]
                val_timesteps = VALIDATION_TIMESTEPS.get(forge.environment_id, 60_000)
                val_seeds = VALIDATION_SEEDS[:preset_cfg["validation_seeds"]]

                treatment_job_ids = []
                baseline_job_ids = []

                # Submit treatment runs (winner's reward policy)
                for s in val_seeds:
                    treq = CreateJobRequest(
                        name=f"Val Treatment Seed {s} - {winner.label}",
                        environment=forge.environment_id,
                        algorithm=forge.algorithm_id,
                        episodes=20,
                        totalTimesteps=val_timesteps,
                        rewardPolicyId=winner.policy_id,
                        seed=s,
                        tags={"forge_id": forge_id, "role": "validation", "seed": str(s), "evaluate": "forge"},
                    )
                    tjob = self.queue_manager.create_job(treq)
                    treatment_job_ids.append(tjob.id)

                    breq = CreateJobRequest(
                        name=f"Val Baseline Seed {s} - Default",
                        environment=forge.environment_id,
                        algorithm=forge.algorithm_id,
                        episodes=20,
                        totalTimesteps=val_timesteps,
                        rewardPolicyId=None,
                        seed=s,
                        tags={"forge_id": forge_id, "role": "baseline", "seed": str(s), "evaluate": "forge"},
                    )
                    bjob = self.queue_manager.create_job(breq)
                    baseline_job_ids.append(bjob.id)

                await self._wait_for_jobs(treatment_job_ids + baseline_job_ids)

                # Process validation runs using study_statistics
                from policy_loop.study_statistics import summarize_condition, compare_conditions

                def collect_runs(jids: List[str]) -> List[Dict[str, Any]]:
                    runs = []
                    for jid in jids:
                        job = self.queue_manager.get_job(jid)
                        if not job:
                            continue
                        episodes = []
                        video_url = None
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
                        })
                    return runs

                treatment_runs = collect_runs(treatment_job_ids)
                baseline_runs = collect_runs(baseline_job_ids)

                t_summary = summarize_condition(treatment_runs, val_seeds, metric="fitness")
                b_summary = summarize_condition(baseline_runs, val_seeds, metric="fitness")
                comparison = compare_conditions(b_summary, t_summary)
                # One recorded rollout per arm for the report's side-by-side comparison.
                b_summary["video_url"] = next((r["video_url"] for r in baseline_runs if r.get("video_url")), None)
                t_summary["video_url"] = next((r["video_url"] for r in treatment_runs if r.get("video_url")), None)

                self.forge_store.save_validation(forge_id, b_summary, t_summary, comparison)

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
            logger.error(f"Forge {forge_id} encountered fatal error: {e}", exc_info=True)
            self.forge_store.update_forge_status(forge_id, "failed", error=str(e))
            forge = self.forge_store.get_forge(forge_id, include_children=False)
            if forge:
                forge.status = "failed"
                forge.error = str(e)
                self._broadcast("forge_updated", forge.model_dump())


_forge_orchestrator: Optional[ForgeOrchestrator] = None


def get_forge_orchestrator() -> ForgeOrchestrator:
    global _forge_orchestrator
    if _forge_orchestrator is None:
        _forge_orchestrator = ForgeOrchestrator()
    return _forge_orchestrator
