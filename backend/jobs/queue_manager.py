"""
Job Queue Manager - Core Orchestration Layer

Manages the experiment queue using RQ (Redis Queue) for distributed task processing.
Handles job lifecycle, priority queues, streaming modes, and integration with RLManager.

Architecture:
- RQ handles job persistence, worker management, and priority queues
- JobQueueManager handles business logic, WebSocket streaming, and job tracking
- Lightweight vs Full streaming based on whether job is being actively watched
"""

import asyncio
import dataclasses
import json
import logging
import os
import time
import uuid
from typing import Dict, Any, Optional, List, Set, Callable
from datetime import datetime
import threading

from redis import Redis
from rq import Queue
from rq.job import Job as RQJob
from rq.exceptions import NoSuchJobError

from jobs.models import (
    Job, JobStatus, JobPriority, CreateJobRequest, QueueStats,
    JobHistoryData, JobId, SessionId, RQJobId
)
from utils.serialization import create_websocket_message
from utils.monitoring import ResourceMonitor
from utils.metrics_persistence import get_metrics_persistence

logger = logging.getLogger(__name__)

# Hard wall-clock limit RQ enforces per training job (training + in-worker forge evaluation).
JOB_TIMEOUT_S = 4 * 60 * 60

# Job statuses after which nothing else will happen to a job.
TERMINAL_STATUSES = (JobStatus.COMPLETED, JobStatus.FAILED)


class JobQueueManager:
    """
    Manages the experiment queue with RQ integration.

    Features:
    - Priority-based job execution (high > normal > low)
    - Max concurrent job limit enforcement
    - Job persistence via Redis
    - Real-time progress tracking
    - Dual streaming modes (lightweight vs full)
    - Watch/unwatch tracking for optimization
    """

    def __init__(
        self,
        rl_manager,
        redis_conn: Redis,
        max_concurrent: int = 3,
        broadcast_callback: Optional[Callable] = None,
        requeue_orphans: Optional[bool] = None,
    ):
        """
        Initialize Job Queue Manager.

        Args:
            rl_manager: RLManager instance for training execution
            redis_conn: Redis connection for RQ
            max_concurrent: Maximum concurrent running jobs
            broadcast_callback: Async function to broadcast WebSocket messages
        """
        self.rl_manager = rl_manager
        self.redis = redis_conn
        self.max_concurrent = max_concurrent
        self.broadcast_callback = broadcast_callback
        # When True, forge-tagged jobs that RQ still shows as "started" (or failed because their worker/work-horse
        # died) are put back on their queue at startup instead of being waited on / failed. Only safe when no
        # RQ worker from the previous process survives, so it is opt-in: scripts/run_gpu_forge_local.sh sets
        # FORGE_REQUEUE_ORPHANS=1 on a gflow restart (GFLOW_RESTART_COUNT > 0), where the whole stack was killed.
        self.requeue_orphans = (os.getenv("FORGE_REQUEUE_ORPHANS") == "1") if requeue_orphans is None else requeue_orphans

        # RQ Priority Queues (workers process in order: high, normal, low)
        self.high_queue = Queue('high', connection=redis_conn)
        self.normal_queue = Queue('normal', connection=redis_conn)
        self.low_queue = Queue('low', connection=redis_conn)

        # Job tracking
        self.jobs: Dict[JobId, Job] = {}  # All jobs (in-memory cache)
        self.job_to_session: Dict[JobId, SessionId] = {}  # Job -> RLManager session mapping
        self.session_to_job: Dict[SessionId, JobId] = {}  # Reverse mapping
        self.rq_job_to_job: Dict[RQJobId, JobId] = {}  # RQ job ID -> our job ID

        # Watch tracking for streaming optimization
        self.watched_jobs: Dict[JobId, Set[str]] = {}  # job_id -> set of connection_ids
        self.watch_lock = threading.Lock()

        # Update throttling
        self.last_update_times: Dict[JobId, float] = {}  # job_id -> timestamp
        self.update_lock = threading.Lock()

        # Resource monitoring
        self.resource_monitor = ResourceMonitor()

        # Job ordering (for drag-and-drop reordering)
        self.job_order: List[JobId] = []  # Ordered list of job IDs

        # Metrics persistence
        self.metrics_persistence = get_metrics_persistence(redis_conn)

        # Completion listeners for reactive orchestrator notifications
        self.completion_listeners: List[Callable] = []

        # Strong references to fire-and-forget broadcast tasks (the loop only holds weak refs)
        self._background_tasks: Set[asyncio.Task] = set()

        logger.info(
            f"JobQueueManager initialized with max_concurrent={max_concurrent}, "
            f"RQ queues: high, normal, low"
        )

        # Verify RQ worker function import path at startup
        try:
            import rq.utils
            rq.utils.import_attribute('jobs.worker.execute_training_job')
            logger.info("✓ Verified RQ worker entrypoint: jobs.worker.execute_training_job")
        except Exception as e:
            logger.error(f"✗ FATAL: Cannot resolve RQ worker entrypoint 'jobs.worker.execute_training_job': {e}")

        # Load existing jobs from Redis on startup
        self._load_jobs_from_redis()

    def add_completion_listener(self, callback: Callable):
        """Register a callback invoked when any job completes or fails."""
        if callback not in self.completion_listeners:
            self.completion_listeners.append(callback)

    def remove_completion_listener(self, callback: Callable):
        """Unregister a completion callback."""
        if callback in self.completion_listeners:
            self.completion_listeners.remove(callback)

    # ============================================================================
    # JOB CRUD OPERATIONS
    # ============================================================================

    def create_job(self, request: CreateJobRequest) -> Job:
        """
        Create a new job and enqueue it in RQ.

        Args:
            request: Job creation request with all parameters

        Returns:
            Created Job instance

        Raises:
            ValueError: If validation fails
        """
        job_id = str(uuid.uuid4())
        job = request.to_job(job_id)

        # Select RQ queue based on priority
        rq_queue = self._get_queue_for_priority(job.priority)

        # Enqueue the training task in RQ
        rq_job = rq_queue.enqueue(
            'jobs.worker.execute_training_job',  # Worker function
            job_id,  # Pass as positional argument
            # RQ 1.x only recognises `job_timeout`; a bare `timeout=` kwarg is forwarded to the
            # worker function and the job silently gets RQ's 180 s default.
            job_timeout=JOB_TIMEOUT_S,
            result_ttl=86400,  # Keep results for 24 hours
            failure_ttl=86400,  # Keep failures for 24 hours
        )

        job.rqJobId = rq_job.id
        job.status = JobStatus.QUEUED

        # Store job
        self.jobs[job_id] = job
        self.rq_job_to_job[rq_job.id] = job_id
        self.job_order.append(job_id)

        # Update queue positions
        self._update_queue_positions()

        # Persist to Redis
        self._save_job_to_redis(job)
        self._save_job_order_to_redis()

        logger.info(f"Created job {job_id} ({job.name}) with RQ job {rq_job.id}, priority={job.priority.value}")

        return job

    def get_job(self, job_id: JobId) -> Optional[Job]:
        """Get job by ID."""
        return self.jobs.get(job_id)

    def list_jobs(self, status_filter: Optional[JobStatus] = None) -> List[Job]:
        """
        List all jobs, optionally filtered by status.

        Args:
            status_filter: If provided, only return jobs with this status

        Returns:
            List of jobs in queue order
        """
        jobs = [self.jobs[jid] for jid in self.job_order if jid in self.jobs]

        if status_filter:
            jobs = [j for j in jobs if j.status == status_filter]

        return jobs

    def update_job(self, job_id: JobId, updates: Dict[str, Any]) -> Optional[Job]:
        """
        Update job fields.

        Args:
            job_id: Job ID to update
            updates: Dictionary of field updates

        Returns:
            Updated job or None if not found
        """
        job = self.jobs.get(job_id)
        if not job:
            return None

        # Apply updates
        for key, value in updates.items():
            if hasattr(job, key):
                setattr(job, key, value)

        # Persist changes
        self._save_job_to_redis(job)

        return job

    def delete_job(self, job_id: JobId) -> bool:
        """
        Delete a job from the queue.

        Only allows deletion of queued, completed, or failed jobs.
        Running jobs must be stopped first.

        Args:
            job_id: Job ID to delete

        Returns:
            True if deleted successfully, False otherwise
        """
        job = self.jobs.get(job_id)
        if not job:
            logger.warning(f"Cannot delete job {job_id}: not found")
            return False

        # Prevent deletion of running jobs
        if job.status == JobStatus.RUNNING:
            logger.warning(f"Cannot delete job {job_id}: job is running, stop it first")
            return False

        # Cancel RQ job if it exists
        if job.rqJobId:
            try:
                rq_job = RQJob.fetch(job.rqJobId, connection=self.redis)
                rq_job.cancel()
                logger.info(f"Cancelled RQ job {job.rqJobId}")
            except NoSuchJobError:
                logger.debug(f"RQ job {job.rqJobId} not found (already completed)")
            except Exception as e:
                logger.error(f"Error cancelling RQ job {job.rqJobId}: {e}")

        # Clean up session if it exists
        if job.sessionId:
            try:
                self.rl_manager.delete_session(job.sessionId)
                logger.info(f"Deleted RLManager session {job.sessionId}")
            except Exception as e:
                logger.error(f"Error deleting session {job.sessionId}: {e}")

        # Remove from tracking
        self.jobs.pop(job_id, None)
        self.job_order.remove(job_id)
        if job.sessionId:
            self.job_to_session.pop(job_id, None)
            self.session_to_job.pop(job.sessionId, None)
        if job.rqJobId:
            self.rq_job_to_job.pop(job.rqJobId, None)

        # Remove from Redis
        self.redis.hdel('job_queue:jobs', job_id)
        self._save_job_order_to_redis()

        logger.info(f"Deleted job {job_id}")
        return True

    # ============================================================================
    # JOB CONTROL OPERATIONS
    # ============================================================================

    async def pause_job(self, job_id: JobId) -> bool:
        """
        Pause a running job.

        Args:
            job_id: Job ID to pause

        Returns:
            True if paused successfully, False otherwise
        """
        job = self.jobs.get(job_id)
        if not job or job.status != JobStatus.RUNNING:
            logger.warning(f"Cannot pause job {job_id}: not running")
            return False

        if not job.sessionId:
            logger.error(f"Cannot pause job {job_id}: no session ID")
            return False

        # Pause the RLManager session
        try:
            success = self.rl_manager.pause_training(job.sessionId)
        except ValueError as e:
            logger.error(f"Cannot pause job {job_id}: {e}")
            job.status = JobStatus.FAILED
            job.errorMessage = f"Session not found: {e}"
            self._save_job_to_redis(job)
            return False

        if success:
            job.status = JobStatus.PAUSED
            self._save_job_to_redis(job)
            logger.info(f"Paused job {job_id}")

        return success

    async def resume_job(self, job_id: JobId) -> bool:
        """
        Resume a paused job.

        Args:
            job_id: Job ID to resume

        Returns:
            True if resumed successfully, False otherwise
        """
        job = self.jobs.get(job_id)
        if not job or job.status != JobStatus.PAUSED:
            logger.warning(f"Cannot resume job {job_id}: not paused")
            return False

        if not job.sessionId:
            logger.error(f"Cannot resume job {job_id}: no session ID")
            return False

        # Resume the RLManager session
        try:
            success = self.rl_manager.resume_training(job.sessionId)
        except ValueError as e:
            logger.error(f"Cannot resume job {job_id}: {e}")
            job.status = JobStatus.FAILED
            job.errorMessage = f"Session not found: {e}"
            self._save_job_to_redis(job)
            return False

        if success:
            job.status = JobStatus.RUNNING
            self._save_job_to_redis(job)
            logger.info(f"Resumed job {job_id}")

        return success

    async def stop_job(self, job_id: JobId) -> bool:
        """
        Stop a running or paused job.

        Args:
            job_id: Job ID to stop

        Returns:
            True if stopped successfully, False otherwise
        """
        job = self.jobs.get(job_id)
        if not job:
            logger.warning(f"Cannot stop job {job_id}: not found")
            return False

        if job.status not in [JobStatus.RUNNING, JobStatus.PAUSED, JobStatus.QUEUED]:
            logger.warning(f"Cannot stop job {job_id}: already {job.status.value}")
            return False

        was_queued = job.status == JobStatus.QUEUED

        # Cancel / stop the RQ job. cancel() only dequeues; a started job needs a stop command.
        if job.rqJobId:
            try:
                rq_job = RQJob.fetch(job.rqJobId, connection=self.redis)
                rq_status = rq_job.get_status(refresh=True)
                rq_status = getattr(rq_status, "value", rq_status)
                if rq_status == "started":
                    from rq.command import send_stop_job_command
                    send_stop_job_command(self.redis, job.rqJobId)
                    logger.info(f"Sent stop command to RQ job {job.rqJobId}")
                else:
                    rq_job.cancel()
                    logger.info(f"Cancelled RQ job {job.rqJobId}")
            except NoSuchJobError:
                logger.debug(f"RQ job {job.rqJobId} not found (already finished)")
            except Exception as e:
                logger.error(f"Error cancelling RQ job: {e}")

        if was_queued:
            job.status = JobStatus.FAILED
            job.completedAt = datetime.utcnow().isoformat()
            job.errorMessage = "Cancelled before start"
            self._save_job_to_redis(job)
            logger.info(f"Cancelled queued job {job_id}")
            return True

        # Stop RLManager session
        if job.sessionId:
            try:
                self.rl_manager.stop_training(job.sessionId)
            except Exception as e:
                logger.error(f"Error stopping session: {e}")

        job.status = JobStatus.FAILED  # Mark as failed since it was stopped manually
        job.completedAt = datetime.utcnow().isoformat()
        job.errorMessage = "Stopped by user"
        self._save_job_to_redis(job)

        logger.info(f"Stopped job {job_id}")
        return True

    # ============================================================================
    # QUEUE MANAGEMENT
    # ============================================================================

    def reorder_jobs(self, job_order: List[JobId]) -> bool:
        """
        Reorder jobs in the queue (for drag-and-drop).

        Only affects queued jobs. Running/completed jobs maintain their position.

        Args:
            job_order: New order of job IDs

        Returns:
            True if reordered successfully, False otherwise
        """
        # Validate all job IDs exist
        if not all(jid in self.jobs for jid in job_order):
            logger.error("Invalid job order: some job IDs not found")
            return False

        # The client typically sends only the QUEUED subset when
        # reordering via drag-and-drop.  Replacing job_order verbatim
        # would drop running/completed/failed jobs from the list while
        # they remain in self.jobs — recreating the stats-vs-list zombie
        # mismatch (get_queue_stats counts self.jobs, list_jobs walks
        # job_order).  Preserve any existing job that was omitted from
        # the new order, then append any orphan still in self.jobs, so
        # the two views stay consistent.  This also matches the
        # documented behaviour: "Running/completed jobs maintain their
        # position."
        new_order = list(job_order)
        provided = set(job_order)
        for jid in self.job_order:
            if jid not in provided and jid in self.jobs:
                new_order.append(jid)
                provided.add(jid)
        for jid in self.jobs:
            if jid not in provided:
                new_order.append(jid)
                provided.add(jid)
        self.job_order = new_order
        self._update_queue_positions()
        self._save_job_order_to_redis()

        logger.info(f"Reordered {len(job_order)} jobs")
        return True

    def clear_completed_jobs(self) -> int:
        """
        Remove all completed and failed jobs from the queue.

        Returns:
            Number of jobs removed
        """
        completed_jobs = [
            jid for jid in self.job_order
            if self.jobs.get(jid) and self.jobs[jid].status in [JobStatus.COMPLETED, JobStatus.FAILED]
        ]

        count = 0
        for job_id in completed_jobs:
            if self.delete_job(job_id):
                count += 1

        logger.info(f"Cleared {count} completed/failed jobs")
        return count

    async def delete_all_jobs(self) -> int:
        """
        Deletes all jobs from the queue.

        Stops any running or paused jobs before deleting.

        Returns:
            The number of jobs deleted.
        """
        job_ids = list(self.jobs.keys())
        count = 0
        for job_id in job_ids:
            job = self.jobs.get(job_id)
            if not job:
                continue

            if job.status in [JobStatus.RUNNING, JobStatus.PAUSED]:
                await self.stop_job(job_id)

            if self.delete_job(job_id):
                count += 1
        
        logger.info(f"Deleted {count} jobs")
        return count

    def update_max_concurrent(self, max_concurrent: int):
        """
        Update the maximum number of concurrent jobs.

        Args:
            max_concurrent: New maximum (must be >= 1)
        """
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")

        self.max_concurrent = max_concurrent
        self.redis.set('job_queue:max_concurrent', max_concurrent)

        logger.info(f"Updated max_concurrent to {max_concurrent}")

    def get_queue_stats(self) -> QueueStats:
        """
        Get current queue statistics and resource usage.

        Returns:
            QueueStats object with counts and resource metrics
        """
        # Count jobs by status
        status_counts = {status: 0 for status in JobStatus}
        for job in self.jobs.values():
            status_counts[job.status] += 1

        # Get resource usage
        cpu_stats = self.resource_monitor.get_current_stats()
        gpu_usage = self._get_gpu_usage()

        return QueueStats(
            queuedCount=status_counts[JobStatus.QUEUED],
            runningCount=status_counts[JobStatus.RUNNING],
            pausedCount=status_counts[JobStatus.PAUSED],
            completedCount=status_counts[JobStatus.COMPLETED],
            failedCount=status_counts[JobStatus.FAILED],
            totalCount=len(self.jobs),
            maxConcurrent=self.max_concurrent,
            gpuUsage=gpu_usage,
            cpuCores=cpu_stats.get('cpu_cores', 0),
            cpuPerCoreUsage=cpu_stats.get('cpu_per_core', [])
        )

    # ============================================================================
    # WATCH TRACKING (for streaming optimization)
    # ============================================================================

    def start_watching_job(self, job_id: JobId, connection_id: str):
        """
        Mark a job as being actively watched by a client.

        When a job is watched, full streaming mode is enabled.

        Args:
            job_id: Job ID being watched
            connection_id: WebSocket connection ID of the watcher
        """
        with self.watch_lock:
            if job_id not in self.watched_jobs:
                self.watched_jobs[job_id] = set()

            self.watched_jobs[job_id].add(connection_id)

            watcher_count = len(self.watched_jobs[job_id])
            logger.info(f"Connection {connection_id} started watching job {job_id} ({watcher_count} watchers)")

    def stop_watching_job(self, job_id: JobId, connection_id: str):
        """
        Mark a job as no longer being watched by a client.

        When no clients are watching, lightweight streaming mode is used.

        Args:
            job_id: Job ID no longer being watched
            connection_id: WebSocket connection ID of the watcher
        """
        with self.watch_lock:
            if job_id in self.watched_jobs:
                self.watched_jobs[job_id].discard(connection_id)

                # Remove empty sets
                if not self.watched_jobs[job_id]:
                    del self.watched_jobs[job_id]
                    logger.info(f"Job {job_id} no longer being watched (switching to lightweight mode)")
                else:
                    logger.info(f"Connection {connection_id} stopped watching job {job_id} ({len(self.watched_jobs[job_id])} watchers remain)")

    def is_job_watched(self, job_id: JobId) -> bool:
        """Check if a job is being actively watched by any client."""
        with self.watch_lock:
            return job_id in self.watched_jobs and len(self.watched_jobs[job_id]) > 0

    # ============================================================================
    # TRAINING CALLBACKS (called by RQ worker)
    # ============================================================================

    async def on_training_update(self, job_id: JobId, update_data: Dict[str, Any]):
        """
        Called when training progress update is received.

        Implements dual streaming mode:
        - Full metrics if job is being watched
        - Lightweight metrics if job is not being watched

        Args:
            job_id: Job ID being updated
            update_data: Training metrics from RLManager
        """
        job = self.jobs.get(job_id)
        if not job:
            logger.debug(f"Received update for unknown job {job_id}")
            return

        # Update job progress safely handling null values
        job.update_progress(
            current_episode=int(update_data.get('episode', 0) or 0),
            average_reward=float(update_data.get('average_reward', 0.0) or 0.0),
            best_reward=float(update_data.get('best_reward', 0.0) or 0.0),
            time_elapsed=int(update_data.get('elapsed_time_seconds', 0) or 0),
            estimated_time_remaining=int(update_data.get('estimated_time_remaining_seconds', 0) or 0)
        )

        # Throttle updates based on watch status
        if not self._should_send_update(job_id):
            return

        # Persist updated job state first: a slow broadcast must not delay persistence
        self._save_job_to_redis(job)

        # Choose streaming mode
        if self.is_job_watched(job_id):
            await self._send_full_update(job, update_data)
        else:
            await self._send_lightweight_update(job)

    async def on_training_started(self, job_id: JobId, session_id: SessionId):
        """
        Called when training starts for a job.

        Args:
            job_id: Job ID that started
            session_id: RLManager session ID
        """
        job = self.jobs.get(job_id) or self.refresh_job_from_redis(job_id)
        if not job:
            return
        if job.status in TERMINAL_STATUSES:
            # Late/out-of-order event: never regress a finished job back to running
            logger.debug(f"Ignoring start event for already-{job.status.value} job {job_id}")
            return

        job.status = JobStatus.RUNNING
        job.sessionId = session_id
        job.startedAt = job.startedAt or datetime.utcnow().isoformat()

        # Track mappings
        self.job_to_session[job_id] = session_id
        self.session_to_job[session_id] = job_id

        self._save_job_to_redis(job)
        self._update_queue_positions()

        logger.info(f"Job {job_id} started with session {session_id}")

        self._broadcast_nowait(create_websocket_message('job_updated', job.to_dict()))

    async def on_training_completed(self, job_id: JobId, final_metrics: Dict[str, Any], video_path: Optional[str] = None, metrics_path: Optional[str] = None):
        """
        Called when training completes successfully.

        Args:
            job_id: Job ID that completed
            final_metrics: Final training metrics
            video_path: Path to the generated demo video
            metrics_path: Path to the saved performance metrics
        """
        self.mark_job_terminal(
            job_id,
            JobStatus.COMPLETED,
            final_metrics=final_metrics,
            video_path=video_path,
            metrics_path=metrics_path,
        )

    async def on_training_failed(self, job_id: JobId, error_message: str):
        """
        Called when training fails.

        Args:
            job_id: Job ID that failed
            error_message: Error description
        """
        self.mark_job_terminal(job_id, JobStatus.FAILED, error_message=error_message)

    def mark_job_terminal(
        self,
        job_id: JobId,
        status: JobStatus,
        *,
        error_message: Optional[str] = None,
        final_metrics: Optional[Dict[str, Any]] = None,
        video_path: Optional[str] = None,
        metrics_path: Optional[str] = None,
    ) -> Optional[Job]:
        """Synchronously move a job to COMPLETED/FAILED, persist it, then notify.

        State is updated and persisted before any side effect. Broadcasts and async
        listeners are fire-and-forget, so nothing here can block the caller (the forge
        orchestrator relies on this to advance as soon as a job finishes).
        """
        assert status in TERMINAL_STATUSES
        # Pull the worker's record first: it holds fields only the worker knows
        # (modelPath, sessionId, final progress) that a stale in-memory copy would erase.
        try:
            self.refresh_job_from_redis(job_id)
        except Exception as e:
            logger.warning(f"Could not refresh job {job_id} from Redis before marking {status.value}: {e}")
        job = self.jobs.get(job_id)
        if not job:
            return None

        job.status = status
        job.completedAt = job.completedAt or datetime.utcnow().isoformat()
        if status == JobStatus.COMPLETED:
            if video_path:
                job.videoPath = video_path
            if metrics_path:
                job.metricsPath = metrics_path
            if final_metrics:
                job.update_progress(
                    current_episode=final_metrics.get('episodes_completed', job.currentEpisode) or job.currentEpisode,
                    average_reward=final_metrics.get('average_reward', job.averageReward),
                    best_reward=final_metrics.get('best_reward', job.bestReward),
                    time_elapsed=job.timeElapsed,
                    estimated_time_remaining=0
                )
        else:
            job.errorMessage = error_message or job.errorMessage or "Training failed"

        self._save_job_to_redis(job)
        self._update_queue_positions()

        if status == JobStatus.COMPLETED:
            logger.info(f"Job {job_id} completed successfully. Video: {job.videoPath}, Metrics: {job.metricsPath}")
            payload = final_metrics or {}
        else:
            logger.error(f"Job {job_id} failed: {job.errorMessage}")
            payload = {"error": job.errorMessage, "status": "failed"}

        self._broadcast_nowait(create_websocket_message('job_updated', job.to_dict()))

        for listener in list(self.completion_listeners):
            try:
                res = listener(job, payload)
                if asyncio.iscoroutine(res):
                    self._spawn(res)
            except Exception as e:
                logger.exception(f"Error in completion listener: {e}")
        return job

    def refresh_job_from_redis(self, job_id: JobId) -> Optional[Job]:
        """Reload a job's persisted record from Redis into the in-memory cache.

        The RQ worker runs in another process and writes its progress/result straight to
        Redis, so Redis is the source of truth. The in-memory Job object is updated *in
        place* (other coroutines may hold a reference to it). Returns None when there is
        no persisted record; raises on Redis errors so callers can tell "missing" from
        "could not check".
        """
        raw = self.redis.hget('job_queue:jobs', job_id)
        if not raw:
            return None
        fresh = Job.from_json(raw.decode('utf-8') if isinstance(raw, bytes) else raw)
        job = self.jobs.get(job_id)
        if job is None:
            self.jobs[job_id] = fresh
            if job_id not in self.job_order:
                self.job_order.append(job_id)
            job = fresh
        else:
            queue_position = job.queuePosition
            for f in dataclasses.fields(Job):
                setattr(job, f.name, getattr(fresh, f.name))
            job.queuePosition = queue_position
        if job.sessionId:
            self.job_to_session[job_id] = job.sessionId
            self.session_to_job[job.sessionId] = job_id
        if job.rqJobId:
            self.rq_job_to_job[job.rqJobId] = job_id
        return job

    def _spawn(self, coro) -> Optional[asyncio.Task]:
        """Run ``coro`` in the background on the current loop, keeping a strong reference."""
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            coro.close()
            return None
        self._background_tasks.add(task)

        def _done(t: asyncio.Task):
            self._background_tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                logger.warning(f"Background job notification failed: {t.exception()!r}")

        task.add_done_callback(_done)
        return task

    def _broadcast_nowait(self, message: str):
        """Fire-and-forget broadcast: a slow websocket client must never block job state transitions."""
        if self.broadcast_callback:
            self._spawn(self.broadcast_callback(message))

    # ============================================================================
    # JOB HISTORY (for completed jobs)
    # ============================================================================

    def get_job_history(self, job_id: JobId) -> Optional[JobHistoryData]:
        """
        Get historical training data for a completed job.

        Used for replaying training on the dashboard.

        Args:
            job_id: Job ID to get history for

        Returns:
            JobHistoryData or None if not available
        """
        job = self.jobs.get(job_id)
        if not job or job.status != JobStatus.COMPLETED or not job.sessionId:
            return None

        try:
            metrics = None
            if job.metricsPath:
                try:
                    with open(job.metricsPath, 'r') as f:
                        import json
                        metrics = json.load(f)
                except Exception as e:
                    logger.error(f"Error reading metrics file {job.metricsPath}: {e}")

            if not metrics:
                # Fallback to Redis
                session_id = job.sessionId
                metrics = self.metrics_persistence.get_metrics(session_id)

            if not metrics:
                # Redis history expires; execution metrics remain on disk.
                from training.run_artifacts import RunArtifacts
                artifacts = RunArtifacts().latest(job.sessionId)
                if artifacts:
                    import json
                    snapshot = json.loads(RunArtifacts().file(job.sessionId, artifacts["run_id"], "metrics.json").read_text())
                    metrics = {"episode_data": [{"episode": index + 1, "reward": reward, "length": (snapshot.get("episode_lengths") or [])[index] if index < len(snapshot.get("episode_lengths") or []) else 0} for index, reward in enumerate(snapshot.get("episode_rewards", []))]}
            if not metrics:
                logger.warning(f"No metrics found for session {job.sessionId}")
                return None

            return JobHistoryData(
                job=job,
                historicalMetrics=metrics,
                videoReplay={'video_path': job.videoPath} if job.videoPath else None
            )
        except Exception as e:
            logger.error(f"Error getting job history for {job_id}: {e}")
            return None

    # ============================================================================
    # PRIVATE HELPER METHODS
    # ============================================================================

    def _get_queue_for_priority(self, priority: JobPriority) -> Queue:
        """Get RQ queue for given priority."""
        return {
            JobPriority.HIGH: self.high_queue,
            JobPriority.NORMAL: self.normal_queue,
            JobPriority.LOW: self.low_queue,
        }[priority]

    def _update_queue_positions(self):
        """Update queue position for all jobs based on current order."""
        for position, job_id in enumerate(self.job_order):
            if job_id in self.jobs:
                self.jobs[job_id].queuePosition = position

    def _should_send_update(self, job_id: JobId) -> bool:
        """
        Check if update should be sent based on throttling.

        Uses different throttle intervals for watched vs unwatched jobs.
        """
        current_time = time.time()

        with self.update_lock:
            last_update = self.last_update_times.get(job_id, 0)

            # Different throttle intervals based on watch status
            if self.is_job_watched(job_id):
                throttle_interval = 0.5  # 2 Hz for watched jobs
            else:
                throttle_interval = 2.0  # 0.5 Hz for unwatched jobs

            if current_time - last_update < throttle_interval:
                return False

            self.last_update_times[job_id] = current_time
            return True

    async def _send_full_update(self, job: Job, update_data: Dict[str, Any]):
        """Send full training update (for watched jobs)."""
        if not self.broadcast_callback:
            return

        message = create_websocket_message('training_update', {
            'session_id': job.sessionId,
            'job_id': job.id,
            'episode': update_data.get('episode'),
            'current_reward': update_data.get('current_reward'),
            'average_reward': update_data.get('average_reward'),
            'best_reward': update_data.get('best_reward'),
            'loss': update_data.get('loss'),
            'epsilon': update_data.get('epsilon'),
            'progress_percentage': update_data.get('progress_percentage'),
            'elapsed_time_seconds': update_data.get('elapsed_time_seconds'),
            'estimated_time_remaining_seconds': update_data.get('estimated_time_remaining_seconds'),
            'episodes_per_second_current': update_data.get('episodes_per_second_current', 0),
            'episodes_per_second_average': update_data.get('episodes_per_second_average', 0),
            # Full chart data
            'episodeRewards': update_data.get('episode_rewards', []),
            'losses': update_data.get('losses', []),
            'epsilonValues': update_data.get('epsilon_values', []),
            'cumulativeRewards': update_data.get('cumulative_rewards', []),
            'movingAverages': update_data.get('moving_averages', []),
            'episodeLengths': update_data.get('episode_lengths', []),
            # GPU (mjx) backend extras
            **{k: update_data[k] for k in ('backend', 'num_envs', 'steps_per_second', 'current_timestep',
                                          'total_timesteps', 'episode_length_mean') if k in update_data},
        })

        await self.broadcast_callback(message)
        logger.debug(f"Sent FULL update for job {job.id} (watched)")

    async def _send_lightweight_update(self, job: Job):
        """Send lightweight update (for unwatched jobs)."""
        if not self.broadcast_callback:
            return

        message = create_websocket_message('job_updated', {
            'id': job.id,
            'currentEpisode': job.currentEpisode,
            'averageReward': job.averageReward,
            'bestReward': job.bestReward,
            'timeElapsed': job.timeElapsed,
            'estimatedTimeRemaining': job.estimatedTimeRemaining,
            'status': job.status.value,
        })

        await self.broadcast_callback(message)
        logger.debug(f"Sent LIGHTWEIGHT update for job {job.id} (not watched)")

    def _get_gpu_usage(self) -> float:
        """Get GPU usage percentage (if available)."""
        try:
            import GPUtil
            gpus = GPUtil.getGPUs()
            if gpus:
                return gpus[0].load * 100
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Error getting GPU usage: {e}")

        return 0.0

    # ============================================================================
    # PERSISTENCE (Redis storage)
    # ============================================================================

    def _save_job_to_redis(self, job: Job):
        """Save job to Redis for persistence.

        A non-terminal in-memory copy never overwrites a terminal record: the worker
        process may already have written COMPLETED/FAILED while this process still holds
        a stale RUNNING copy (e.g. a lagging progress event). In that case the terminal
        status is adopted into memory instead.
        """
        try:
            if job.status not in TERMINAL_STATUSES:
                raw = self.redis.hget('job_queue:jobs', job.id)
                if raw:
                    stored = json.loads(raw.decode('utf-8') if isinstance(raw, bytes) else raw)
                    if stored.get('status') in (JobStatus.COMPLETED.value, JobStatus.FAILED.value):
                        logger.debug(f"Not overwriting terminal record of job {job.id} with {job.status.value}")
                        self.refresh_job_from_redis(job.id)
                        return
            self.redis.hset('job_queue:jobs', job.id, job.to_json())
        except Exception as e:
            logger.error(f"Error saving job {job.id} to Redis: {e}")

    def _save_job_order_to_redis(self):
        """Save job order to Redis."""
        try:
            import json
            self.redis.set('job_queue:order', json.dumps(self.job_order))
        except Exception as e:
            logger.error(f"Error saving job order to Redis: {e}")

    def _load_jobs_from_redis(self):
        """Load jobs from Redis on startup (crash recovery)."""
        try:
            import json

            # Load all jobs
            job_data = self.redis.hgetall('job_queue:jobs')
            for job_id_bytes, job_json_bytes in job_data.items():
                try:
                    job_id = job_id_bytes.decode('utf-8')
                    job_json = job_json_bytes.decode('utf-8')
                    job = Job.from_json(job_json)
                    self.jobs[job_id] = job

                    # Restore mappings
                    if job.sessionId:
                        self.job_to_session[job_id] = job.sessionId
                        self.session_to_job[job.sessionId] = job_id
                    if job.rqJobId:
                        self.rq_job_to_job[job.rqJobId] = job_id
                except Exception as e:
                    logger.error(f"Error loading job from Redis: {e}")

            # Load job order
            order_json = self.redis.get('job_queue:order')
            if order_json:
                self.job_order = json.loads(order_json)
            else:
                # Create order from loaded jobs
                self.job_order = list(self.jobs.keys())

            # Reconcile job_order with the actually-loaded jobs.  The order
            # list and the jobs hash are persisted independently and can drift
            # apart (e.g. a crash between the two writes, or an older order
            # blob).  When they diverge, get_queue_stats() counts every job in
            # self.jobs while list_jobs() only walks job_order — producing
            # "runningCount: 1, total: 0" zombies that are invisible in the UI
            # but inflate the stats.  Drop stale ids and append any orphan job
            # so both views agree.
            loaded_ids = set(self.jobs.keys())
            self.job_order = [jid for jid in self.job_order if jid in loaded_ids]
            for orphan_id in loaded_ids - set(self.job_order):
                self.job_order.append(orphan_id)
            self._save_job_order_to_redis()

            # Reconcile unfinished jobs against RQ. Training runs in separate RQ worker
            # processes, so an API-server restart (e.g. uvicorn hot reload) does NOT interrupt
            # it: only fail jobs whose RQ job really failed or no longer exists.
            for job in list(self.jobs.values()):
                if job.status not in TERMINAL_STATUSES:
                    self._reconcile_unfinished_job_on_startup(job)

            logger.info(f"Loaded {len(self.jobs)} jobs from Redis")

        except Exception as e:
            logger.error(f"Error loading jobs from Redis: {e}")

    def _reconcile_unfinished_job_on_startup(self, job: Job):
        """Decide the real state of a queued/running/paused job found in Redis at startup."""
        if not job.rqJobId:
            if job.status in (JobStatus.RUNNING, JobStatus.PAUSED):
                self._fail_on_startup(job, "Interrupted by server restart (no RQ job attached)")
            return
        try:
            rq_job = RQJob.fetch(job.rqJobId, connection=self.redis)
            rq_status = rq_job.get_status(refresh=True)
            rq_status = getattr(rq_status, "value", rq_status)
        except NoSuchJobError:
            self._fail_on_startup(job, "Training job record disappeared (RQ job no longer exists)")
            return
        except Exception as e:
            logger.warning(f"Could not check RQ status for job {job.id} on startup: {e}")
            return

        if self.requeue_orphans and (job.tags or {}).get("forge_id"):
            from forge.orchestrator import is_infra_crash
            last_exc_line = str(rq_job.exc_info or "").strip().splitlines()[-1:] or [""]
            if rq_status == "started" or (rq_status == "failed" and is_infra_crash(last_exc_line[0])):
                self._requeue_orphan(job, rq_job, f"rq status {rq_status}")
                return

        if rq_status == "finished":
            # The worker function returned normally; it writes COMPLETED itself, so a
            # non-terminal record here only means that final write was lost.
            job.status = JobStatus.COMPLETED
            job.completedAt = job.completedAt or datetime.utcnow().isoformat()
            self.redis.hset('job_queue:jobs', job.id, job.to_json())
            logger.info(f"Job {job.id} finished while the server was down; marked completed")
        elif rq_status in ("failed", "stopped", "canceled"):
            self._fail_on_startup(job, str(rq_job.exc_info or f"RQ job {rq_status}").strip().splitlines()[-1])
        elif rq_status == "started" and job.status == JobStatus.QUEUED:
            job.status = JobStatus.RUNNING
            self.redis.hset('job_queue:jobs', job.id, job.to_json())
        else:
            logger.info(f"Job {job.id} is still {rq_status} in RQ; keeping it {job.status.value} across restart")

    def _requeue_orphan(self, job: Job, rq_job: RQJob, why: str) -> bool:
        """Re-enqueue a job whose worker died with the process (preemption / reboot): same spec and seed, from scratch.

        Not a training failure: the job goes back to QUEUED, so the forge never records a failed seed for it.
        """
        from rq.registry import StartedJobRegistry, FailedJobRegistry
        try:
            queue = Queue(rq_job.origin, connection=self.redis)
            for reg in (StartedJobRegistry(queue=queue), FailedJobRegistry(queue=queue)):
                try:
                    reg.remove(rq_job, delete_job=False)
                except Exception:  # noqa: BLE001  not in that registry
                    pass
            queue.enqueue_job(rq_job)
        except Exception:
            logger.exception(f"Could not requeue orphaned job {job.id}; leaving it for the normal reconcile")
            return False
        logger.warning(f"Job {job.id} ({job.name}) lost its worker ({why}); re-enqueued from scratch")
        job.status = JobStatus.QUEUED
        job.errorMessage = None
        job.startedAt = None
        job.completedAt = None
        try:
            self.redis.hset('job_queue:jobs', job.id, job.to_json())
        except Exception as e:
            logger.error(f"Error saving requeued job {job.id} to Redis: {e}")
        return True

    def _fail_on_startup(self, job: Job, reason: str):
        logger.warning(f"Job {job.id} ({job.status.value}) reconciled to FAILED on startup: {reason}")
        job.status = JobStatus.FAILED
        job.errorMessage = reason
        job.completedAt = datetime.utcnow().isoformat()
        try:
            self.redis.hset('job_queue:jobs', job.id, job.to_json())
        except Exception as e:
            logger.error(f"Error saving job {job.id} to Redis: {e}")

    def shutdown(self):
        """Clean shutdown.

        Job records are written to Redis on every state change, and RQ workers (separate
        processes) keep writing to them after this process exits. Re-saving the in-memory
        copies here would clobber newer worker writes with stale state, so only the order
        and records missing from Redis are persisted.
        """
        logger.info("JobQueueManager shutting down...")
        self._save_job_order_to_redis()
        try:
            stored_ids = {k.decode('utf-8') if isinstance(k, bytes) else k for k in self.redis.hkeys('job_queue:jobs')}
            for job in self.jobs.values():
                if job.id not in stored_ids:
                    self._save_job_to_redis(job)
        except Exception as e:
            logger.error(f"Error persisting jobs on shutdown: {e}")
        logger.info("JobQueueManager shutdown complete")
