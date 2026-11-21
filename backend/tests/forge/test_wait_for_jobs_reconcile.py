"""Regression tests: the forge must advance as soon as its training jobs finish.

Incident: all 3 jobs of a real forge completed (Redis + Experiments page said so) but the
forge stayed ``running`` with candidates ``queued`` forever, because completion was only
recognised through paths that awaited a websocket broadcast or an in-memory status flip.

These use a real JobQueueManager against Redis DB 15 (see tests/conftest.py); no RQ worker
listens there, so jobs stay "queued" in RQ unless a test changes them.
"""
import asyncio
import os
import tempfile
import time
from unittest.mock import MagicMock

import pytest

os.environ["FORGE_LLM_PROVIDER"] = "fake"

from database.forge_store import ForgeStore
from forge.models import ForgeRecord, RewardCandidate
from forge.orchestrator import ForgeOrchestrator
from jobs.models import CreateJobRequest, Job, JobStatus
from jobs.queue_manager import JobQueueManager


@pytest.fixture
def redis_conn():
    import redis

    r = redis.Redis(host="localhost", port=6379, db=int(os.environ.get("REDIS_DB", "15")))
    try:
        r.ping()
    except Exception:
        pytest.skip("Redis is unavailable on localhost:6379")
    r.delete("job_queue:jobs", "job_queue:order")
    yield r
    r.delete("job_queue:jobs", "job_queue:order")


async def _hang_forever(message: str):
    await asyncio.Event().wait()


@pytest.fixture
def qm(redis_conn):
    return JobQueueManager(rl_manager=None, redis_conn=redis_conn, broadcast_callback=_hang_forever)


@pytest.fixture
def store():
    with tempfile.TemporaryDirectory() as tmpdir:
        s = ForgeStore(os.path.join(tmpdir, "forge.db"))
        s.create_forge(ForgeRecord(id="fg_wait", goal="g", environment_id="CartPole-v1", preset="quick", status="running"))
        yield s


@pytest.fixture
def orch(qm, store, monkeypatch):
    monkeypatch.setattr(ForgeOrchestrator, "POLL_INTERVAL_S", 0.05)
    o = ForgeOrchestrator(forge_store=store, queue_manager=qm, lineage_store=MagicMock())
    monkeypatch.setattr(o, "_broadcast", lambda *a, **k: None)
    return o


def _make_job(qm: JobQueueManager, cand_id: str = "fg_wait_c_g0_0") -> Job:
    return qm.create_job(CreateJobRequest(
        name="t", environment="CartPole-v1", algorithm="PPO", episodes=1, totalTimesteps=100,
        tags={"forge_id": "fg_wait", "candidate_id": cand_id, "role": "search"},
    ))


def _worker_writes(qm: JobQueueManager, job_id: str, **fields) -> None:
    """Simulate the RQ worker process writing its own copy of the job record to Redis."""
    worker_copy = Job.from_json(qm.redis.hget("job_queue:jobs", job_id).decode("utf-8"))
    for k, v in fields.items():
        setattr(worker_copy, k, v)
    qm.redis.hset("job_queue:jobs", job_id, worker_copy.to_json())


async def test_hanging_completion_broadcast_does_not_block_forge(qm, orch):
    job = _make_job(qm)

    async def finish_later():
        await asyncio.sleep(0.1)
        _worker_writes(qm, job.id, status=JobStatus.COMPLETED, modelPath="/runs/x/model.zip")
        # Pub/sub completion path; its broadcast callback never returns.
        await asyncio.wait_for(qm.on_training_completed(job.id, {}), timeout=1.0)

    finisher = asyncio.create_task(finish_later())
    t0 = time.monotonic()
    results = await asyncio.wait_for(orch._wait_for_jobs([job.id], timeout=30), timeout=3.0)
    await finisher  # would raise TimeoutError if on_training_completed awaited the broadcast

    assert time.monotonic() - t0 < 2.0
    assert results[job.id]["success"] is True
    # Worker-only fields survive the uvicorn-side completion
    assert qm.get_job(job.id).modelPath == "/runs/x/model.zip"


async def test_redis_completed_record_wins_over_stale_in_memory_status(qm, orch):
    job = _make_job(qm)
    in_memory = qm.get_job(job.id)
    # The pub/sub event was missed: only the worker's Redis record says completed.
    _worker_writes(qm, job.id, status=JobStatus.COMPLETED, sessionId="sess_1")
    assert in_memory.status == JobStatus.QUEUED

    results = await asyncio.wait_for(orch._wait_for_jobs([job.id], timeout=30), timeout=2.0)

    assert results[job.id]["success"] is True
    assert qm.get_job(job.id) is in_memory  # updated in place
    assert in_memory.status == JobStatus.COMPLETED
    assert in_memory.sessionId == "sess_1"


async def test_redis_failed_record_fails_job_with_worker_error(qm, orch):
    job = _make_job(qm)
    _worker_writes(qm, job.id, status=JobStatus.FAILED, errorMessage="Training failed: NaN loss")

    results = await asyncio.wait_for(orch._wait_for_jobs([job.id], timeout=30), timeout=2.0)

    assert results[job.id] == {**results[job.id], "success": False, "reason": "Training failed: NaN loss"}
    assert qm.get_job(job.id).status == JobStatus.FAILED


async def test_rq_failed_status_is_terminal(qm, orch):
    from rq.job import Job as RQJob

    job = _make_job(qm)
    rq_job = RQJob.fetch(job.rqJobId, connection=qm.redis)
    rq_job.set_status("failed")

    results = await asyncio.wait_for(orch._wait_for_jobs([job.id], timeout=30), timeout=2.0)
    assert results[job.id]["success"] is False
    assert qm.get_job(job.id).status == JobStatus.FAILED


async def test_missing_job_record_fails_candidate_with_reason(qm, orch, store):
    job = _make_job(qm)
    cand = RewardCandidate(
        id="fg_wait_c_g0_0", forge_id="fg_wait", generation=0, label="c", strategy="s",
        base_reward_mode="replace", terms=[], status="queued", job_ids=[job.id],
    )
    store.save_candidate(cand)
    # Record vanishes from Redis and from memory (e.g. Redis flushed / job deleted).
    qm.redis.hdel("job_queue:jobs", job.id)
    qm.jobs.pop(job.id)

    results = await asyncio.wait_for(orch._wait_for_jobs([job.id], timeout=30), timeout=2.0)
    orch._fail_candidates_for_missing_jobs([cand], results)

    assert results[job.id]["success"] is False
    saved = store.get_candidate("fg_wait", cand.id)
    assert saved.status == "failed"
    assert "disappeared" in saved.failure_reason


async def test_missing_rq_job_for_unfinished_record_fails(qm, orch):
    from rq.job import Job as RQJob

    job = _make_job(qm)
    RQJob.fetch(job.rqJobId, connection=qm.redis).delete()

    results = await asyncio.wait_for(orch._wait_for_jobs([job.id], timeout=30), timeout=2.0)
    assert results[job.id]["success"] is False
    assert "disappeared" in results[job.id]["reason"]


async def test_timeout_is_bounded_and_marks_failed(qm, orch):
    job = _make_job(qm)
    results = await asyncio.wait_for(orch._wait_for_jobs([job.id], timeout=0.2), timeout=8.0)
    assert results[job.id]["success"] is False
    assert "timed out" in results[job.id]["reason"]


def test_stale_running_copy_never_overwrites_terminal_record(qm):
    job = _make_job(qm)
    stale = qm.get_job(job.id)
    stale.status = JobStatus.RUNNING
    _worker_writes(qm, job.id, status=JobStatus.COMPLETED)

    qm._save_job_to_redis(stale)  # e.g. a lagging progress event

    stored = Job.from_json(qm.redis.hget("job_queue:jobs", job.id).decode("utf-8"))
    assert stored.status == JobStatus.COMPLETED
    assert stale.status == JobStatus.COMPLETED


def test_server_restart_keeps_jobs_still_running_in_workers(redis_conn):
    from rq.job import Job as RQJob

    qm1 = JobQueueManager(rl_manager=None, redis_conn=redis_conn)
    alive = _make_job(qm1)
    _worker_writes(qm1, alive.id, status=JobStatus.RUNNING)
    RQJob.fetch(alive.rqJobId, connection=redis_conn).set_status("started")

    gone = _make_job(qm1, "fg_wait_c_g0_1")
    _worker_writes(qm1, gone.id, status=JobStatus.RUNNING)
    RQJob.fetch(gone.rqJobId, connection=redis_conn).delete()

    finished = _make_job(qm1, "fg_wait_c_g0_2")
    _worker_writes(qm1, finished.id, status=JobStatus.COMPLETED, modelPath="/m.zip")
    qm1.shutdown()  # must not clobber the worker's COMPLETED record with the stale QUEUED copy

    qm2 = JobQueueManager(rl_manager=None, redis_conn=redis_conn)  # "hot reload"
    assert qm2.get_job(alive.id).status == JobStatus.RUNNING
    assert qm2.get_job(gone.id).status == JobStatus.FAILED
    assert "disappeared" in qm2.get_job(gone.id).errorMessage
    assert qm2.get_job(finished.id).status == JobStatus.COMPLETED
    assert qm2.get_job(finished.id).modelPath == "/m.zip"


async def test_broadcast_to_all_is_bounded_and_concurrent(monkeypatch):
    from app.websocket.connection_manager import ConnectionManager

    monkeypatch.setattr(ConnectionManager, "BROADCAST_SEND_TIMEOUT_S", 0.2)
    cm = ConnectionManager()
    received = []

    class Stalled:
        async def send_text(self, m):
            await asyncio.Event().wait()

    class Ok:
        async def send_text(self, m):
            received.append(m)

    cm.active_connections = {"s1": Stalled(), "s2": Stalled(), "s3": Stalled(), "ok": Ok()}
    t0 = time.monotonic()
    await cm.broadcast_to_all("hi")
    assert time.monotonic() - t0 < 0.5  # concurrent: not 3 x 0.2s
    assert received == ["hi"]
    assert set(cm.active_connections) == {"ok"}


async def test_shutdown_cancels_forge_loops_but_keeps_agent_tasks_open(orch, store, monkeypatch):
    """Reload must exit fast, but open agent tasks survive so the next process re-adopts them."""
    from forge import agent_bridge

    cancelled = []
    monkeypatch.setattr(store, "cancel_agent_tasks_for_forge", lambda fid: cancelled.append(fid))
    aborted = []
    monkeypatch.setattr("forge.orchestrator.abort_all_waiters", lambda: aborted.append(True))

    async def blocked_run(fid):
        await asyncio.Event().wait()

    orch.tasks["fg_wait"] = asyncio.create_task(blocked_run("fg_wait"))
    await asyncio.sleep(0)
    await asyncio.wait_for(orch.shutdown(), timeout=2.0)
    assert orch.tasks["fg_wait"].cancelled()
    assert aborted == [True]
    assert cancelled == []
    agent_bridge._shutdown.clear()


def test_started_job_marks_candidate_training_even_if_already_running(qm, orch, store):
    """Pub/sub flips the job to RUNNING before the poll sees it; the candidate must still move
    from "queued" to "training" (it used to stay "queued" for the whole training run)."""
    from rq.job import Job as RQJob

    job = _make_job(qm)
    store.save_candidate(RewardCandidate(
        id="fg_wait_c_g0_0", forge_id="fg_wait", generation=0, label="c", strategy="s", terms=[], status="queued", job_ids=[job.id],
    ))
    job.status = JobStatus.RUNNING  # what the pub/sub start handler does
    RQJob.fetch(job.rqJobId, connection=qm.redis).set_status("started")

    assert orch._job_outcome(job.id) is None  # still running
    assert store.get_candidate("fg_wait", "fg_wait_c_g0_0").status == "training"


def test_infra_crash_classifier():
    from forge.orchestrator import is_infra_crash
    assert is_infra_crash("Work-horse terminated unexpectedly; waitpid returned 6 (signal 6);")
    assert is_infra_crash("Moved to FailedJobRegistry, due to AbandonedJobError, at 2026-11-15")
    assert not is_infra_crash("ValueError: bad reward expression")
    assert not is_infra_crash("")
