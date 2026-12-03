"""Preemption safety: jobs orphaned by a killed stack are re-run (not failed), and the driver re-attaches to its forge.

Orphans: gflow preempts the whole job, so the RQ worker + in-flight mjx training die with it and the job's
Redis/RQ record is stuck in "started". With FORGE_REQUEUE_ORPHANS (JobQueueManager(requeue_orphans=True)) the
restarted stack re-enqueues forge-tagged jobs from scratch; they must never become failed training seeds.
Uses Redis DB 15 (tests/conftest.py); skipped when Redis is unavailable.
"""
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

os.environ["FORGE_LLM_PROVIDER"] = "fake"

from database.forge_store import ForgeStore
from forge.models import ForgeRecord
from forge.orchestrator import ForgeOrchestrator
from jobs.models import CreateJobRequest, Job, JobStatus
from jobs.queue_manager import JobQueueManager

BACKEND = Path(__file__).resolve().parents[2]


@pytest.fixture
def redis_conn():
    import redis
    from rq import Queue

    r = redis.Redis(host="localhost", port=6379, db=int(os.environ.get("REDIS_DB", "15")))
    try:
        r.ping()
    except Exception:
        pytest.skip("Redis is unavailable on localhost:6379")
    clean = lambda: (r.delete("job_queue:jobs", "job_queue:order"), [Queue(n, connection=r).empty() for n in ("high", "normal", "low")])
    clean()
    yield r
    clean()


async def _noop(message: str):
    return None


def _qm(r, **kw):
    return JobQueueManager(rl_manager=None, redis_conn=r, broadcast_callback=_noop, **kw)


def _forge_job(qm, tags=None, seed=7):
    return qm.create_job(CreateJobRequest(
        name="t", environment="CartPole-v1", algorithm="PPO", episodes=1, totalTimesteps=100, seed=seed,
        tags=tags if tags is not None else {"forge_id": "fg_pre", "role": "validation", "arm": "treatment", "seed": str(seed)},
    ))


def _kill_worker_mid_job(r, qm, job, rq_status="started", exc_info=None):
    """Leave the job as a SIGKILLed worker would: RQ 'started' (in the registry), Redis record 'running'."""
    from rq.job import Job as RQJob
    from rq import Queue
    from rq.registry import StartedJobRegistry

    q = Queue("normal", connection=r)
    rq_job = RQJob.fetch(job.rqJobId, connection=r)
    q.remove(rq_job)                       # a worker had popped it
    StartedJobRegistry(queue=q).add(rq_job, 3600)
    rq_job.set_status(rq_status)
    if exc_info:
        rq_job._exc_info = exc_info
        rq_job.save()
    rec = Job.from_json(r.hget("job_queue:jobs", job.id).decode())
    rec.status = JobStatus.RUNNING
    rec.startedAt = "2026-12-03T10:00:00"
    r.hset("job_queue:jobs", job.id, rec.to_json())
    return rq_job


def _rq_state(r, job):
    from rq.job import Job as RQJob
    from rq import Queue
    from rq.registry import StartedJobRegistry

    rq_job = RQJob.fetch(job.rqJobId, connection=r)
    q = Queue("normal", connection=r)
    return (rq_job.get_status(refresh=True), rq_job.id in q.job_ids,
            rq_job.id in StartedJobRegistry(queue=q).get_job_ids())


def test_orphaned_started_forge_job_is_requeued_not_failed(redis_conn):
    old = _qm(redis_conn)
    job = _forge_job(old)
    _kill_worker_mid_job(redis_conn, old, job)

    new = _qm(redis_conn, requeue_orphans=True)   # restarted stack

    got = new.get_job(job.id)
    assert got.status == JobStatus.QUEUED
    assert got.errorMessage is None and got.startedAt is None
    assert (got.seed, got.totalTimesteps, got.tags) == (7, 100, job.tags)   # same spec, same seed
    assert _rq_state(redis_conn, job) == ("queued", True, False)
    stored = Job.from_json(redis_conn.hget("job_queue:jobs", job.id).decode())
    assert stored.status == JobStatus.QUEUED


def test_infra_crash_failed_rq_job_is_requeued(redis_conn):
    old = _qm(redis_conn)
    job = _forge_job(old)
    _kill_worker_mid_job(redis_conn, old, job, "failed",
                         "rq.exceptions.AbandonedJobError: Job failed: work-horse terminated unexpectedly")
    new = _qm(redis_conn, requeue_orphans=True)
    assert new.get_job(job.id).status == JobStatus.QUEUED
    assert _rq_state(redis_conn, job)[:2] == ("queued", True)


def test_genuine_failure_and_non_forge_jobs_are_left_alone(redis_conn):
    old = _qm(redis_conn)
    bad = _forge_job(old)
    _kill_worker_mid_job(redis_conn, old, bad, "failed", "Traceback\nValueError: NaN loss")
    other = _forge_job(old, tags={"role": "manual"})
    _kill_worker_mid_job(redis_conn, old, other)

    new = _qm(redis_conn, requeue_orphans=True)

    assert new.get_job(bad.id).status == JobStatus.FAILED          # a real failure is still a failure
    assert new.get_job(other.id).status == JobStatus.RUNNING       # not a forge job: untouched


def test_requeue_is_opt_in(redis_conn, monkeypatch):
    monkeypatch.delenv("FORGE_REQUEUE_ORPHANS", raising=False)
    old = _qm(redis_conn)
    job = _forge_job(old)
    _kill_worker_mid_job(redis_conn, old, job)
    new = _qm(redis_conn)   # hot reload: workers may still be alive, must not re-run their jobs
    assert new.get_job(job.id).status == JobStatus.RUNNING
    monkeypatch.setenv("FORGE_REQUEUE_ORPHANS", "1")
    assert _qm(redis_conn).requeue_orphans is True


def _orch(qm, monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        store = ForgeStore(os.path.join(d, "forge.db"))
        store.create_forge(ForgeRecord(id="fg_pre", goal="g", environment_id="CartPole-v1", preset="quick", status="running"))
        monkeypatch.setattr(ForgeOrchestrator, "POLL_INTERVAL_S", 0.05)
        o = ForgeOrchestrator(forge_store=store, queue_manager=qm, lineage_store=MagicMock())
        monkeypatch.setattr(o, "_broadcast", lambda *a, **k: None)
        yield o


def test_worker_killed_by_preemption_is_not_a_training_failure(redis_conn, monkeypatch):
    qm = _qm(redis_conn)
    job = _forge_job(qm)
    _kill_worker_mid_job(redis_conn, qm, job, "failed",
                         "rq.exceptions.AbandonedJobError: Job failed: work-horse terminated unexpectedly")
    pf = Path(tempfile.mkdtemp()) / "preempt"
    monkeypatch.setenv("GFLOW_PREEMPT_FILE", str(pf))
    orch = next(_orch(qm, monkeypatch))
    assert orch._preempting() is False
    pf.write_text("")
    assert orch._preempting() is True
    # gflow asked us to stop: the dying worker's job must stay non-terminal, never "failed"
    assert orch._job_outcome(job.id) is None
    assert qm.get_job(job.id).status != JobStatus.FAILED


async def test_llm_result_during_preemption_is_discarded_and_forge_not_failed(redis_conn, monkeypatch):
    import asyncio

    qm = _qm(redis_conn)
    orch = next(_orch(qm, monkeypatch))
    assert await orch._llm_thread(lambda x: x + 1, 1) == 2
    orch._shutting_down = True
    with pytest.raises(asyncio.CancelledError):
        await orch._llm_thread(lambda: "fallback verdict from a dead llama-server")

    def boom():
        raise RuntimeError("connection refused")
    with pytest.raises(asyncio.CancelledError):
        await orch._llm_thread(boom)


# ---- driver ---------------------------------------------------------------------------------------------------

@pytest.fixture
def driver():
    spec = importlib.util.spec_from_file_location("forge_local_gpu", BACKEND / "scripts" / "forge_local_gpu.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.PREEMPT.clear()
    m.CHECKS.clear()
    return m


class _Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body, self.text = status, body or {}, json.dumps(body or {})

    def json(self):
        return self._body


def _args(driver, out, **kw):
    argv = ["--base", "http://x", "--env", "Playground-Go1Footstand", "--goal", "g", "--slug", "s", "--out", str(out),
            "--no-export"]
    ap_args = driver.sys.argv
    driver.sys.argv = ["forge_local_gpu.py"] + argv
    return ap_args


def test_state_file_is_written_atomically(driver, tmp_path):
    driver.save_state(tmp_path, forge_id="forge_abc", tag="t", phase="drafting")
    driver.save_state(tmp_path, phase="run")
    st = json.loads((tmp_path / "resume_state.json").read_text())
    assert (st["forge_id"], st["tag"], st["phase"]) == ("forge_abc", "t", "run")
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("status,action", [("running", "attached"), ("validating", "attached"),
                                           ("awaiting_approval", "start"), ("completed", "completed"),
                                           ("cancelled", "failed")])
def test_resume_picks_forge_id_from_state_file(driver, monkeypatch, status, action):
    calls = []

    def get(url, **kw):
        calls.append(("GET", url))
        return _Resp(200, {"id": "forge_abc", "status": status})
    monkeypatch.setattr(driver.requests, "get", get)
    monkeypatch.setattr(driver.requests, "post", lambda url, **kw: calls.append(("POST", url)) or _Resp())
    got, f = driver.resume_forge("http://x", Path("."), {"forge_id": "forge_abc", "phase": "run"}, 5)
    assert got == action
    assert calls[0] == ("GET", "http://x/api/forge/forge_abc")
    assert not any("/cancel" in u or "/draft" in u for _, u in calls)   # never cancels, never drafts anew


def test_resume_paused_forge_calls_resume_endpoint(driver, monkeypatch):
    posts = []
    monkeypatch.setattr(driver.requests, "get", lambda url, **kw: _Resp(200, {"status": "paused"}))
    monkeypatch.setattr(driver.requests, "post", lambda url, **kw: posts.append(url) or _Resp())
    assert driver.resume_forge("http://x", Path("."), {"forge_id": "f1", "phase": "run"}, 5)[0] == "attached"
    assert posts == ["http://x/api/forge/f1/resume"]


def test_main_on_restart_skips_draft_and_waits_on_same_forge(driver, monkeypatch, tmp_path):
    driver.save_state(tmp_path, forge_id="forge_abc", tag="t", phase="run", patched=True)
    monkeypatch.setenv("GFLOW_RESTART_COUNT", "1")
    monkeypatch.delenv("FORGE_GPU_SEARCH_TIMESTEPS", raising=False)
    seen = []

    def get(url, **kw):
        seen.append(("GET", url))
        if url.endswith("/capabilities"):
            return _Resp(200, {"engines": {"local": {"ready": True}}})
        if url.endswith("/api/gpu/telemetry"):
            return _Resp(200, {})
        return _Resp(200, {"id": "forge_abc", "status": "completed", "candidates": []})
    monkeypatch.setattr(driver.requests, "get", get)
    monkeypatch.setattr(driver.requests, "post", lambda url, **kw: seen.append(("POST", url)) or _Resp())
    monkeypatch.setattr(driver.requests, "patch", lambda url, **kw: seen.append(("PATCH", url)) or _Resp())
    monkeypatch.setattr(driver, "verify_and_export", lambda *a, **k: None)
    old = _args(driver, tmp_path)
    try:
        rc = driver.main()
    finally:
        driver.sys.argv = old
    assert rc == 0
    assert not [s for s in seen if s[0] in ("POST", "PATCH")]       # no draft, no patch, no start
    assert json.loads((tmp_path / "resume_state.json").read_text())["phase"] == "exported"
    assert json.loads((tmp_path / "summary.json").read_text())["forge_id"] == "forge_abc"


def test_preempt_request_stops_polling_without_cancelling(driver, monkeypatch, tmp_path, capsys):
    pf = tmp_path / "preempt_file"
    monkeypatch.setenv("GFLOW_PREEMPT_FILE", str(pf))
    posts = []
    monkeypatch.setattr(driver.requests, "post", lambda url, **kw: posts.append(url) or _Resp())

    def get(url, **kw):
        pf.write_text("")      # gflow drops the file while we poll
        return _Resp(200, {"status": "running", "current_generation": 1, "total_generations": 4})
    monkeypatch.setattr(driver.requests, "get", get)
    f = driver.wait_status("http://x", "forge_abc", ("completed",), 60, every=0.01)
    assert f["_preempted"] is True
    assert "GFLOW_PROGRESS" in capsys.readouterr().out
    assert posts == []   # never POST /cancel
    summary, mon = {}, MagicMock(transitions=[], peak_mem=0)
    rc = driver.finish_preempted(summary, mon, 0, tmp_path, "forge_abc")
    assert rc == 0
    assert json.loads((tmp_path / "resume_state.json").read_text())["preempted"] is True
    assert (tmp_path / "summary.preempted-0.json").exists()


def test_sigterm_flag_counts_as_preempt(driver, monkeypatch):
    monkeypatch.delenv("GFLOW_PREEMPT_FILE", raising=False)
    assert driver.preempt_requested() is False
    driver.PREEMPT.set()
    assert driver.preempt_requested() is True
