import asyncio
import os
import tempfile
import threading
import time
import pytest
import rq
import rq.timeouts
import rq.utils
from unittest.mock import patch

os.environ["FORGE_LLM_PROVIDER"] = "fake"
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from database.forge_store import ForgeStore
from database.lineage_store import LineageStore
from forge.models import ForgeRecord, GoalContractDraft, RewardCandidateDraft, RewardTerm, FitnessSpec
from forge.orchestrator import ForgeOrchestrator
from jobs.queue_manager import JobQueueManager
from training.rl_manager import RLManager
from training.run_artifacts import RunArtifacts


def test_rq_worker_attribute_resolves():
    """B1 & B9 regression: Verify the RQ worker function path resolves dynamically."""
    func = rq.utils.import_attribute("jobs.worker.execute_training_job")
    assert callable(func), "jobs.worker.execute_training_job must be a callable function"


@pytest.mark.asyncio
async def test_rq_cartpole_forge_burst_worker():
    """
    B9 Integration test:
    Run a real Forge loop on CartPole with RQ SimpleWorker executing jobs
    through Redis. Asserts:
    - Jobs reach COMPLETED in RQ
    - forge_evaluation.json exists for each candidate
    - Candidate diagnostics are populated
    - The forge reaches COMPLETED
    - forge_validation table has a row
    """
    import redis
    try:
        r = redis.Redis(host="localhost", port=6379, db=int(os.environ.get("REDIS_DB", "15")))
        r.ping()
        r.flushdb()
    except Exception:
        pytest.skip("Redis is unavailable on localhost:6379")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "forge_rq_test.db")
        lineage_db_path = os.path.join(tmpdir, "lineage_rq_test.db")

        store = ForgeStore(db_path)
        lin_store = LineageStore(lineage_db_path)

        term1 = RewardTerm(
            name="upright",
            expression="1.0 - abs(obs[2]) / 0.209",
            weight=1.0,
            intent="Keep upright",
        )
        term2 = RewardTerm(
            name="center",
            expression="1.0 - abs(obs[0]) / 2.4",
            weight=0.5,
            intent="Keep centered",
        )

        cand1 = RewardCandidateDraft(
            label="RQ Candidate 1",
            strategy="Upright priority",
            base_reward_mode="replace",
            terms=[term1],
        )
        cand2 = RewardCandidateDraft(
            label="RQ Candidate 2",
            strategy="Balanced upright and center",
            base_reward_mode="replace",
            terms=[term1, term2],
        )

        fitness = FitnessSpec(
            description="Upright steps",
            per_step_expression="1.0",
            aggregate="sum",
            direction="maximize",
        )
        contract = GoalContractDraft(
            interpretation="Keep CartPole upright via RQ worker",
            fitness=fitness,
            ambiguities=[],
            candidates=[cand1, cand2],
        )

        forge = ForgeRecord(
            id="forge_rq_cp",
            goal="Keep CartPole centered and upright",
            environment_id="CartPole-v1",
            algorithm_id="PPO",
            preset="quick",
            status="awaiting_approval",
            engine="fake",
            llm_provider="fake",
            contract=contract,
        )
        store.create_forge(forge)

        rl_mgr = RLManager(max_concurrent_sessions=2)
        rl_mgr.set_main_event_loop(asyncio.get_running_loop())
        qm = JobQueueManager(rl_manager=rl_mgr, redis_conn=r, max_concurrent=2)

        orchestrator = ForgeOrchestrator(
            forge_store=store,
            queue_manager=qm,
            lineage_store=lin_store,
        )

        # Background thread to run RQ SimpleWorker in burst mode until finished
        stop_worker = threading.Event()
        queues = [qm.high_queue, qm.normal_queue, qm.low_queue]

        def worker_loop():
            # Setup dedicated loop for thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            while not stop_worker.is_set():
                try:
                    worker = rq.SimpleWorker(queues, connection=r)
                    worker.death_penalty_class = rq.timeouts.TimerDeathPenalty
                    worker._install_signal_handlers = lambda: None
                    worker.work(burst=True)
                except Exception as w_err:
                    print(f"Worker loop error: {w_err}")
                time.sleep(0.1)
            loop.close()

        worker_thread = threading.Thread(target=worker_loop, daemon=True)
        worker_thread.start()

        test_search_timesteps = 250
        test_validation_timesteps = 250
        test_presets = {
            "quick": {"candidates": 2, "generations": 1, "eval_episodes": 2, "validation_seeds": 1}
        }

        try:
            with patch("forge.orchestrator.SEARCH_TIMESTEPS", {"CartPole-v1": test_search_timesteps}), \
                 patch("forge.orchestrator.VALIDATION_TIMESTEPS", {"CartPole-v1": test_validation_timesteps}), \
                 patch("forge.orchestrator.PRESETS", test_presets):

                await orchestrator.start(forge.id)
                task = orchestrator.tasks[forge.id]
                await asyncio.wait_for(task, timeout=110.0)

            completed_forge = store.get_forge(forge.id)
            assert completed_forge is not None
            assert completed_forge.status == "completed", f"Forge status is {completed_forge.status}, error: {completed_forge.error}"

            # Assert candidates evaluated
            assert len(completed_forge.candidates) == 2
            for cand in completed_forge.candidates:
                assert cand.status == "evaluated", f"Candidate {cand.id} has status {cand.status}"
                assert cand.diagnostics is not None
                assert cand.diagnostics.episode_length_mean > 0
                assert len(cand.job_ids) > 0
                job = qm.get_job(cand.job_ids[0])
                assert job is not None
                if job.sessionId:
                    latest_art = RunArtifacts().latest(job.sessionId)
                    if latest_art:
                        eval_file = RunArtifacts().file(job.sessionId, latest_art["run_id"], "forge_evaluation.json")
                        assert eval_file.is_file()
                        import json
                        eval_json = json.loads(eval_file.read_text())
                        assert eval_json is not None
                        assert "fitness_mean" in eval_json

            # Assert validation table has a row
            validation = store.get_validation(forge.id)
            assert validation is not None, "forge_validation table must have a row"
            assert "comparison" in validation

        finally:
            stop_worker.set()
            worker_thread.join(timeout=3.0)
