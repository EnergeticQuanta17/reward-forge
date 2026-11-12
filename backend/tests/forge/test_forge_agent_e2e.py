import asyncio
import json
import os
import resource
import tempfile
import threading
import time
import pytest
import redis
import rq
import rq.timeouts
from unittest.mock import patch
from fastapi.testclient import TestClient

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

# Raise file descriptor limit on macOS to avoid [Errno 24] Too many open files
try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(4096, hard), hard))
except Exception:
    pass

from app.application import create_app
from database.forge_store import ForgeStore, get_forge_store
from database.lineage_store import LineageStore
from forge.models import (
    ForgeRecord,
    GoalContractDraft,
    RewardCandidateDraft,
    RewardTerm,
    FitnessSpec,
    ReflectionDraft,
    JudgeBatchVerdict,
    CandidateJudgeVerdict,
    Usage,
)
from forge.orchestrator import ForgeOrchestrator
from jobs.queue_manager import JobQueueManager
from training.rl_manager import RLManager


@pytest.mark.asyncio
async def test_forge_agent_e2e_with_redis():
    """
    E2E integration test:
    Forge running in agent mode (engine="agent") driven by an external simulated agent
    thread answering tasks over the REST API. Uses Redis + RQ SimpleWorker to evaluate
    candidates on CartPole-v1.
    """
    try:
        r = redis.Redis(host="localhost", port=6379, db=int(os.environ.get("REDIS_DB", "15")))
        r.ping()
        r.flushdb()
    except Exception:
        pytest.skip("Redis is unavailable on localhost:6379")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "forge_agent_e2e.db")
        lineage_db_path = os.path.join(tmpdir, "lineage_agent_e2e.db")

        store = get_forge_store(db_path)
        lin_store = LineageStore(lineage_db_path)

        app = create_app()
        app.state.forge_store = store
        from app import state
        orig_forge_store = getattr(state, "forge_store", None)
        state.forge_store = store
        client = TestClient(app)

        forge_id = "forge_agent_e2e_01"
        forge = ForgeRecord(
            id=forge_id,
            goal="Keep CartPole upright and centered",
            environment_id="CartPole-v1",
            algorithm_id="PPO",
            preset="quick",
            status="awaiting_approval",
            engine="agent",
            llm_provider="mcp-agent",
            llm_model="simulated-agent 1.0",
            usage=Usage(cost_usd=None),
        )

        term1 = RewardTerm(
            name="upright",
            expression="1.0 - abs(obs[2]) / 0.209",
            weight=1.0,
            intent="Keep upright",
        )
        cand1 = RewardCandidateDraft(
            label="Agent Candidate 1",
            strategy="Keep upright",
            base_reward_mode="replace",
            terms=[term1],
        )
        cand2 = RewardCandidateDraft(
            label="Agent Candidate 2",
            strategy="Keep upright and centered",
            base_reward_mode="replace",
            terms=[
                term1,
                RewardTerm(
                    name="center",
                    expression="1.0 - abs(obs[0]) / 2.4",
                    weight=0.5,
                    intent="Keep centered",
                ),
            ],
        )
        fitness = FitnessSpec(
            description="Upright steps",
            per_step_expression="1.0",
            aggregate="sum",
            direction="maximize",
        )
        contract = GoalContractDraft(
            interpretation="Keep CartPole balanced",
            fitness=fitness,
            ambiguities=[],
            candidates=[cand1, cand2],
        )
        forge.contract = contract
        store.create_forge(forge)

        rl_mgr = RLManager(max_concurrent_sessions=2)
        rl_mgr.set_main_event_loop(asyncio.get_running_loop())
        qm = JobQueueManager(rl_manager=rl_mgr, redis_conn=r, max_concurrent=2)

        orchestrator = ForgeOrchestrator(
            forge_store=store,
            queue_manager=qm,
            lineage_store=lin_store,
        )

        stop_threads = threading.Event()

        # 1. Simulated Agent Thread answering tasks via REST API
        def simulated_agent_loop():
            while not stop_threads.is_set():
                try:
                    tasks_res = client.get(f"/api/agent/tasks?forge_id={forge_id}&status=pending")
                    if tasks_res.status_code == 200:
                        pending_tasks = tasks_res.json()
                        for t in pending_tasks:
                            t_id = t["id"]
                            kind = t["kind"]
                            # Claim
                            claim_res = client.post(
                                f"/api/agent/tasks/{t_id}/claim",
                                json={"claimed_by": "simulated-agent"},
                            )
                            if claim_res.status_code != 200:
                                continue

                            # Build response payload based on task kind
                            if kind == "judge":
                                # Support batch or single judge verdict
                                schema_str = t.get("json_schema", "")
                                if "JudgeBatchVerdict" in schema_str or "verdicts" in schema_str:
                                    cands = store.list_candidates(forge_id)
                                    verdicts = [
                                        {
                                            "candidate_id": c.id,
                                            "alignment": 9,
                                            "behavior_summary": "Pole balanced cleanly",
                                            "matches_goal": True,
                                            "concerns": [],
                                        }
                                        for c in cands
                                    ]
                                    payload = {"verdicts": verdicts}
                                else:
                                    payload = {
                                        "alignment": 9,
                                        "behavior_summary": "Pole balanced cleanly",
                                        "matches_goal": True,
                                        "concerns": [],
                                    }
                            elif kind == "reflection":
                                payload = {
                                    "analysis": "Generation 0 performed well; refine centering weights.",
                                    "per_candidate": [],
                                    "next_candidates": [cand1.model_dump(), cand2.model_dump()],
                                }
                            elif kind == "contract":
                                payload = contract.model_dump()
                            else:
                                payload = cand1.model_dump()

                            # Submit
                            client.post(
                                f"/api/agent/tasks/{t_id}/submit",
                                json={"result": payload, "model": "claude-code-simulated"},
                            )
                except Exception as loop_err:
                    print(f"Simulated agent error: {loop_err}")
                time.sleep(0.2)

        agent_thread = threading.Thread(target=simulated_agent_loop, daemon=True)
        agent_thread.start()

        # 2. RQ burst worker thread (only if no daemon worker is already active)
        active_workers = rq.Worker.all(connection=r)
        worker_thread = None
        if not active_workers:
            queues = [qm.high_queue, qm.normal_queue, qm.low_queue]

            def worker_loop():
                while not stop_threads.is_set():
                    try:
                        worker = rq.SimpleWorker(queues, connection=r, name=f"test_worker_{time.time()}")
                        worker.death_penalty_class = rq.timeouts.TimerDeathPenalty
                        worker._install_signal_handlers = lambda: None
                        worker.work(burst=True)
                    except Exception as err:
                        print(f"E2E worker error: {err}")
                    time.sleep(0.5)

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
            assert completed_forge.status == "completed", f"Forge status: {completed_forge.status}, error: {completed_forge.error}"
            assert completed_forge.llm_provider == "mcp-agent"
            assert completed_forge.usage.cost_usd is None  # agent cost is null

            # Assert candidates evaluated
            assert len(completed_forge.candidates) == 2
            for cand in completed_forge.candidates:
                assert cand.status == "evaluated"
                assert cand.diagnostics is not None
                assert cand.diagnostics.episode_length_mean > 0

        finally:
            state.forge_store = orig_forge_store
            stop_threads.set()
            agent_thread.join(timeout=3.0)
            if worker_thread:
                worker_thread.join(timeout=3.0)
