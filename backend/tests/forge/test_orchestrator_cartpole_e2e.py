import asyncio
import os
import tempfile
import pytest
from unittest.mock import patch

os.environ["FORGE_LLM_PROVIDER"] = "fake"
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from database.forge_store import ForgeStore
from database.lineage_store import LineageStore
from forge.models import ForgeRecord, GoalContractDraft, RewardCandidateDraft, RewardTerm, FitnessSpec
from forge.orchestrator import ForgeOrchestrator
from jobs.queue_manager import JobQueueManager
from jobs.worker import JobExecutor
from training.rl_manager import RLManager
from training.run_artifacts import RunArtifacts
from app import state


@pytest.mark.slow
@pytest.mark.asyncio
async def test_orchestrator_cartpole_e2e():
    """End-to-end integration test of Forge loop with CartPole on fake provider."""
    # Check Redis
    import redis
    try:
        r = redis.Redis(host="localhost", port=6379, db=int(os.environ.get("REDIS_DB", "15")))
        r.ping()
    except Exception:
        pytest.skip("Redis is unavailable on localhost:6379")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "forge_e2e.db")
        lineage_db_path = os.path.join(tmpdir, "lineage_e2e.db")

        store = ForgeStore(db_path)
        lin_store = LineageStore(lineage_db_path)

        # Build custom minimal contract for speed
        term = RewardTerm(
            name="upright",
            expression="1.0 - abs(obs[2]) / 0.209",
            weight=1.0,
            intent="Keep upright",
        )
        cand_draft = RewardCandidateDraft(
            label="Fast Test Cand",
            strategy="Direct upright bonus",
            base_reward_mode="replace",
            terms=[term],
        )
        fitness = FitnessSpec(
            description="Upright steps",
            per_step_expression="1.0",
            aggregate="sum",
            direction="maximize",
        )
        contract = GoalContractDraft(
            interpretation="Fast test goal",
            fitness=fitness,
            ambiguities=[],
            candidates=[cand_draft],
        )

        forge = ForgeRecord(
            id="forge_e2e_cp",
            goal="Keep CartPole upright",
            environment_id="CartPole-v1",
            algorithm_id="PPO",
            preset="quick",
            status="awaiting_approval",
            engine="fake",
            llm_provider="fake",
            contract=contract,
        )
        store.create_forge(forge)

        # Worker executor to process jobs synchronously/asynchronously
        rl_mgr = RLManager(max_concurrent_sessions=2)
        rl_mgr.set_main_event_loop(asyncio.get_running_loop())
        qm = JobQueueManager(rl_manager=rl_mgr, redis_conn=r, max_concurrent=2)
        # Jobs from earlier runs of this test persist in Redis under the same forge id; the
        # orchestrator would re-attach to them instead of submitting fresh validation jobs.
        qm.jobs = {k: v for k, v in qm.jobs.items() if (v.tags or {}).get("forge_id") != forge.id}

        orchestrator = ForgeOrchestrator(
            forge_store=store,
            queue_manager=qm,
            lineage_store=lin_store,
        )

        # Mock queue create_job to train fast directly via execute_training or fast budget
        original_create_job = qm.create_job
        executor = JobExecutor()
        executor.rl_manager = rl_mgr

        submitted = []

        def fast_create_job(req):
            submitted.append(req)
            req.totalTimesteps = 250  # tiny budget for test speed
            job = original_create_job(req)
            # Run job synchronously in background task
            async def run_it():
                try:
                    await executor.execute_training(job)
                    if job.sessionId:
                        art = RunArtifacts().latest(job.sessionId)
                        if art:
                            eval_data = {
                                "episodes": [
                                    {
                                        "return_env": 50.0,
                                        "return_shaped": 50.0,
                                        "fitness": 50.0,
                                        "length": 50,
                                        "terminated": False,
                                        "term_sums": {"upright": 50.0},
                                        "action_stats": {"mean_magnitude": 0.5, "sign_flip_rate": 0.1},
                                    }
                                ],
                                "fitness_mean": 50.0,
                                "fitness_std": 0.0,
                                "env_return_mean": 50.0,
                                "shaped_return_mean": 50.0,
                                "video_url": None,
                                "keyframe_urls": [],
                            }
                            RunArtifacts().save_json(job.sessionId, art["run_id"], "forge_evaluation.json", eval_data)
                    await qm.on_training_completed(job.id, {"averageReward": 50.0}, None, None)
                except Exception as ex:
                    await qm.on_training_failed(job.id, str(ex))
            asyncio.create_task(run_it())
            return job

        qm.create_job = fast_create_job

        try:
            with patch("forge.orchestrator.SEARCH_TIMESTEPS", {"CartPole-v1": 250}), \
                 patch("forge.orchestrator.VALIDATION_TIMESTEPS", {"CartPole-v1": 250}), \
                 patch("forge.orchestrator.PRESETS", {"quick": {"candidates": 1, "generations": 1, "eval_episodes": 2, "validation_seeds": 1}}), \
                 patch("forge.orchestrator.rank_candidates", lambda cands, direction="maximize": list(cands)):
                # rank_candidates may drop a 250-step candidate on diagnostics flags; force a winner so
                # the validation stage always runs here.

                await orchestrator.start(forge.id)
                # Wait for orchestrator task to complete
                task = orchestrator.tasks[forge.id]
                await asyncio.wait_for(task, timeout=45.0)

            completed_forge = store.get_forge(forge.id)
            assert completed_forge.status == "completed", f"Forge failed with: {completed_forge.error}"
            assert len(completed_forge.candidates) >= 1
            assert completed_forge.candidates[0].status == "evaluated"
            assert completed_forge.report is not None
            assert completed_forge.lineage_root_id is not None

            # Validation jobs (the baseline has no reward policy) must carry the contract's fitness
            # spec, or the baseline is scored on default env return instead of fitness.
            import json as _json
            val_reqs = [r for r in submitted if r.tags.get("role") in ("validation", "baseline")]
            assert {r.tags["role"] for r in val_reqs} == {"validation", "baseline"}
            for r in val_reqs:
                assert _json.loads(r.tags["fitness_spec"]) == completed_forge.contract.fitness.model_dump()
            # Every validation job names its arm; the fair fitness-direct arm trains on the fitness expression.
            arms_run = {r.tags["arm"] for r in val_reqs}
            assert arms_run == {"treatment", "fitness_direct", "default"}
            direct = next(r for r in val_reqs if r.tags["arm"] == "fitness_direct")
            assert direct.rewardPolicyId and direct.rewardPolicyId.endswith("_arm_fitness_direct")
            assert next(r for r in val_reqs if r.tags["arm"] == "default").rewardPolicyId is None
            validation = completed_forge.validation
            assert set(validation["baselines"]) == {"fitness_direct", "default"}
            assert validation["comparison"]["primary_arm"] in ("fitness_direct", "default")
            assert validation["comparison"]["claim_ready"] is False  # one seed can never be claim-ready
            assert {s["arm"] for s in validation["comparison"]["skipped_arms"]} == {"default_targeted"}
            assert completed_forge.report["baseline_arms"]
        finally:
            rl_mgr.shutdown()
