import asyncio
import os
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

from rewards.policy_manager import RewardPolicy, RewardRule, RewardPolicyManager
from jobs.models import Job, JobPriority, JobStatus
from jobs.worker import JobExecutor
from database.session_store import SessionStore
from training.run_artifacts import RunArtifacts
from training import rl_manager as rl_mod
from app import state


@pytest.mark.asyncio
async def test_worker_reward_policy_replace_training():
    """Verify that a CartPole training job with replace-mode policy trains for steps and records policy ID."""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        db_path = str(temp_path / "sessions.db")
        runs_dir = temp_path / "runs"
        policy_dir = temp_path / "policies"
        policy_dir.mkdir(parents=True, exist_ok=True)

        policy_mgr = RewardPolicyManager(storage_dir=str(policy_dir))
        rule = RewardRule(
            id="rule_upright",
            name="upright",
            observation="",
            condition="Expression",
            expression="1.0 * (abs(obs[2]) < 0.05)",
            reward=1.0,
        )
        policy = RewardPolicy(
            id="pol_cartpole_replace",
            name="CartPole Replace",
            environment_id="CartPole-v1",
            base_reward_mode="replace",
            rules=[rule],
        )
        saved = policy_mgr.save_policy(policy)
        assert saved is True

        executor = JobExecutor()
        artifacts = RunArtifacts(runs_dir)

        with patch.object(rl_mod, 'RunArtifacts', return_value=artifacts), \
             patch('jobs.worker.RunArtifacts', return_value=artifacts), \
             patch.object(rl_mod.redis_manager, 'add_session_id'), \
             patch.object(state, 'session_store', SessionStore(db_path)), \
             patch('training.rl_manager.get_reward_policy_manager', return_value=policy_mgr), \
             patch('rewards.policy_manager.get_reward_policy_manager', return_value=policy_mgr):

            executor.rl_manager.set_main_event_loop(asyncio.get_running_loop())

            job = Job(
                id="job_test_forge_cand",
                name="CartPole Replace Mode Train",
                environment="CartPole-v1",
                algorithm="PPO",
                episodes=5,
                priority=JobPriority.NORMAL,
                status=JobStatus.QUEUED,
                rewardPolicyId="pol_cartpole_replace",
                totalTimesteps=1000,
                seed=42,
                tags={"forge_id": "test_fg", "candidate_id": "c1", "role": "search"},
            )

            metrics = await executor.execute_training(job)
            assert metrics is not None
            assert job.sessionId is not None

            session = executor.rl_manager.active_sessions.get(job.sessionId)
            assert session is not None
            assert session.reward_policy_id == "pol_cartpole_replace"
            assert session.seed == 42

            # Artifacts check
            saved_run = artifacts.latest(job.sessionId)
            assert saved_run is not None
            assert saved_run["model_available"] is True

            # Episode terms artifact check
            terms_file = artifacts.file(job.sessionId, saved_run["run_id"], "episode_terms.jsonl")
            assert terms_file.exists()
            assert terms_file.stat().st_size > 0

        executor.rl_manager.executor.shutdown(wait=True)
