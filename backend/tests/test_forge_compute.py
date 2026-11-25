"""Forge compute settings: device / parallel envs / vec-env type / resource release.

Runs on CPU-only machines (CI, Mac): CUDA paths are exercised through the fallback logic.
"""
import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

from training import compute
from training.compute import (
    ComputeSettings, compute_settings_for_job, make_training_vec_env, release_training_resources,
    resolve_device, resolve_n_envs, resolve_vec_env_type, scaled_rollout_params,
)
from training.trainer_backends import resolve_trainer_backend
from rewards.policy_manager import RewardPolicy, RewardRule, RewardPolicyManager


def _const_policy(value=2.0):
    rule = RewardRule(id="r_const", name="const", observation="", condition="Expression",
                      expression="1.0", reward=value)
    return RewardPolicy(id="pol_const", name="Const", environment_id="CartPole-v1",
                        base_reward_mode="replace", rules=[rule])


# --- resolution logic -------------------------------------------------------------------------

def test_defaults_keep_legacy_single_env(monkeypatch):
    for var in ("FORGE_N_ENVS", "FORGE_DEVICE", "FORGE_VEC_ENV", "FORGE_TORCH_THREADS", "FORGE_TRAINER_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    s = compute_settings_for_job("Hopper-v5")
    assert s.n_envs == 1 and s.vec_env == "dummy" and s.torch_threads is None and s.trainer_backend == "sb3"
    assert s.device in ("cpu", "cuda")


def test_device_resolution_falls_back_without_cuda(monkeypatch):
    monkeypatch.setattr(compute, "_cuda_available", lambda: False)
    monkeypatch.setattr(compute, "_mps_available", lambda: True)
    assert resolve_device("auto") == "cpu"      # MPS is never auto-selected
    assert resolve_device("cuda") == "cpu"      # explicit cuda without CUDA falls back
    assert resolve_device("mps") == "mps"
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("bogus") == "cpu"
    monkeypatch.setattr(compute, "_cuda_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    assert resolve_device("cuda:1") == "cuda:1"


def test_n_envs_resolution(monkeypatch):
    assert resolve_n_envs("1") == 1
    assert resolve_n_envs("8") == 8
    assert resolve_n_envs("0") == 1
    assert resolve_n_envs("nope") == 1
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    monkeypatch.setenv("FORGE_WORKERS_HINT", "3")
    assert resolve_n_envs("auto") == 8
    monkeypatch.setenv("FORGE_WORKERS_HINT", "1")
    assert resolve_n_envs("auto") == compute.MAX_AUTO_N_ENVS


def test_vec_env_type():
    assert resolve_vec_env_type("Hopper-v5", 1, "subproc") == "dummy"
    assert resolve_vec_env_type("CartPole-v1", 8, "auto") == "dummy"
    assert resolve_vec_env_type("HalfCheetah-v5", 8, "auto") == "subproc"
    assert resolve_vec_env_type("LunarLander-v3", 8, "auto") == "subproc"
    assert resolve_vec_env_type("CartPole-v1", 4, "subproc") == "subproc"


def test_rollout_scaling_keeps_update_size():
    assert scaled_rollout_params("PPO", 1, {}) == {}
    assert scaled_rollout_params("PPO", 8, {}) == {"n_steps": 256}
    assert scaled_rollout_params("PPO", 4, {}) == {"n_steps": 512}
    assert scaled_rollout_params("PPO", 8, {"n_steps": 128}) == {}   # explicit choice wins
    assert scaled_rollout_params("A2C", 8, {}) == {}
    assert scaled_rollout_params("DQN", 8, {}) == {}


def test_mjx_backend_selection_is_explicit_never_silent():
    assert resolve_trainer_backend("sb3") == "sb3"
    assert resolve_trainer_backend("mjx") == "mjx" and resolve_trainer_backend("brax_mjx") == "mjx"
    assert resolve_trainer_backend("sb3", environment_id="Hopper-v5") == "sb3"
    assert resolve_trainer_backend("mjx", environment_id="Hopper-v5") == "mjx"
    assert resolve_trainer_backend(None, environment_id="Playground-Go1JoystickFlatTerrain") == "mjx"
    with pytest.raises(ValueError):           # GPU-only env cannot be forced onto sb3
        resolve_trainer_backend("sb3", environment_id="Brax-Hopper")
    with pytest.raises(ValueError):           # no twin: refuse instead of silently running sb3
        resolve_trainer_backend("mjx", environment_id="CartPole-v1")
    with pytest.raises(ValueError):
        resolve_trainer_backend("whatever")


# --- the reward wrapper is active in every parallel env ---------------------------------------

@pytest.mark.parametrize("vec_type", ["dummy", "subproc"])
def test_reward_policy_applies_in_every_env(vec_type):
    venv = make_training_vec_env("CartPole-v1", 3, vec_type, reward_policy=_const_policy(2.0), env_config={})
    try:
        venv.seed(7)
        venv.reset()
        import numpy as np
        for _ in range(5):
            _, rewards, _, infos = venv.step(np.array([venv.action_space.sample() for _ in range(3)]))
            assert list(rewards) == [2.0, 2.0, 2.0]   # replace mode: base reward 1.0 is gone
            assert all("reward_breakdown" in info for info in infos)
    finally:
        venv.close()


# --- end-to-end: short CartPole training through RLManager with 4 envs ------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("vec_type", ["dummy", "subproc"])
async def test_forge_job_trains_with_parallel_envs(monkeypatch, vec_type):
    from jobs.models import Job, JobPriority, JobStatus
    from jobs.worker import JobExecutor
    from database.session_store import SessionStore
    from training.run_artifacts import RunArtifacts
    from training import rl_manager as rl_mod
    from app import state

    monkeypatch.setenv("FORGE_N_ENVS", "4")
    monkeypatch.setenv("FORGE_DEVICE", "auto")
    monkeypatch.setenv("FORGE_VEC_ENV", vec_type)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        policy_mgr = RewardPolicyManager(storage_dir=str(temp_path / "policies"))
        assert policy_mgr.save_policy(_const_policy(2.0)) is True
        artifacts = RunArtifacts(temp_path / "runs")
        executor = JobExecutor()

        with patch.object(rl_mod, 'RunArtifacts', return_value=artifacts), \
             patch('jobs.worker.RunArtifacts', return_value=artifacts), \
             patch.object(rl_mod.redis_manager, 'add_session_id'), \
             patch.object(state, 'session_store', SessionStore(str(temp_path / "sessions.db"))), \
             patch('training.rl_manager.get_reward_policy_manager', return_value=policy_mgr), \
             patch('rewards.policy_manager.get_reward_policy_manager', return_value=policy_mgr):
            executor.rl_manager.set_main_event_loop(asyncio.get_running_loop())
            job = Job(
                id=f"job_parallel_{vec_type}", name="CartPole parallel", environment="CartPole-v1",
                algorithm="PPO", episodes=5, priority=JobPriority.NORMAL, status=JobStatus.QUEUED,
                rewardPolicyId="pol_const", totalTimesteps=4096, seed=42,
                tags={"forge_id": "fg", "candidate_id": "c1", "role": "search", "evaluate": "forge"},
            )
            metrics = await executor.execute_training(job)

            assert executor.compute["n_envs"] == 4 and executor.compute["vec_env"] == vec_type
            session = executor.rl_manager.active_sessions[job.sessionId]
            assert session.execution_start["compute"]["n_envs"] == 4

            model = executor.rl_manager.algorithm_manager.get_model(job.sessionId)
            assert model.n_envs == 4
            assert model.n_steps == 512                      # 4 * 512 == 2048 rollout, as with 1 env
            assert str(model.device) in ("cpu", "cuda")
            assert model.num_timesteps >= 4096

            # Episodes from every env are logged, and each saw the replace-mode reward (2/step).
            history = metrics["episode_terms"]
            assert len(history) > 4
            for entry in history:
                assert entry["reward"] == pytest.approx(2.0 * entry["length"])
                assert entry["terms"]["const"] == pytest.approx(2.0 * entry["length"])

            report = release_training_resources(executor.rl_manager, job.sessionId)
            assert executor.rl_manager.algorithm_manager.get_model(job.sessionId) is None
            assert isinstance(report, dict)

        executor.rl_manager.executor.shutdown(wait=True)


def test_compute_settings_dict_roundtrip():
    s = ComputeSettings(device="cuda", n_envs=8, vec_env="subproc", torch_threads=2)
    assert s.to_dict() == {"device": "cuda", "n_envs": 8, "vec_env": "subproc", "torch_threads": 2,
                           "trainer_backend": "sb3"}
