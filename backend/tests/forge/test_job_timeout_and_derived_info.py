"""Regressions for the HalfCheetah forge failures (Nov 2026).

1. RQ 1.x ignores ``timeout=`` in ``Queue.enqueue`` (it only recognises ``job_timeout``),
   so every training job silently ran under RQ's 180 s default and long forge runs died
   with "Task exceeded maximum timeout value (180 seconds)".
2. HalfCheetah-v5 ``obs[0]`` is the torso ``rootz`` joint, not the front-foot height; goals
   about the front leg need ``info["front_foot_z"]``, which the wrapper now derives.
"""

from unittest.mock import MagicMock, patch

import gymnasium as gym
import pytest
from rq import Queue

from jobs.models import CreateJobRequest
from jobs.queue_manager import JOB_TIMEOUT_S, JobQueueManager
from rewards.derived_info import add_derived_info


def test_create_job_passes_real_rq_timeout():
    """The timeout must reach RQ's job, not the worker function's kwargs."""
    captured = {}

    def fake_create_job(self, func, args=None, kwargs=None, timeout=None, **rest):
        captured.update(timeout=timeout, kwargs=kwargs)
        job = MagicMock()
        job.id = "rq-test-id"
        return job

    with patch.object(JobQueueManager, "_load_jobs_from_redis", create=True), \
         patch.object(Queue, "create_job", fake_create_job), \
         patch.object(Queue, "enqueue_job", lambda self, job, **kw: job):
        qm = JobQueueManager.__new__(JobQueueManager)
        redis = MagicMock()
        qm.redis = redis
        qm.normal_queue = qm.high_queue = qm.low_queue = Queue("normal", connection=redis)
        qm.jobs, qm.rq_job_to_job, qm.job_order = {}, {}, []
        qm._update_queue_positions = lambda: None
        qm._save_job_to_redis = lambda job: None
        qm._save_job_order_to_redis = lambda: None

        qm.create_job(CreateJobRequest(
            name="t", environment="HalfCheetah-v5", algorithm="PPO", episodes=20, totalTimesteps=200_000,
        ))

    assert captured["timeout"] == JOB_TIMEOUT_S
    assert JOB_TIMEOUT_S > Queue.DEFAULT_TIMEOUT
    assert "timeout" not in (captured["kwargs"] or {}), "timeout leaked into the worker function kwargs"


def test_half_cheetah_derived_info_tracks_front_foot():
    env = gym.make("HalfCheetah-v5")
    try:
        obs, _ = env.reset(seed=0)
        heights = []
        for _ in range(200):
            obs, _, _, _, info = env.step(env.action_space.sample())
            add_derived_info(env, info)
            heights.append(info["front_foot_z"])
            # obs[0] is rootz (torso offset) and obs[1] the torso pitch, not foot quantities
            assert info["torso_angle"] == pytest.approx(float(obs[1]))
            assert info["torso_z"] - float(obs[0]) == pytest.approx(0.7, abs=0.05)
        assert max(heights) - min(heights) > 0.05, "front_foot_z should move with the leg"
        assert set(info) >= {"front_foot_z", "back_foot_z", "head_z", "torso_z", "torso_angle"}
    finally:
        env.close()


def test_derived_info_is_noop_for_other_envs():
    env = gym.make("CartPole-v1")
    try:
        env.reset(seed=0)
        info = {"a": 1}
        assert add_derived_info(env, info) == {"a": 1}
    finally:
        env.close()
