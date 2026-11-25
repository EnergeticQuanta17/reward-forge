"""GPU (mjx) app-path glue: forge support for GPU envs, CPU dry run routing, dashboard WS routing, progress fields."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from forge.config import FORGE_SUPPORTED_ENVS, SEARCH_TIMESTEPS, VALIDATION_TIMESTEPS
from forge.models import RewardCandidateDraft, RewardTerm
from training.backends.brax_mjx import progress_message


def test_gpu_envs_are_forge_supported_with_budgets():
    assert FORGE_SUPPORTED_ENVS["Brax-Hopper"] == "PPO"
    assert SEARCH_TIMESTEPS["Brax-Hopper"] > 0 and VALIDATION_TIMESTEPS["Brax-Hopper"] >= SEARCH_TIMESTEPS["Brax-Hopper"]
    assert "CartPole-v1" in FORGE_SUPPORTED_ENVS  # CPU envs untouched


def test_progress_message_carries_backend_num_envs_and_sps():
    msg = json.loads(progress_message({"step": 100, "total_steps": 1000, "progress": 0.1, "sps": 12345.0,
                                       "eval_reward": 3.0}, "s1", 3.0, num_envs=1024))
    d = msg["data"]
    assert d["backend"] == "mjx" and d["num_envs"] == 1024 and d["steps_per_second"] == 12345.0


def test_gpu_dry_run_uses_cpu_worker_not_gym():
    from forge.validator import validate_candidate_dry_run
    cand = RewardCandidateDraft(label="x", strategy="y", base_reward_mode="replace",
                                terms=[RewardTerm(name="fwd", expression='state["forward_vel"]', weight=1.0, intent="i")])
    fake = {"errors": [], "warnings": ["w"], "random_native_return": 4.5}
    with patch("training.backends.brax_mjx.dry_run_candidate", return_value=fake) as m:
        errs, warns, rf = validate_candidate_dry_run(cand, "Brax-Hopper", None)
    assert (errs, warns, rf) == ([], ["w"], 4.5)
    spec = m.call_args.args[1]
    assert spec["mode"] == "replace" and spec["terms"][0]["expression"] == 'state["forward_vel"]'


def test_dashboard_start_training_routes_gpu_env_to_job_queue():
    from app.websocket.handlers import training
    sent = []
    qm = MagicMock()
    qm.create_job.return_value = SimpleNamespace(id="job-1")
    mgr = MagicMock()

    async def send(cid, msg):
        sent.append(json.loads(msg))
    mgr.send_message = send
    rl = MagicMock()
    with patch.object(training.state, "job_queue_manager", qm), patch.object(training.state, "manager", mgr), \
            patch.object(training.state, "rl_manager", rl):
        asyncio.run(training.handle_start_training("c1", {"session_id": "sess-9", "environment": "Brax-Hopper",
                                                          "algorithm": "PPO", "hyperparameters": {"num_envs": 512}}))
    req = qm.create_job.call_args.args[0]
    assert req.environment == "Brax-Hopper" and req.hyperparameters == {"num_envs": 512}
    assert req.totalTimesteps == 6553600          # gpu_backend.default_num_timesteps of the env config
    assert req.tags["session_id"] == "sess-9"
    qm.start_watching_job.assert_called_once_with("job-1", "c1")
    assert sent[0]["type"] == "training_start_success" and sent[0]["data"]["job_id"] == "job-1"
    rl.create_session.assert_not_called()          # never the in-process SB3 path


def test_static_validation_uses_gpu_env_config_dimensions():
    from forge.validator import validate_candidate_static
    ok = RewardCandidateDraft(label="x", strategy="y", base_reward_mode="replace",
                              terms=[RewardTerm(name="ctrl", expression="-(action[0]*action[0]+action[2]*action[2])",
                                                weight=0.1, intent="i")])
    bad = RewardCandidateDraft(label="x", strategy="y", base_reward_mode="replace",
                               terms=[RewardTerm(name="bad", expression="action[3]", weight=1.0, intent="i")])
    assert validate_candidate_static(ok, "Brax-Hopper") == []        # Hopper has 3 actuators
    assert any("action[3] out of bounds" in e for e in validate_candidate_static(bad, "Brax-Hopper"))
