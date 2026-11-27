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


def test_forge_evaluation_scores_contract_fitness_when_no_twin(tmp_path):
    """Regression: Go1/Humanoid forges were scored by the env's native return, so the default reward won by construction."""
    from jobs import gpu_training
    eps = [{"seed": 42, "return_native": 500.0, "return_shaped": 90.0, "length": 100, "terminated": True, "term_sums": {}},
           {"seed": 43, "return_native": 510.0, "return_shaped": 95.0, "length": 120, "terminated": True, "term_sums": {}}]
    result = {"eval": {"seeds": [42, 43], "episodes": eps, "mean_return_native": 505.0, "mean_return_shaped": 92.5,
                       "mean_length": 110.0, "termination_rate": 1.0},
              "fitness": {"per_step_expression": "x", "aggregate": "sum", "mean": 7.0, "std": 1.0,
                          "episodes": [{"seed": 42, "fitness": 6.0, "length": 100, "terminated": True},
                                       {"seed": 43, "fitness": 8.0, "length": 120, "terminated": True}]},
              "provenance": {}, "artifacts": {}}
    res = {"result": result, "gpu_env_id": "Brax-Humanoid", "training_compute": {}, "video_path": None}
    job = SimpleNamespace(id="j0", environment="Brax-Humanoid", hyperparameters={}, tags={})
    arts = MagicMock()
    arts.latest.return_value = {}
    twin = MagicMock(return_value={"available": False, "reason": "obs mismatch"})
    out = gpu_training._forge_evaluation(job, res, None, lambda e: e, twin, arts, "s", "r")
    assert out["fitness_mean"] == 7.0 and out["mean_fitness"] == 7.0 and out["fitness_std"] == 1.0
    assert out["env_return_mean"] == 505.0
    assert [e["fitness"] for e in out["episodes"]] == [6.0, 8.0]
    assert "contract fitness" in out["fitness_note"]
    vid = tmp_path / "eval.mp4"
    vid.write_bytes(b"x")
    with patch("core.config.VIDEO_SAVE_PATH", str(tmp_path / "videos")):
        assert gpu_training._publish_eval_video(str(vid), "j1") == "/videos/forge-eval-j1.mp4"
        assert (tmp_path / "videos" / "forge-eval-j1.mp4").is_file()
    # without a contract fitness the old (native return) behaviour is kept and labelled as such
    result["fitness"] = None
    out2 = gpu_training._forge_evaluation(job, res, None, lambda e: e, twin, arts, "s", "r")
    assert out2["fitness_mean"] == 505.0 and "native env return" in out2["fitness_note"]
