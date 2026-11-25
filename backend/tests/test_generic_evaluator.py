import os
import tempfile
from pathlib import Path
import pytest
from stable_baselines3 import PPO

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

from policy_loop.evaluator import evaluate_generic
from rewards.policy_manager import RewardPolicy, RewardRule


def test_generic_evaluator_cartpole():
    """Verify generic evaluator runs on a PPO CartPole checkpoint with shaped rewards, video, and keyframes."""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        checkpoint_path = temp_path / "cartpole_model.zip"
        video_dir = temp_path / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)

        # Train a minimal PPO model and save checkpoint
        model = PPO("MlpPolicy", "CartPole-v1", n_steps=64, verbose=0)
        model.learn(total_timesteps=128)
        model.save(str(checkpoint_path))

        # Define reward policy
        rule = RewardRule(
            id="rule_balance",
            name="balance",
            observation="",
            condition="Expression",
            expression="1.0 - abs(obs[2])",
            reward=1.0,
        )
        policy = RewardPolicy(
            id="pol_cartpole_test",
            name="Test Balance Policy",
            environment_id="CartPole-v1",
            base_reward_mode="replace",
            rules=[rule],
        )

        fitness_spec = {
            "description": "Episode duration",
            "per_step_expression": "1.0",
            "aggregate": "sum",
            "direction": "maximize",
        }

        eval_result = evaluate_generic(
            checkpoint_path=checkpoint_path,
            environment_id="CartPole-v1",
            algorithm_id="PPO",
            seeds=[42, 43],
            max_steps=50,
            fitness_spec=fitness_spec,
            reward_policy=policy,
            video_dir=video_dir,
            video_stem="eval-test",
            keyframes=4,
        )

        assert eval_result is not None
        assert "episodes" in eval_result
        assert len(eval_result["episodes"]) == 2

        for ep in eval_result["episodes"]:
            assert "return_env" in ep
            assert "return_shaped" in ep
            assert "fitness" in ep
            assert "length" in ep
            assert "terminated" in ep
            assert "truncated" in ep
            assert "action_stats" in ep
            assert "mean_abs_action" in ep["action_stats"]
            assert "sign_flip_rate" in ep["action_stats"]
            assert "term_sums" in ep

        # Aggregate metrics
        assert "mean_return" in eval_result
        assert "mean_fitness" in eval_result
        assert "mean_shaped_return" in eval_result

        # Video and keyframes check
        assert eval_result.get("replay_url") is not None
        video_file = video_dir / "eval-test.mp4"
        assert video_file.exists()
        assert video_file.stat().st_size > 0

        keyframe_urls = eval_result.get("keyframe_urls", [])
        assert len(keyframe_urls) == 4
        for kf_url in keyframe_urls:
            kf_name = Path(kf_url).name
            kf_path = video_dir / kf_name
            assert kf_path.exists()
            assert kf_path.stat().st_size > 0


def test_generic_evaluator_fitness_uses_named_state(tmp_path):
    """Final fitness scoring must expose the same named state as reward expressions (state["torso_z"] ...)."""
    pytest.importorskip("mujoco")
    from rewards.state_schema import get_schema
    if get_schema("Hopper-v5") is None:
        pytest.skip("no Hopper-v5 state schema")
    checkpoint_path = tmp_path / "hopper_model.zip"
    model = PPO("MlpPolicy", "Hopper-v5", n_steps=64, verbose=0)
    model.learn(total_timesteps=64)
    model.save(str(checkpoint_path))

    def run(expr):
        return evaluate_generic(
            checkpoint_path=checkpoint_path, environment_id="Hopper-v5", algorithm_id="PPO", seeds=[1], max_steps=20,
            fitness_spec={"per_step_expression": expr, "aggregate": "mean", "direction": "maximize"})

    with_state = run('state["torso_z"]')
    ep = with_state["episodes"][0]
    # torso height of a standing hopper is ~1.2 m; a constant 0 / failure would not match this
    assert 0.2 < ep["fitness"] < 2.0
    # a vector element and arithmetic work too
    assert run('state["torso_z"] - 1.0 + 0.0 * state["joint_pos"][0]')["episodes"][0]["fitness"] == pytest.approx(
        ep["fitness"] - 1.0, abs=1e-3)
    # unknown state names still fail loudly
    with pytest.raises(ValueError, match="Missing state variable"):
        run('state["nope"]')
