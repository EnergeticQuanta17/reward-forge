"""Named state variables: schemas vs live MuJoCo data, interpreter grammar, validator, prompts."""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("mujoco")

from forge.models import RewardCandidateDraft, RewardTerm  # noqa: E402
from forge.prompts import format_env_context, render_system_prompt  # noqa: E402
from forge.validator import validate_candidate_static  # noqa: E402
from rewards.env_wrapper import CustomRewardWrapper  # noqa: E402
from rewards.expression import evaluate_expression, parse_expression  # noqa: E402
from rewards.policy_manager import RewardPolicy, RewardRule  # noqa: E402
from rewards.state_schema import (  # noqa: E402
    GYMNASIUM, ObsSource, StateSchema, StateVar, get_schema, register_schema, registered_envs,
)

clip10 = lambda a: np.clip(a, -10, 10)  # noqa: E731


def _expected(env_id, u, info):
    """Independent expectation for each state variable straight from MuJoCo data (not from obs)."""
    q, v, d = u.data.qpos, u.data.qvel, u.data
    if env_id == "Hopper-v5" or env_id == "Walker2d-v5":
        n = 3 if env_id == "Hopper-v5" else 6
        return {"torso_z": q[1], "torso_pitch": q[2], "joint_pos": q[3:3 + n], "forward_vel": clip10(v[0]),
                "vertical_vel": clip10(v[1]), "pitch_rate": clip10(v[2]), "joint_vel": clip10(v[3:3 + n]),
                "torso_x": q[0]}
    if env_id == "HalfCheetah-v5":
        return {"torso_z": q[1], "torso_pitch": q[2], "joint_pos": q[3:9], "forward_vel": v[0], "vertical_vel": v[1],
                "pitch_rate": v[2], "joint_vel": v[3:9], "torso_x": q[0]}
    if env_id in ("Ant-v5", "Humanoid-v5", "HumanoidStandup-v5"):
        nj = 8 if env_id == "Ant-v5" else 17
        out = {"torso_z": q[2], "torso_quat": q[3:7], "joint_pos": q[7:7 + nj], "base_lin_vel": v[0:3],
               "base_ang_vel": v[3:6], "joint_vel": v[6:6 + nj]}
        if env_id != "HumanoidStandup-v5":
            out["torso_x"] = q[0]
        return out
    if env_id == "Swimmer-v5":
        return {"tip_angle": q[2], "joint_pos": q[3:5], "forward_vel": v[0], "lateral_vel": v[1], "tip_ang_vel": v[2],
                "joint_vel": v[3:5], "torso_x": q[0]}
    if env_id == "InvertedPendulum-v5":
        return {"cart_x": q[0], "pole_angle": q[1], "cart_vel": v[0], "pole_ang_vel": v[1]}
    if env_id == "InvertedDoublePendulum-v5":
        return {"cart_x": q[0], "sin_pole_angles": np.sin(q[1:3]), "cos_pole_angles": np.cos(q[1:3]),
                "cart_vel": clip10(v[0]), "pole_ang_vel": clip10(v[1:3]), "constraint_force": clip10(d.qfrc_constraint[0])}
    if env_id == "Reacher-v5":
        return {"cos_joint_pos": np.cos(q[:2]), "sin_joint_pos": np.sin(q[:2]), "target_pos": q[2:4], "joint_vel": v[:2],
                "fingertip_to_target": (u.get_body_com("fingertip") - u.get_body_com("target"))[:2]}
    if env_id == "Pusher-v5":
        return {"joint_pos": q[:7], "joint_vel": v[:7], "tips_arm_pos": u.get_body_com("tips_arm"),
                "object_pos": u.get_body_com("object"), "goal_pos": u.get_body_com("goal")}
    raise AssertionError(env_id)


@pytest.mark.parametrize("env_id", ["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Ant-v5", "Humanoid-v5",
                                    "HumanoidStandup-v5", "Swimmer-v5", "InvertedPendulum-v5",
                                    "InvertedDoublePendulum-v5", "Reacher-v5", "Pusher-v5"])
def test_schema_matches_mujoco_data(env_id):
    schema = get_schema(env_id)
    env = gym.make(env_id)
    obs, _ = env.reset(seed=3)
    env.action_space.seed(3)
    for _ in range(25):
        obs, _, term, trunc, info = env.step(env.action_space.sample())
        state = schema.extract(obs, dict(info))
        expected = _expected(env_id, env.unwrapped, info)
        if "torso_x" in expected:
            expected["step_x_velocity"] = info["x_velocity"]
            assert abs(info["x_position"] - expected["torso_x"]) < 1e-12
        assert set(expected) == set(schema.names()), (set(expected) ^ set(schema.names()))
        for name, want in expected.items():
            var = schema.variables[name]
            got = np.asarray(state[name])
            assert got.shape == var.shape, name
            np.testing.assert_allclose(got, np.asarray(want, dtype=float).reshape(var.shape), atol=1e-9, err_msg=f"{env_id}:{name}")
        if term or trunc:
            obs, _ = env.reset()
    env.close()


def test_registry_and_describe():
    assert {"Hopper-v5", "Ant-v5", "Pusher-v5"} <= set(registered_envs())
    text = get_schema("Hopper-v5").describe()
    assert 'state["torso_z"]' in text and 'state["joint_pos"][0..2]' in text
    assert get_schema("CartPole-v1") is None


def test_other_backends_can_register_schemas():
    schema = StateSchema("Go1-joystick", "mjx", {"base_height": StateVar("base_height", (), "m", "Base height", source=("qpos", 2))},
                         extractor=lambda obs=None, info=None, data=None, **_: {"base_height": data["qpos"][2]})
    register_schema(schema)
    assert get_schema("Go1-joystick", backend="mjx") is schema
    assert get_schema("Go1-joystick", backend=GYMNASIUM) is None
    assert schema.extract(data={"qpos": [0, 0, 0.27]}) == {"base_height": 0.27}


def test_interpreter_state_semantics_and_backward_compat():
    ctx = {"obs": [1.0, 2.0], "prev_obs": [0.0, 0.0], "action": [0.5], "original_reward": 0.0, "t": 1.0, "info": {},
           "state": {"torso_z": 1.25, "joint_pos": np.array([0.1, 0.2, 0.3])}}
    assert evaluate_expression('state["torso_z"] + state["joint_pos"][2]', ctx) == pytest.approx(1.55)
    assert evaluate_expression("obs[0] + obs[1]", ctx) == 3.0
    for bad in ['state["joint_pos"]', 'state["torso_z"][0]', 'state["joint_pos"][3]', 'state["missing"]']:
        with pytest.raises(ValueError):
            evaluate_expression(bad, ctx)
    for bad in ['state[0]', 'state["A"]', 'state["a"]["b"]', 'state["a"][-1]', 'state["a"][1:2]', 'state[x]', 'state["a"][0][0]', "state"]:
        with pytest.raises(ValueError):
            parse_expression(bad)


def test_validator_checks_state_names():
    def check(expr, env_id="Hopper-v5"):
        cand = RewardCandidateDraft(label="c", strategy="s", terms=[RewardTerm(name="term_a", expression=expr, weight=1.0, intent="i")])
        return validate_candidate_static(cand, env_id)

    assert check('state["torso_z"] - 1.0 + state["joint_pos"][2]') == []
    assert check("obs[0] + obs[5]") == []                                  # obs[i] keeps working
    assert any("bogus" in e for e in check('state["bogus"]'))
    assert any("vector" in e for e in check('state["joint_pos"]'))
    assert any("scalar" in e for e in check('state["torso_z"][0]'))
    assert any("out of bounds" in e for e in check('state["joint_pos"][3]'))
    assert any("no named state variables" in e for e in check('state["torso_z"]', "CartPole-v1"))
    assert check("obs[2]", "CartPole-v1") == []


def test_prompt_contains_schema_only_for_schema_envs():
    assert 'state["torso_z"]' in format_env_context("Hopper-v5")
    assert 'state["torso_z"]' in render_system_prompt("Hopper-v5")
    assert "Named state variables" not in format_env_context("CartPole-v1")
    assert 'state["name"]' in render_system_prompt("CartPole-v1")   # grammar doc mentions it generically


def test_wrapper_evaluates_state_terms():
    env = gym.make("Hopper-v5")
    rule = RewardRule("r", "", "Expression", reward=1.0, name="z", expression='state["torso_z"] - obs[0] + 2 * state["joint_pos"][1] - 2 * obs[3]')
    fit = {"per_step_expression": 'state["forward_vel"] - obs[5]', "aggregate": "mean"}
    wrapper = CustomRewardWrapper(env, RewardPolicy("p", "p", "Hopper-v5", [rule], base_reward_mode="replace", metadata={"fitness_spec": fit}), [])
    wrapper.reset(seed=0)
    for _ in range(5):
        _, reward, term, trunc, info = wrapper.step(env.action_space.sample())
        assert reward == pytest.approx(0.0, abs=1e-9)
        assert wrapper.term_errors["r"] == 0
    assert wrapper.fitness_step_values == [pytest.approx(0.0, abs=1e-9)] * 5
    wrapper.close()
