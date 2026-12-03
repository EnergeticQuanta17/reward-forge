"""Baseline arm planning: fitness-direct draft, joystick native command validation, skipped arms."""
from forge.baselines import (fitness_direct_draft, is_joystick_env, native_command_prompt, plan_baseline_arms,
                             validate_native_command)
from forge.models import FitnessSpec, ForgeRecord, GoalContractDraft, RewardCandidateDraft, RewardTerm


def _forge(env, **contract_kw):
    cand = RewardCandidateDraft(label="c", strategy="s", terms=[RewardTerm(name="vel", expression="state['torso_z']", weight=1.0)])
    fit = FitnessSpec(description="back", per_step_expression="-base_lin_vel[0]", aggregate="mean")
    contract = GoalContractDraft(interpretation="- Goal: back", fitness=fit, candidates=[cand], **contract_kw)
    return ForgeRecord(id="f1", goal="walk backwards at 1 m/s", environment_id=env, contract=contract)


def test_fitness_direct_is_replace_mode_with_fitness_expression():
    d = fitness_direct_draft(FitnessSpec(description="d", per_step_expression="-base_lin_vel[0]", aggregate="mean"))
    assert d.base_reward_mode == "replace" and d.terms[0].expression == "-base_lin_vel[0]" and d.terms[0].weight == 1.0


def test_fitness_direct_negates_for_minimize():
    d = fitness_direct_draft(FitnessSpec(description="d", per_step_expression="x", aggregate="mean", direction="minimize"))
    assert d.terms[0].weight == -1.0


def test_native_command_validated_against_env_range():
    env = "Playground-Go1JoystickFlatTerrain"
    assert validate_native_command(env, [-1.0, 0.0, 0.0]) == ([-1.0, 0.0, 0.0], None)
    cmd, why = validate_native_command(env, [-3.0, 0.0, 0.0])
    assert cmd is None and "outside" in why
    assert validate_native_command(env, None)[0] is None
    assert validate_native_command("Brax-Hopper", [1, 0, 0])[0] is None


def test_plan_for_joystick_env_has_targeted_arm_with_command_override():
    arms = {a["arm"]: a for a in plan_baseline_arms(
        _forge("Playground-Go1JoystickFlatTerrain", native_command=[-1.0, 0.0, 0.0], native_command_rationale="backwards"))}
    assert not arms["default_targeted"]["skipped"]
    assert arms["default_targeted"]["extra_hp"] == {"command_override": [-1.0, 0.0, 0.0]}
    assert arms["default"]["fair"] is False and arms["fitness_direct"]["fair"] is True


def test_targeted_arm_skipped_without_command_or_off_joystick():
    arms = {a["arm"]: a for a in plan_baseline_arms(_forge("Playground-Go1JoystickFlatTerrain"))}
    assert arms["default_targeted"]["skipped"] and "no native_command" in arms["default_targeted"]["reason"]
    arms = {a["arm"]: a for a in plan_baseline_arms(_forge("Brax-Hopper", native_command=[1, 0, 0]))}
    assert arms["default_targeted"]["skipped"] and not arms["fitness_direct"]["skipped"]


def test_native_command_prompt_only_for_joystick():
    assert "native_command" in native_command_prompt("Playground-Go1JoystickFlatTerrain")
    assert native_command_prompt("Hopper-v5") == "" and not is_joystick_env("Playground-Go1Handstand")


def test_default_arm_is_fair_expert_on_task_expert_envs():
    arms = {a["arm"]: a for a in plan_baseline_arms(_forge("Playground-Go1Handstand"))}
    assert arms["default"]["fair"] is True and arms["default"]["label"].startswith("Expert reward")
    arms = {a["arm"]: a for a in plan_baseline_arms(_forge("Playground-Go1JoystickFlatTerrain"))}
    assert arms["default"]["fair"] is False
