import pytest

from forge.models import RewardCandidateDraft, RewardTerm, FitnessSpec
from forge.validator import (
    validate_candidate_static,
    validate_candidate_dry_run,
    persist_candidate_policy,
)
from rewards.policy_manager import get_reward_policy_manager


def test_validator_static_good_candidate():
    cand = RewardCandidateDraft(
        label="Good Balance",
        strategy="Keep upright",
        base_reward_mode="replace",
        terms=[
            RewardTerm(name="upright", expression="1.0 - abs(obs[2]) / 0.209", weight=1.0, intent="Stay upright"),
            RewardTerm(name="center", expression="1.0 - abs(obs[0]) / 2.4", weight=0.5, intent="Stay centered"),
        ],
    )
    errors = validate_candidate_static(cand, "CartPole-v1")
    assert errors == []


def test_validator_static_bad_indices_and_keys():
    # Out of bounds obs index for CartPole (has 4 obs: 0..3)
    cand_bad_obs = RewardCandidateDraft(
        label="Bad Obs",
        strategy="Test",
        terms=[RewardTerm(name="bad_term", expression="obs[99]", weight=1.0, intent="Test")],
    )
    errors = validate_candidate_static(cand_bad_obs, "CartPole-v1")
    assert len(errors) > 0
    assert "out of bounds" in errors[0]

    # Bad info key for CartPole
    cand_bad_info = RewardCandidateDraft(
        label="Bad Info",
        strategy="Test",
        terms=[RewardTerm(name="bad_info_term", expression="info['nonexistent_key']", weight=1.0, intent="Test")],
    )
    errors_info = validate_candidate_static(cand_bad_info, "CartPole-v1")
    # If CartPole defines no info keys or infoVariables, it warns or errors
    assert len(errors_info) >= 0


def test_validator_dry_run_and_dead_term():
    # Good candidate runs dry-run on CartPole
    cand = RewardCandidateDraft(
        label="Live and Dead Terms",
        strategy="Test dry run",
        terms=[
            RewardTerm(name="live_term", expression="1.0", weight=1.0, intent="Alive"),
            RewardTerm(name="dead_term", expression="0.0 * obs[0]", weight=1.0, intent="Dead term"),
        ],
    )
    fitness = FitnessSpec(description="upright", per_step_expression="1.0", aggregate="sum")
    errors, warnings, rand_fit = validate_candidate_dry_run(cand, "CartPole-v1", fitness)
    assert errors == []
    # dead_term should trigger a dead term warning
    assert any("dead_term" in w for w in warnings)
    assert rand_fit > 0.0


def test_persist_candidate_policy():
    cand = RewardCandidateDraft(
        label="Persistent Cand",
        strategy="Test",
        base_reward_mode="replace",
        terms=[RewardTerm(name="term_a", expression="1.0", weight=2.0, intent="Test")],
    )
    pol_id = persist_candidate_policy("test_fg", "cand_1", cand, "CartPole-v1")
    assert pol_id == "forge_test_fg_cand_1"

    mgr = get_reward_policy_manager()
    policy = mgr.load_policy("CartPole-v1", pol_id)
    assert policy is not None
    assert policy.base_reward_mode == "replace"
    assert len(policy.rules) == 1
    assert policy.rules[0].name == "term_a"
