import pytest
from pydantic import ValidationError

from forge.models import (
    FitnessSpec,
    RewardTerm,
    RewardCandidateDraft,
    GoalContractDraft,
    CandidateVerdict,
    ReflectionDraft,
    HackingFlag,
    Diagnostics,
    RewardCandidate,
    ForgeRecord,
)


def test_reward_term_validation():
    # Valid term
    term = RewardTerm(
        name="upward_velocity",
        expression="1.0 * obs[0]",
        weight=1.5,
        intent="Drive forward",
    )
    assert term.name == "upward_velocity"
    assert term.weight == 1.5

    # Invalid names
    for bad_name in ["1starts_number", "UPPERCASE", "has space", "dash-name", ""]:
        with pytest.raises(ValidationError):
            RewardTerm(name=bad_name, expression="1.0", weight=1.0, intent="Test")

    # Weight out of bounds
    with pytest.raises(ValidationError):
        RewardTerm(name="valid_name", expression="1.0", weight=2000.0, intent="Test")

    with pytest.raises(ValidationError):
        RewardTerm(name="valid_name", expression="1.0", weight=-1500.0, intent="Test")


def test_candidate_draft_validation():
    term = RewardTerm(name="term_one", expression="1.0", weight=1.0, intent="Test")

    # Valid candidate
    cand = RewardCandidateDraft(
        label="Simple Balance",
        strategy="Keep centered",
        base_reward_mode="replace",
        terms=[term],
    )
    assert cand.label == "Simple Balance"

    # Too many terms (> 6)
    too_many = [
        RewardTerm(name=f"term_{i}", expression="1.0", weight=1.0, intent="Test")
        for i in range(7)
    ]
    with pytest.raises(ValidationError):
        RewardCandidateDraft(label="Too Many", strategy="Fail", terms=too_many)

    # Empty terms (< 1)
    with pytest.raises(ValidationError):
        RewardCandidateDraft(label="Empty", strategy="Fail", terms=[])


def test_goal_contract_draft():
    fitness = FitnessSpec(
        description="Duration upright",
        per_step_expression="1.0",
        aggregate="sum",
        direction="maximize",
        success_threshold=475.0,
    )
    cand = RewardCandidateDraft(
        label="Cand 1",
        strategy="Test",
        terms=[RewardTerm(name="t1", expression="obs[0]", weight=1.0, intent="Move")],
    )
    contract = GoalContractDraft(
        interpretation="Balance the pole",
        fitness=fitness,
        ambiguities=["None"],
        candidates=[cand],
    )
    assert contract.fitness.aggregate == "sum"
    assert len(contract.candidates) == 1


def test_reflection_draft():
    verdict = CandidateVerdict(candidate_id="c0", verdict="promising", reason="Good stability")
    cand = RewardCandidateDraft(
        label="Cand 2",
        strategy="Refined",
        terms=[RewardTerm(name="t1", expression="obs[0]", weight=1.0, intent="Move")],
    )
    refl = ReflectionDraft(
        analysis="Generation 0 showed promising balance gaits.",
        per_candidate=[verdict],
        next_candidates=[cand],
    )
    assert refl.per_candidate[0].verdict == "promising"
    assert len(refl.next_candidates) == 1


def test_forge_record_and_candidate():
    cand = RewardCandidate(
        id="c_1",
        forge_id="fg_1",
        generation=0,
        label="Candidate One",
        strategy="Test",
        terms=[RewardTerm(name="t1", expression="1.0", weight=1.0, intent="Keep alive")],
        status="evaluated",
        score=250.0,
    )
    assert cand.id == "c_1"
    assert cand.score == 250.0

    forge = ForgeRecord(
        id="fg_1",
        goal="Balance pole",
        environment_id="CartPole-v1",
        preset="quick",
        status="running",
        candidates=[cand],
    )
    assert forge.id == "fg_1"
    assert len(forge.candidates) == 1
