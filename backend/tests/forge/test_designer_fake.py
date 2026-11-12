import pytest

from forge.designer import draft_contract, reflect_and_propose, repair
from forge.llm import FakeProvider
from forge.models import GoalContractDraft, ReflectionDraft, RewardCandidateDraft, RewardTerm, FitnessSpec
from forge.validator import validate_candidate_static


@pytest.mark.parametrize("env_id", ["CartPole-v1", "LunarLander-v3", "Hopper-v5", "HalfCheetah-v5"])
def test_fake_provider_contract_and_static_validity(env_id):
    provider = FakeProvider()
    contract, usage = draft_contract(
        goal=f"Test goal for {env_id}",
        environment_id=env_id,
        candidate_count=3,
        provider=provider,
    )

    assert isinstance(contract, GoalContractDraft)
    assert len(contract.candidates) >= 1
    assert contract.fitness.description

    # Validate that legitimate candidates pass static validation
    # (The last candidate in fixtures might be a deliberate hacking candidate, but its syntax is valid!)
    for cand in contract.candidates:
        errs = validate_candidate_static(cand, env_id)
        assert errs == [], f"Static validation failed for {env_id} candidate {cand.label}: {errs}"


def test_fake_provider_reflection():
    provider = FakeProvider()
    fitness = FitnessSpec(description="upright", per_step_expression="1.0", aggregate="sum")
    reflection, usage = reflect_and_propose(
        goal="Balance pole",
        environment_id="CartPole-v1",
        fitness=fitness,
        generation=0,
        candidates_summary="Summary of gen 0",
        candidate_count=2,
        provider=provider,
    )

    assert isinstance(reflection, ReflectionDraft)
    assert len(reflection.per_candidate) > 0
    assert len(reflection.next_candidates) > 0


def test_fake_provider_reflection_binds_real_candidate_ids():
    provider = FakeProvider()
    fitness = FitnessSpec(description="upright", per_step_expression="1.0", aggregate="sum")
    summary = (
        "- Candidate 'A' (id: forge_abc123_c_g0_0): fitness_mean=10\n"
        "- Candidate 'B' (id: forge_abc123_c_g0_1): fitness_mean=12\n"
        "- Candidate 'C' (id: forge_abc123_c_g0_2): fitness_mean=8"
    )
    reflection, usage = reflect_and_propose(
        goal="Balance pole",
        environment_id="CartPole-v1",
        fitness=fitness,
        generation=0,
        candidates_summary=summary,
        candidate_count=2,
        provider=provider,
    )
    ids = {v.candidate_id for v in reflection.per_candidate}
    assert ids and ids <= {"forge_abc123_c_g0_0", "forge_abc123_c_g0_1", "forge_abc123_c_g0_2"}
    for c in reflection.next_candidates:
        assert c.parent_candidate_id is None or c.parent_candidate_id.startswith("forge_abc123_c_g0_")
    assert usage.total_tokens == 0 and usage.cost_usd == 0.0


def test_repair_flow():
    provider = FakeProvider()
    broken_cand = RewardCandidateDraft(
        label="Broken",
        strategy="Test repair",
        terms=[RewardTerm(name="broken_term", expression="obs[99]", weight=1.0, intent="Test")],
    )

    fixed, usage = repair(
        candidate=broken_cand,
        errors=["Term 'broken_term': obs[99] out of bounds for CartPole-v1 (size 4)"],
        environment_id="CartPole-v1",
        provider=provider,
    )
    assert isinstance(fixed, RewardCandidateDraft)
    assert len(fixed.terms) > 0
