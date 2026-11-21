"""Regression: Discrete-action envs must expose action[0] to reward terms in the dry run."""
from forge.models import RewardCandidateDraft, RewardTerm
from forge.validator import validate_candidate_dry_run


def test_discrete_action_indexable_in_dry_run():
    cand = RewardCandidateDraft(
        label="fuel",
        strategy="penalise engine firing",
        terms=[RewardTerm(name="fuel", expression="-(1 if action[0] != 0 else 0)", weight=0.03)],
    )
    errors, _warnings, _fit = validate_candidate_dry_run(cand, "CartPole-v1", None)
    assert errors == []
