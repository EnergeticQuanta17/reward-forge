"""The contract may set a goal-specific PPO budget; the orchestrator must honour it."""
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from forge.config import SEARCH_TIMESTEPS, VALIDATION_TIMESTEPS
from forge.models import FitnessSpec, GoalContractDraft, RewardCandidateDraft, RewardTerm
from forge.orchestrator import search_timesteps_for, validation_timesteps_for


def _contract(**kw):
    return GoalContractDraft(
        interpretation="- Goal: flip",
        fitness=FitnessSpec(description="flips", per_step_expression="obs[0]", aggregate="final"),
        candidates=[RewardCandidateDraft(label="a", strategy="s", terms=[RewardTerm(name="aa", expression="obs[0]", weight=1.0)])],
        **kw,
    )


def test_default_budget_when_unset():
    forge = SimpleNamespace(environment_id="HalfCheetah-v5", contract=_contract())
    assert search_timesteps_for(forge) == SEARCH_TIMESTEPS["HalfCheetah-v5"]
    assert validation_timesteps_for(forge) == VALIDATION_TIMESTEPS["HalfCheetah-v5"]


def test_custom_budget_scales_validation():
    forge = SimpleNamespace(environment_id="Hopper-v5", contract=_contract(training_timesteps=100_000))
    assert search_timesteps_for(forge) == 100_000
    ratio = VALIDATION_TIMESTEPS["Hopper-v5"] / SEARCH_TIMESTEPS["Hopper-v5"]
    assert validation_timesteps_for(forge) == int(100_000 * ratio)


def test_budget_bounds():
    with pytest.raises(ValidationError):
        _contract(training_timesteps=1_000)
    with pytest.raises(ValidationError):
        _contract(training_timesteps=10_000_000)


def test_operator_gpu_budget_beats_contract(monkeypatch):
    """FORGE_GPU_SEARCH_TIMESTEPS wins over the LLM's training_timesteps on GPU envs (forge 239 ran at 1M, not 50M)."""
    import forge.config as cfg
    env = "Playground-Go1Handstand"
    monkeypatch.setattr(cfg, "GPU_SEARCH_TIMESTEPS_OPERATOR_SET", True)
    monkeypatch.setitem(SEARCH_TIMESTEPS, env, 50_000_000)
    monkeypatch.setitem(VALIDATION_TIMESTEPS, env, 100_000_000)
    forge = SimpleNamespace(environment_id=env, contract=_contract(training_timesteps=1_000_000))
    assert search_timesteps_for(forge) == 50_000_000
    assert validation_timesteps_for(forge) == 100_000_000
    monkeypatch.setattr(cfg, "GPU_SEARCH_TIMESTEPS_OPERATOR_SET", False)
    assert search_timesteps_for(forge) == 1_000_000
