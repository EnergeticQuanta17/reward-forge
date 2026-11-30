import json
import logging
from typing import List, Tuple, Dict, Any, Optional

from .llm import LLMProvider, get_llm_provider
from .models import (
    GoalContractDraft,
    ReflectionDraft,
    RewardCandidateDraft,
    FitnessSpec,
    Usage,
)
from .prompts import render_system_prompt, render_prompt
from .config import SEARCH_TIMESTEPS, FORGE_EVAL_MAX_STEPS
from .baselines import native_command_prompt

logger = logging.getLogger(__name__)


def draft_contract(
    goal: str,
    environment_id: str,
    candidate_count: int = 3,
    provider: Optional[LLMProvider] = None,
) -> Tuple[GoalContractDraft, Usage]:
    """Frame the user goal into a concrete contract draft with fitness and gen-0 candidates."""
    if provider is None:
        provider = get_llm_provider()

    system_prompt = render_system_prompt(environment_id)
    user_prompt = render_prompt("contract", {
        "GOAL": goal,
        "ENVIRONMENT_ID": environment_id,
        "CANDIDATE_COUNT": candidate_count,
        "DEFAULT_TIMESTEPS": SEARCH_TIMESTEPS.get(environment_id, 30_000),
        "EVAL_STEPS": FORGE_EVAL_MAX_STEPS,
        "NATIVE_COMMAND_SECTION": native_command_prompt(environment_id),
    })

    messages = [{"role": "user", "content": user_prompt}]
    return provider.structured(
        system=system_prompt,
        messages=messages,
        schema=GoalContractDraft,
        effort="high",
        environment_id=environment_id,
    )


def reflect_and_propose(
    goal: str,
    environment_id: str,
    fitness: FitnessSpec,
    generation: int,
    candidates_summary: str,
    candidate_count: int = 3,
    provider: Optional[LLMProvider] = None,
) -> Tuple[ReflectionDraft, Usage]:
    """Reflect on completed candidate evaluations and propose the next generation."""
    if provider is None:
        provider = get_llm_provider()

    system_prompt = render_system_prompt(environment_id)
    user_prompt = render_prompt("reflect", {
        "GOAL": goal,
        "ENVIRONMENT_ID": environment_id,
        "FITNESS_DESCRIPTION": fitness.description,
        "FITNESS_EXPRESSION": fitness.per_step_expression,
        "FITNESS_AGGREGATE": fitness.aggregate,
        "GENERATION": generation,
        "NEXT_GENERATION": generation + 1,
        "CANDIDATES_SUMMARY": candidates_summary,
        "CANDIDATE_COUNT": candidate_count,
    })

    messages = [{"role": "user", "content": user_prompt}]
    return provider.structured(
        system=system_prompt,
        messages=messages,
        schema=ReflectionDraft,
        effort="high",
        environment_id=environment_id,
    )


def repair(
    candidate: RewardCandidateDraft,
    errors: List[str],
    environment_id: str,
    provider: Optional[LLMProvider] = None,
) -> Tuple[RewardCandidateDraft, Usage]:
    """Repair an invalid candidate based on static checking or dry-run validation errors."""
    if provider is None:
        provider = get_llm_provider()

    system_prompt = render_system_prompt(environment_id)
    user_prompt = render_prompt("repair", {
        "CANDIDATE_JSON": json.dumps(candidate.model_dump(), indent=2),
        "ERRORS": "\n".join(f"- {e}" for e in errors),
        "ENVIRONMENT_ID": environment_id,
    })

    messages = [{"role": "user", "content": user_prompt}]
    return provider.structured(
        system=system_prompt,
        messages=messages,
        schema=RewardCandidateDraft,
        effort="medium",
        environment_id=environment_id,
    )
