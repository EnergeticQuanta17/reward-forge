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
    fitness: Optional[FitnessSpec] = None,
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

    if fitness is not None:
        user_prompt += (
            "\n\n# Fixed Ground-Truth Fitness (already decided: do NOT change it)\n"
            f"- Description: {fitness.description}\n- Expression: {fitness.per_step_expression}\n"
            f"- Aggregate: {fitness.aggregate} ({fitness.direction})\n"
            "Copy it as the `fitness` field and write the candidates for it.\n\n" + funnel_section(fitness))

    messages = [{"role": "user", "content": user_prompt}]
    contract, usage = provider.structured(
        system=system_prompt,
        messages=messages,
        schema=GoalContractDraft,
        effort="high",
        environment_id=environment_id,
    )
    if fitness is not None:
        contract.fitness = fitness.model_copy(deep=True)   # exactly the given spec, whatever the LLM proposed
    return contract, usage


def funnel_section(fitness: FitnessSpec) -> str:
    """Prompt block listing the task's milestones (the funnel) and how to use them; empty without milestones."""
    ms = fitness.milestones or []
    if not ms:
        return ""
    steps = "\n".join(f"  {i}. `{m.name}`: {m.description}" for i, m in enumerate(ms, 1))
    xc = "".join(f"\n  - `{x.name}`: {x.description} (more than {x.max_rate:.0%} of episodes = flagged, never a finalist)"
                 for x in fitness.exploit_checks or [])
    return (
        "# The Steps Of The Task (funnel)\n"
        f"The task is a chain of steps, in order:\n{steps}\n"
        "Early candidates usually score 0 on the final test, so the FUNNEL (how many episodes got to each step, shown "
        "as `steps reached` per candidate) is the main signal: a candidate that reaches a later step is ahead even "
        "at fitness 0, and ties in fitness are broken by funnel depth. Read where each candidate's robots stop and "
        "write rewards that push the NEXT step.\n"
        "Prefer staged / gated rewards: a term that pays for a later step only once the earlier step holds, using "
        "conditional expressions (e.g. `1.0 if (state[\"a\"] <= 0.05 and state[\"b\"] >= 0.05) else 0.0`, or a "
        "closeness term multiplied by the earlier step's 0/1 condition), so that later terms cannot be earned by "
        "skipping steps. These step conditions are measurement only: they are not part of the fitness.\n"
        + (f"Shortcuts that are checked and punished (flagged candidates are dropped):{xc}\n" if xc else "")
        + "\n")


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
        "FUNNEL_SECTION": funnel_section(fitness),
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
