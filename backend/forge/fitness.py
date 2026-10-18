"""Evaluation of goal fitness specifications over episode traces."""
from typing import Any, Dict, List, Optional, Union
import numpy as np

from rewards.expression import evaluate_expression


def compute_fitness(
    spec: Union[Dict[str, Any], Any],
    episode_trace: List[Dict[str, Any]]
) -> float:
    """
    Compute aggregate fitness for an episode trace according to a fitness specification.

    Args:
        spec: FitnessSpec model instance or dict containing:
              - per_step_expression: str
              - aggregate: "mean" | "max" | "min" | "sum" | "final"
              - direction: "maximize" | "minimize" (optional)
        episode_trace: List of step contexts, each having obs, prev_obs, action,
                       info, t, original_reward.

    Returns:
        float: aggregated fitness score (finite float)
    """
    if not episode_trace:
        return 0.0

    if isinstance(spec, dict):
        expr = spec.get("per_step_expression", "original_reward")
        aggregate = spec.get("aggregate", "mean")
    else:
        expr = getattr(spec, "per_step_expression", "original_reward")
        aggregate = getattr(spec, "aggregate", "mean")

    step_values = []
    for step in episode_trace:
        val = evaluate_expression(expr, step)
        step_values.append(float(val))

    if not step_values:
        return 0.0

    if aggregate == "mean":
        result = float(np.mean(step_values))
    elif aggregate == "max":
        result = float(np.max(step_values))
    elif aggregate == "min":
        result = float(np.min(step_values))
    elif aggregate == "sum":
        result = float(np.sum(step_values))
    elif aggregate == "final":
        result = float(step_values[-1])
    else:
        result = float(np.mean(step_values))

    if not np.isfinite(result):
        raise ValueError("Fitness evaluation produced non-finite result")

    return result
