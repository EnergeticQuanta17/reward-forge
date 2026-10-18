import numpy as np
import pytest

from forge.fitness import compute_fitness
from forge.models import FitnessSpec


def test_fitness_aggregates():
    trace = [
        {"obs": np.array([1.0, 0.0]), "prev_obs": np.array([0.0, 0.0]), "action": np.array([0]), "original_reward": 1.0, "info": {"speed": 2.0}, "t": 1.0},
        {"obs": np.array([4.0, 0.0]), "prev_obs": np.array([1.0, 0.0]), "action": np.array([0]), "original_reward": 2.0, "info": {"speed": 6.0}, "t": 2.0},
        {"obs": np.array([7.0, 0.0]), "prev_obs": np.array([4.0, 0.0]), "action": np.array([0]), "original_reward": 3.0, "info": {"speed": 4.0}, "t": 3.0},
    ]

    # Mean aggregate
    spec_mean = FitnessSpec(description="mean", per_step_expression="obs[0]", aggregate="mean")
    assert pytest.approx(compute_fitness(spec_mean, trace), 0.01) == 4.0  # (1+4+7)/3

    # Max aggregate
    spec_max = FitnessSpec(description="max", per_step_expression="obs[0]", aggregate="max")
    assert compute_fitness(spec_max, trace) == 7.0

    # Min aggregate
    spec_min = FitnessSpec(description="min", per_step_expression="obs[0]", aggregate="min")
    assert compute_fitness(spec_min, trace) == 1.0

    # Sum aggregate
    spec_sum = FitnessSpec(description="sum", per_step_expression="obs[0]", aggregate="sum")
    assert compute_fitness(spec_sum, trace) == 12.0

    # Final aggregate
    spec_final = FitnessSpec(description="final", per_step_expression="obs[0]", aggregate="final")
    assert compute_fitness(spec_final, trace) == 7.0

    # Info variable access in fitness
    spec_info = FitnessSpec(description="info max", per_step_expression="info['speed']", aggregate="max")
    assert compute_fitness(spec_info, trace) == 6.0


def test_fitness_empty_trace():
    spec = FitnessSpec(description="test", per_step_expression="1.0", aggregate="sum")
    assert compute_fitness(spec, []) == 0.0
