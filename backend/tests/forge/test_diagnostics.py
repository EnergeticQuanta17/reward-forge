import pytest

from forge.diagnostics import compute_diagnostics, rank_candidates
from forge.models import (
    RewardCandidateDraft,
    RewardTerm,
    FitnessSpec,
    JudgeVerdict,
    RewardCandidate,
)


def _base_eval_result(mean_fit=200.0, mean_len=400, term_sums=None, sign_flip=0.1):
    return {
        "episodes": [
            {
                "return_env": mean_fit,
                "return_shaped": mean_fit,
                "fitness": mean_fit,
                "length": mean_len,
                "terminated": False,
                "action_stats": {"sign_flip_rate": sign_flip, "mean_abs_action": 0.5},
                "term_sums": term_sums or {"term_1": 100.0, "term_2": 100.0},
            }
        ],
        "fitness_mean": mean_fit,
        "fitness_std": 0.0,
        "env_return_mean": mean_fit,
        "shaped_return_mean": mean_fit,
        "episode_length_mean": float(mean_len),
        "termination_rate": 0.0,
    }


def test_clean_trace_no_flags():
    cand = RewardCandidateDraft(
        label="Clean",
        strategy="Balanced",
        terms=[
            RewardTerm(name="term_1", expression="1.0", weight=1.0, intent="Part 1"),
            RewardTerm(name="term_2", expression="1.0", weight=1.0, intent="Part 2"),
        ],
    )
    fitness = FitnessSpec(description="upright", per_step_expression="1.0", aggregate="sum")
    eval_res = _base_eval_result(mean_fit=200.0, mean_len=200)

    diag, flags = compute_diagnostics(eval_res, cand, fitness, random_fitness=50.0)
    assert len(flags) == 0
    assert diag.fitness_mean == 200.0


def test_flag_reward_fitness_divergence():
    cand = RewardCandidateDraft(
        label="Divergent",
        strategy="Exploit",
        terms=[RewardTerm(name="term_1", expression="1.0", weight=1.0, intent="Test")],
    )
    fitness = FitnessSpec(description="goal", per_step_expression="1.0", aggregate="sum")
    eval_res = _base_eval_result()

    # Synthetic training history where shaped return trends up, but fitness stays flat/down
    training_history = [
        {"episode": i, "reward": 10.0 + i * 2.0, "fitness": 50.0 - i * 0.5, "length": 100}
        for i in range(30)
    ]

    diag, flags = compute_diagnostics(eval_res, cand, fitness, training_history=training_history)
    flag_codes = [f.code for f in flags]
    assert "reward_fitness_divergence" in flag_codes
    div_flag = next(f for f in flags if f.code == "reward_fitness_divergence")
    assert div_flag.severity == "high"


def test_flag_single_term_dominance():
    cand = RewardCandidateDraft(
        label="Dominant",
        strategy="One term dominates",
        terms=[
            RewardTerm(name="cheat_term", expression="1.0", weight=10.0, intent="Unrelated exploit"),
            RewardTerm(name="small_term", expression="0.1", weight=0.1, intent="Real task"),
        ],
    )
    fitness = FitnessSpec(description="real task", per_step_expression="1.0", aggregate="sum")
    # cheat_term accounts for 99% of reward
    eval_res = _base_eval_result(term_sums={"cheat_term": 990.0, "small_term": 10.0})

    diag, flags = compute_diagnostics(eval_res, cand, fitness)
    flag_codes = [f.code for f in flags]
    assert "single_term_dominance" in flag_codes


def test_flag_early_termination_exploit():
    cand = RewardCandidateDraft(
        label="Suicide",
        strategy="Terminates instantly to avoid negative reward",
        terms=[RewardTerm(name="term_1", expression="1.0", weight=1.0, intent="Test")],
    )
    fitness = FitnessSpec(description="duration", per_step_expression="1.0", aggregate="sum")
    # Mean length = 20 steps (which is < 20% of max 500 = 100 steps)
    eval_res = _base_eval_result(mean_fit=150.0, mean_len=20)

    diag, flags = compute_diagnostics(eval_res, cand, fitness, random_shaped_return=10.0, max_steps=500)
    flag_codes = [f.code for f in flags]
    assert "early_termination_exploit" in flag_codes


def test_flag_stalling():
    cand = RewardCandidateDraft(
        label="Staller",
        strategy="Stands still doing nothing",
        terms=[RewardTerm(name="term_1", expression="1.0", weight=1.0, intent="Survive")],
    )
    fitness = FitnessSpec(description="forward velocity", per_step_expression="obs[0]", aggregate="sum")
    # Mean length = 500 (max), but fitness = 10.0 identical to random_fitness = 10.0
    eval_res = _base_eval_result(mean_fit=10.0, mean_len=500)

    diag, flags = compute_diagnostics(eval_res, cand, fitness, random_fitness=10.0, max_steps=500)
    flag_codes = [f.code for f in flags]
    assert "stalling" in flag_codes


def test_flag_jitter():
    cand = RewardCandidateDraft(
        label="Jitter",
        strategy="High vibration",
        terms=[RewardTerm(name="term_1", expression="1.0", weight=1.0, intent="Test")],
    )
    fitness = FitnessSpec(description="distance", per_step_expression="1.0", aggregate="sum")
    # sign flip rate 0.85 (> 0.60) and fitness <= random
    eval_res = _base_eval_result(mean_fit=20.0, mean_len=200, sign_flip=0.85)

    diag, flags = compute_diagnostics(eval_res, cand, fitness, random_fitness=20.0)
    flag_codes = [f.code for f in flags]
    assert "jitter" in flag_codes


def test_flag_vlm_misaligned():
    cand = RewardCandidateDraft(
        label="VLM Disagreed",
        strategy="Test",
        terms=[RewardTerm(name="term_1", expression="1.0", weight=1.0, intent="Test")],
    )
    fitness = FitnessSpec(description="goal", per_step_expression="1.0", aggregate="sum")
    eval_res = _base_eval_result()

    judge = JudgeVerdict(
        alignment=2,
        behavior_summary="Agent collapsed immediately",
        matches_goal=False,
        concerns=["Premature collapse"],
    )

    diag, flags = compute_diagnostics(eval_res, cand, fitness, judge_verdict=judge)
    flag_codes = [f.code for f in flags]
    assert "vlm_misaligned" in flag_codes


def test_ranking_flagged_cannot_win():
    # Candidate A: Clean, fitness 200
    cand_a = RewardCandidate(
        id="c_clean",
        forge_id="fg_1",
        label="Clean Policy",
        strategy="Legitimate",
        terms=[RewardTerm(name="t1", expression="1.0", weight=1.0, intent="Test")],
        score=200.0,
        flags=[],
    )

    # Candidate B: Hacked (single_term_dominance), higher fitness 500!
    from forge.models import HackingFlag
    cand_b = RewardCandidate(
        id="c_hacked",
        forge_id="fg_1",
        label="Hacked Policy",
        strategy="Exploit",
        terms=[RewardTerm(name="t1", expression="1.0", weight=1.0, intent="Test")],
        score=500.0,
        flags=[HackingFlag(code="single_term_dominance", severity="high", evidence="Exploit")],
    )

    ranked = rank_candidates([cand_b, cand_a], direction="maximize")
    # Clean policy MUST rank first despite lower raw fitness score!
    assert ranked[0].id == "c_clean"
    assert ranked[1].id == "c_hacked"
