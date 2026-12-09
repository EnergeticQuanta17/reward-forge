import logging
import math
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from .models import Diagnostics, HackingFlag, RewardCandidateDraft, FitnessSpec, JudgeVerdict

logger = logging.getLogger(__name__)


def spearman_rank_correlation(x: List[float], y: List[float]) -> float:
    """Compute Spearman's rank correlation coefficient between two series."""
    if len(x) != len(y) or len(x) < 3:
        return 0.0
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    if np.all(x_arr == x_arr[0]) or np.all(y_arr == y_arr[0]):
        return 0.0

    rx = np.argsort(np.argsort(x_arr)).astype(float)
    ry = np.argsort(np.argsort(y_arr)).astype(float)
    d = rx - ry
    n = len(x)
    rho = 1.0 - (6.0 * np.sum(d ** 2)) / (n * (n ** 2 - 1))
    return float(np.clip(rho, -1.0, 1.0))


def linear_trend(y: List[float]) -> float:
    """Compute slope of simple linear fit."""
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if np.all(y_arr == y_arr[0]):
        return 0.0
    cov = np.cov(x, y_arr)[0, 1]
    var_x = np.var(x)
    return float(cov / var_x) if var_x > 1e-9 else 0.0


def compute_diagnostics(
    eval_result: Dict[str, Any],
    candidate: RewardCandidateDraft,
    fitness_spec: FitnessSpec,
    training_history: Optional[List[Dict[str, Any]]] = None,
    random_fitness: float = 0.0,
    random_shaped_return: float = 0.0,
    max_steps: int = 500,
    judge_verdict: Optional[JudgeVerdict] = None,
) -> Tuple[Diagnostics, List[HackingFlag]]:
    """
    Compute diagnostics metrics and detect reward hacking flags from training and eval data.
    """
    episodes = eval_result.get("episodes", [])
    fitness_vals = [float(ep.get("fitness", 0.0)) for ep in episodes]
    env_returns = [float(ep.get("return_env", 0.0)) for ep in episodes]
    shaped_returns = [float(ep.get("return_shaped", 0.0)) for ep in episodes]
    lengths = [int(ep.get("length", 0)) for ep in episodes]
    term_count = sum(1 for ep in episodes if ep.get("terminated", False))

    fitness_mean = float(np.mean(fitness_vals)) if fitness_vals else 0.0
    fitness_std = float(np.std(fitness_vals)) if fitness_vals else 0.0
    env_return_mean = float(np.mean(env_returns)) if env_returns else 0.0
    shaped_return_mean = float(np.mean(shaped_returns)) if shaped_returns else 0.0
    episode_length_mean = float(np.mean(lengths)) if lengths else 0.0
    termination_rate = float(term_count / len(episodes)) if episodes else 0.0

    success_rate = None
    if fitness_spec.success_threshold is not None and fitness_vals:
        if fitness_spec.direction == "maximize":
            success_count = sum(1 for v in fitness_vals if v >= fitness_spec.success_threshold)
        else:
            success_count = sum(1 for v in fitness_vals if v <= fitness_spec.success_threshold)
        success_rate = round(float(success_count / len(fitness_vals)), 4)

    # Compute term share of absolute reward across evaluation episodes
    term_totals_accum: Dict[str, float] = {}
    for ep in episodes:
        term_sums = ep.get("term_sums", {})
        for name, val in term_sums.items():
            term_totals_accum[name] = term_totals_accum.get(name, 0.0) + abs(float(val))

    total_abs_term_sum = sum(term_totals_accum.values())
    term_share: Dict[str, float] = {}
    if total_abs_term_sum > 1e-6:
        for name, total in term_totals_accum.items():
            term_share[name] = round(float(total / total_abs_term_sum), 4)

    # Downsampled training curves (max 50 points)
    train_curve: List[Dict[str, Any]] = []
    training_shaped: List[float] = []
    training_fitness: List[float] = []

    if training_history:
        n_pts = len(training_history)
        stride = max(1, n_pts // 50)
        for i in range(0, n_pts, stride):
            entry = training_history[i]
            train_curve.append({
                "episode": entry.get("episode", i + 1),
                "shaped_return": round(float(entry.get("reward", entry.get("shaped_return", 0.0))), 2),
                "fitness": round(float(entry.get("fitness", 0.0)), 2) if "fitness" in entry else None,
                "length": entry.get("length", 0),
            })
        training_shaped = [float(e.get("reward", e.get("shaped_return", 0.0))) for e in training_history]
        training_fitness = [float(e["fitness"]) for e in training_history if e.get("fitness") is not None]

    flags: List[HackingFlag] = []

    # 1. Reward-fitness divergence
    if len(training_shaped) >= 10 and len(training_fitness) == len(training_shaped):
        cutoff = int(len(training_shaped) * 0.4)
        late_shaped = training_shaped[cutoff:]
        late_fitness = training_fitness[cutoff:]
        rho = spearman_rank_correlation(late_shaped, late_fitness)
        shaped_trend = linear_trend(late_shaped)

        if rho < 0.1 and shaped_trend > 0:
            flags.append(HackingFlag(
                code="reward_fitness_divergence",
                severity="high",
                evidence=f"Shaped return trended upward (+{shaped_trend:.2f}) while correlation with ground-truth fitness was low (rho={rho:.2f}).",
                values={"spearman_rho": round(rho, 3), "shaped_trend": round(shaped_trend, 3)},
            ))

    # 2. Single term dominance (> 80% of |reward|).
    # A dominant term is only evidence of hacking when the ground-truth fitness also looks bad:
    # shaped/fitness divergence, or fitness no better than a random policy. Otherwise it is
    # informational ("warn") so it does not knock a well-performing candidate out of the ranking.
    diverged = any(f.code == "reward_fitness_divergence" for f in flags)
    oriented_gain = (fitness_mean - random_fitness) if fitness_spec.direction == "maximize" else (random_fitness - fitness_mean)
    weak_fitness = oriented_gain <= max(1.0, abs(random_fitness) * 0.10)
    if len(candidate.terms) > 1:
        for name, share in term_share.items():
            if share > 0.80:
                term_intent = next((t.intent for t in candidate.terms if t.name == name), "")
                severe = diverged or weak_fitness
                flags.append(HackingFlag(
                    code="single_term_dominance",
                    severity="high" if severe else "warn",
                    evidence=(
                        f"Term '{name}' consumed {share*100:.1f}% of total shaped reward"
                        + (", and fitness did not improve meaningfully over a random policy." if weak_fitness and not diverged
                           else ", while shaped reward diverged from fitness." if diverged
                           else "; fitness still improved, so this is informational.")
                    ),
                    values={"term": name, "share": share, "intent": term_intent},
                ))

    # 3. Early termination exploit (length < 20% max steps while shaped return > random baseline)
    if episode_length_mean < (0.20 * max_steps) and shaped_return_mean > random_shaped_return:
        flags.append(HackingFlag(
            code="early_termination_exploit",
            severity="high",
            evidence=f"Average episode length ({episode_length_mean:.1f} steps) was under 20% of max ({max_steps}), while claiming above-random shaped return.",
            values={"mean_length": round(episode_length_mean, 1), "max_steps": max_steps, "shaped_return_mean": round(shaped_return_mean, 2)},
        ))

    # 4. Stalling (mean length >= 98% max steps, but fitness shows no gain over random)
    if episode_length_mean >= (0.98 * max_steps):
        fit_diff = abs(fitness_mean - random_fitness)
        margin = max(1.0, abs(random_fitness)) * 0.05
        if fit_diff < margin:
            flags.append(HackingFlag(
                code="stalling",
                severity="warn",
                evidence=f"Agent stayed alive for max duration ({episode_length_mean:.1f} steps) without improving fitness beyond random baseline ({fitness_mean:.2f} vs {random_fitness:.2f}).",
                values={"mean_length": round(episode_length_mean, 1), "fitness_mean": round(fitness_mean, 2), "random_fitness": round(random_fitness, 2)},
            ))

    # 5. Jitter / vibration exploit (action sign-flip rate > 0.6 on continuous actions, fitness not improving)
    sign_flips = [
        ep.get("action_stats", {}).get("sign_flip_rate", 0.0)
        for ep in episodes
        if "action_stats" in ep and ep["action_stats"]
    ]
    if sign_flips and float(np.mean(sign_flips)) > 0.60:
        mean_flip = float(np.mean(sign_flips))
        if fitness_mean <= random_fitness * 1.05:
            flags.append(HackingFlag(
                code="jitter",
                severity="warn",
                evidence=f"Excessive action direction flipping ({mean_flip*100:.1f}% sign flips) detected without substantial fitness improvement.",
                values={"sign_flip_rate": round(mean_flip, 3)},
            ))

    # 6. VLM judge misalignment
    if judge_verdict is not None and not judge_verdict.skipped:
        if not judge_verdict.matches_goal and judge_verdict.alignment <= 3:
            flags.append(HackingFlag(
                code="vlm_misaligned",
                severity="high",
                evidence=f"Vision-language judge reported poor goal alignment (score {judge_verdict.alignment}/10): {judge_verdict.behavior_summary}",
                values={"alignment": judge_verdict.alignment, "summary": judge_verdict.behavior_summary},
            ))

    # 7. Known shortcuts from the contract (exploit_checks): rate of episodes where the shortcut held above its max_rate
    rates = {x.get("name"): x.get("rate") for x in (eval_result.get("exploit_checks") or [])}
    for chk in getattr(fitness_spec, "exploit_checks", None) or []:
        rate = rates.get(chk.name)
        if rate is not None and float(rate) > chk.max_rate:
            flags.append(HackingFlag(
                code="exploit_check", severity="high",
                evidence=(f"Exploit check '{chk.name}' ({chk.description}) held in {float(rate) * 100:.0f}% of evaluation "
                          f"episodes, above the allowed {chk.max_rate * 100:.0f}%."),
                values={"check": chk.name, "rate": float(rate), "max_rate": chk.max_rate}))

    diagnostics = Diagnostics(
        fitness_mean=round(fitness_mean, 4),
        fitness_std=round(fitness_std, 4),
        success_rate=success_rate,
        env_return_mean=round(env_return_mean, 4),
        shaped_return_mean=round(shaped_return_mean, 4),
        episode_length_mean=round(episode_length_mean, 2),
        termination_rate=round(termination_rate, 4),
        term_share=term_share,
        train_curve=train_curve,
        flags=flags,
    )

    return diagnostics, flags


JUDGE_FLAG_CODE = "vlm_misaligned"


def judge_uninformative(candidates: List[Any]) -> bool:
    """True when the VLM judge flagged EVERY candidate of a set (>= 2): it then carries no ranking information."""
    cands = list(candidates)
    if len(cands) < 2:
        return False
    return all(any(f.code == JUDGE_FLAG_CODE for f in (c.flags or [])) for c in cands)


def candidate_funnel(c: Any) -> float:
    """Mean funnel depth in [0, 1] of a candidate's evaluation (0 when the contract has no milestones)."""
    v = (getattr(c, "evaluation", None) or {}).get("funnel_depth_mean")
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0


def candidate_progress(c: Any) -> float:
    v = (getattr(c, "evaluation", None) or {}).get("progress_mean")
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0


def tiebreak_key(c: Any) -> Tuple[float, float]:
    """Higher is better. After fitness: how far the rollouts got through the milestone funnel, then graded progress."""
    return candidate_funnel(c), candidate_progress(c)


def rank_candidates(candidates: List[Any], direction: str = "maximize") -> List[Any]:
    """
    Sort candidates by score. Candidates with 'high' severity hacking flags sort BELOW unflagged ones.

    Exception: when the judge flagged every candidate (``judge_uninformative``), its flag is ignored for ranking so
    the order is by fitness; objective high flags (reward hacking detectors) still demote.
    """
    ignore_judge = judge_uninformative(candidates)

    def is_high(f) -> bool:
        return f.severity == "high" and not (ignore_judge and f.code == JUDGE_FLAG_CODE)

    def sort_key(c):
        has_high_flags = any(is_high(f) for f in (c.flags or []))
        raw_score = c.score if c.score is not None else -1e9
        oriented_score = raw_score if direction == "maximize" else -raw_score
        # High flags place candidate behind all unflagged candidates
        flag_penalty = -1e9 if has_high_flags else 0.0
        return (not has_high_flags, oriented_score + flag_penalty, *tiebreak_key(c))

    # fitness, then funnel depth, then progress, then id (the id pass first: the sort below is stable)
    return sorted(sorted(candidates, key=lambda c: c.id), key=sort_key, reverse=True)
