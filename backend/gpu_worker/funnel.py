"""Milestone funnel and exploit-check statistics from per-episode term sums (pure Python: no JAX import).

Milestones and exploit checks ride in the fitness rollout as extra reward terms with a tiny weight (like the graded
progress), so ``term_sum > 0`` means the 0/1 expression held at some step of the episode (steps after a termination
are masked out by the evaluator) and ``term_sum / weight / horizon`` is the fraction of the horizon it held.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

FUNNEL_WEIGHT = 1e-9   # too small to move the fitness value (same trick as PROGRESS_WEIGHT)
_EPS = FUNNEL_WEIGHT * 0.5   # "reached" = at least half a step's worth of weight, robust to float32 noise


def milestone_terms(milestones: Sequence[Dict[str, Any]], exploit_checks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reward-term specs for the extra rollout terms (``ms_<name>`` / ``xc_<name>``)."""
    return ([{"name": f"ms_{m['name']}", "expression": m["expression"], "weight": FUNNEL_WEIGHT} for m in milestones or []]
            + [{"name": f"xc_{x['name']}", "expression": x["expression"], "weight": FUNNEL_WEIGHT}
               for x in exploit_checks or []])


def _col(term_sums: Dict[str, Any], key: str, n: int) -> List[float]:
    v = term_sums.get(key)
    return [float(x) for x in v] if v is not None else [0.0] * n


def funnel_stats(term_sums: Dict[str, Any], milestones: Sequence[Dict[str, Any]], horizon: int,
                 n_episodes: int) -> Dict[str, Any]:
    """``{"milestones": [{name, description, reached_rate, time_fraction}], "funnel_depth_mean": float}``.

    ``funnel_depth_mean`` = mean over episodes of (number of LEADING consecutive milestones reached) / len(milestones):
    reaching step 3 without step 2 does not count as depth 3.
    """
    ms = list(milestones or [])
    if not ms or n_episodes <= 0:
        return {"milestones": [], "funnel_depth_mean": None}
    cols = [_col(term_sums, f"ms_{m['name']}", n_episodes) for m in ms]
    reached = [[c[i] > _EPS for c in cols] for i in range(n_episodes)]
    depth = []
    for row in reached:
        d = 0
        for r in row:
            if not r:
                break
            d += 1
        depth.append(d)
    out = []
    for j, m in enumerate(ms):
        out.append({"name": m["name"], "description": m.get("description", ""),
                    "reached_rate": round(sum(r[j] for r in reached) / n_episodes, 4),
                    "time_fraction": round(sum(cols[j]) / FUNNEL_WEIGHT / max(1, horizon) / n_episodes, 4)})
    return {"milestones": out, "funnel_depth_mean": round(sum(depth) / len(depth) / len(ms), 4)}


def exploit_stats(term_sums: Dict[str, Any], checks: Sequence[Dict[str, Any]], n_episodes: int) -> List[Dict[str, Any]]:
    """``[{name, description, rate}]``: fraction of episodes where each check was ever true."""
    out = []
    for x in checks or []:
        col = _col(term_sums, f"xc_{x['name']}", n_episodes)
        out.append({"name": x["name"], "description": x.get("description", ""),
                    "rate": round(sum(1 for v in col if v > _EPS) / max(1, n_episodes), 4)})
    return out
