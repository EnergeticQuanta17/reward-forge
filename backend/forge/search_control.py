"""Pure search-control helpers: multi-seed score averaging and the plateau stop (no I/O, unit-tested)."""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


def _mean(vals: Sequence[Optional[float]]) -> Optional[float]:
    v = [x for x in vals if x is not None]
    return sum(v) / len(v) if v else None


def average_evals(evals: Sequence[Dict[str, Any]], fitness_of) -> Dict[str, Any]:
    """Mean over several seeds' ``forge_evaluation`` payloads: fitness, funnel depth, progress, per-milestone rates and
    exploit-check rates. A single payload returns its own values unchanged (cost / behaviour identical to one seed)."""
    out: Dict[str, Any] = {"fitness": _mean([fitness_of(e) for e in evals]),
                           "funnel_depth_mean": _mean([_num(e.get("funnel_depth_mean")) for e in evals]),
                           "progress_mean": _mean([_num(e.get("progress_mean")) for e in evals])}
    for key, fields in (("milestones", ("reached_rate", "time_fraction")), ("exploit_checks", ("rate",))):
        base = next((e[key] for e in evals if e.get(key)), None)
        if not base:
            continue
        rows = []
        for row in base:
            same = [r for e in evals for r in (e.get(key) or []) if r.get("name") == row["name"]]
            rows.append({**row, **{f: round(_mean([_num(r.get(f)) for r in same]) or 0.0, 4) for f in fields}})
        out[key] = rows
    return out


def generation_best(candidates: Sequence[Any], direction: str = "maximize") -> Optional[Tuple[float, float]]:
    """(best fitness, funnel depth of that candidate) of a generation. Candidates with a high-severity flag are
    ignored unless every candidate has one (an exploiter is not progress)."""
    scored = [c for c in candidates if c.score is not None]
    clean = [c for c in scored if not any(f.severity == "high" for f in (c.flags or []))]
    pool = clean or scored
    if not pool:
        return None
    sign = -1.0 if direction == "minimize" else 1.0
    from .diagnostics import candidate_funnel, candidate_progress
    best = max(pool, key=lambda c: (sign * c.score, candidate_funnel(c), candidate_progress(c)))
    return sign * best.score, candidate_funnel(best)


def plateau_reached(history: Sequence[Tuple[float, float]], patience: Optional[int], min_delta: float = 0.01) -> bool:
    """True when the last ``patience`` consecutive generations did not improve on the best so far.

    ``history`` is one oriented (best fitness, funnel depth) per generation, in order. A generation improves when its
    fitness beats the best so far by more than ``min_delta``, or (fitness within ``min_delta`` of it) when its funnel
    depth is higher. Generation 0 sets the bar. ``patience`` None / 0 = off.
    """
    if not patience or patience < 1 or len(history) <= patience:
        return False
    best_f, best_d = history[0]
    stale = 0
    for f, d in history[1:]:
        if f > best_f + min_delta:
            best_f, best_d, stale = f, d, 0
        elif f >= best_f - min_delta and d > best_d:
            best_f, best_d, stale = max(best_f, f), d, 0
        else:
            stale += 1
    return stale >= patience


def _env_num(name: str, cast) -> Any:
    raw = os.getenv(name, "").strip()
    try:
        return cast(raw) if raw else None
    except ValueError:
        return None


def resolve_search_seeds(preset_cfg: Dict[str, Any]) -> int:
    """Training seeds per candidate and rung: FORGE_SEARCH_SEEDS, else the preset / forge setting ``search_seeds``."""
    v = _env_num("FORGE_SEARCH_SEEDS", int) or preset_cfg.get("search_seeds") or 1
    return max(1, int(v))


def resolve_plateau(preset_cfg: Dict[str, Any]) -> Tuple[Optional[int], float]:
    """(patience, min_delta): FORGE_PLATEAU_PATIENCE / FORGE_PLATEAU_MIN_DELTA, else the forge settings
    ``plateau_patience`` / ``plateau_min_delta``. Patience None = plateau stop off."""
    p = _env_num("FORGE_PLATEAU_PATIENCE", int) or preset_cfg.get("plateau_patience")
    d = _env_num("FORGE_PLATEAU_MIN_DELTA", float)
    d = d if d is not None else preset_cfg.get("plateau_min_delta")
    return (int(p) if p else None), (float(d) if d is not None else 0.01)
