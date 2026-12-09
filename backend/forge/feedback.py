"""Eureka-style feedback for the reflection prompt: what each candidate's reward actually did.

The LLM sees, per candidate: its reward terms (expressions + weights), the mean per-term episode contribution and
share of |total|, fitness (mean / std / success rate), episode length and termination rate, flags and the judge's
notes. Output is truncated to a character budget (~4 chars per token) by progressively compacting the blocks.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

DEFAULT_BUDGET_CHARS = 12000  # ~3k tokens for a whole generation


def _clip(text: Any, n: int) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: max(0, n - 1)] + "…"


def _mean_term_sums(evaluation: Optional[Dict[str, Any]]) -> Dict[str, float]:
    acc: Dict[str, List[float]] = {}
    for ep in (evaluation or {}).get("episodes", []) or []:
        for k, v in (ep.get("term_sums") or {}).items():
            try:
                acc.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                continue
    return {k: sum(v) / len(v) for k, v in acc.items() if v}


def funnel_line(ev: Optional[Dict[str, Any]]) -> str:
    """``steps reached: reached 10/10, lifted 6/10, ...`` (episodes that got to each step) plus exploit-check rates."""
    ev = ev or {}
    n = len(ev.get("episodes") or []) or 10
    ms = ev.get("milestones") or []
    out = ""
    if ms:
        out = "  steps reached: " + ", ".join(f"{m['name']} {round(float(m['reached_rate']) * n)}/{n}" for m in ms)
        if ev.get("funnel_depth_mean") is not None:
            out += f" (funnel depth {float(ev['funnel_depth_mean']):.2f})"
    xc = ev.get("exploit_checks") or []
    if xc:
        out += ("\n" if out else "") + "  exploit checks (share of episodes): " + ", ".join(
            f"{x['name']} {float(x['rate']) * 100:.0f}%" for x in xc)
    return out


def funnel_summary(candidates: List[Any]) -> str:
    """Generation-level funnel: per step, how many candidates got any episode there and the best reach."""
    evs = [getattr(c, "evaluation", None) or {} for c in candidates]
    evs = [e for e in evs if e.get("milestones")]
    if not evs:
        return ""
    rows = []
    for j, m in enumerate(evs[0]["milestones"]):
        rates = [float(e["milestones"][j]["reached_rate"]) for e in evs if j < len(e["milestones"])]
        rows.append(f"{m['name']}: {sum(r > 0 for r in rates)}/{len(rates)} candidates got there, best {max(rates) * 100:.0f}% of episodes")
    deepest = max(evs, key=lambda e: float(e.get("funnel_depth_mean") or 0.0))
    return ("Funnel this generation (episodes reaching each step): " + "; ".join(rows)
            + f". Deepest funnel depth {float(deepest.get('funnel_depth_mean') or 0.0):.2f}.")


def candidate_block(c: Any, fitness: Any, level: int = 0, horizon: Optional[int] = None) -> str:
    """One candidate's feedback block. ``level`` 0 = full, 1 = compact, 2 = minimal."""
    diag = getattr(c, "diagnostics", None)
    ev = getattr(c, "evaluation", None) or {}
    fit_mean = diag.fitness_mean if diag else getattr(c, "score", None)
    flags = ", ".join(f"{f.code}[{f.severity}]" for f in (c.flags or [])) or "clean"
    head = f"- Candidate '{c.label}' (id: {c.id}) mode={c.base_reward_mode}"
    parts = []
    if fit_mean is not None:
        s = f"fitness={fit_mean:.3g}"
        if diag and diag.fitness_std:
            s += f"±{diag.fitness_std:.2g} (std over eval episodes)"
        parts.append(s)
    if diag and diag.success_rate is not None:
        parts.append(f"success_rate={diag.success_rate:.2f}")
    if diag:
        h = f"/{int(horizon)}" if horizon else ""
        parts.append(f"episode_len={diag.episode_length_mean:.0f}{h}, termination_rate={diag.termination_rate:.2f}")
    lines = [head, "  results: " + "; ".join(parts) + f"; flags=[{flags}]"]
    fl = funnel_line(ev)
    if fl:
        lines.append(fl)

    if level >= 2:
        return "\n".join(lines)

    expr_n = 160 if level == 0 else 80
    lines.append("  reward terms (weight * expression):")
    for t in c.terms:
        lines.append(f"    {t.name}: {t.weight:g} * {_clip(t.expression, expr_n)}")

    sums = _mean_term_sums(ev)
    if sums:
        total_abs = sum(abs(v) for v in sums.values()) or 1.0
        contrib = ", ".join(f"{k}={v:+.3g} ({abs(v) / total_abs * 100:.0f}%)"
                            for k, v in sorted(sums.items(), key=lambda kv: -abs(kv[1])))
        lines.append(f"  mean per-term episode contribution (share of |total|): {contrib}")

    hv = ev.get("halving") or {}
    if hv.get("eliminated"):
        lines.append(f"  ELIMINATED by successive halving after {hv.get('trained_steps')} of {hv.get('full_budget_steps')} "
                     "steps (fitness is a partial-budget value)")
    ss = ev.get("search_seeds")
    if ss and len(ss.get("fitness_per_seed", [])) > 1:
        lines.append("  fitness per search seed: " + ", ".join(f"{v:.3g}" for v in ss["fitness_per_seed"]))

    j = getattr(c, "judge", None)
    if j is not None and not getattr(j, "skipped", None):
        jl = f"  judge: alignment={j.alignment}/10 matches_goal={j.matches_goal}; {_clip(j.behavior_summary, 220 if level == 0 else 100)}"
        if level == 0 and j.concerns:
            jl += " concerns: " + "; ".join(_clip(x, 100) for x in j.concerns[:2])
        lines.append(jl)
    if level == 0:
        for f in (c.flags or [])[:3]:
            lines.append(f"  flag {f.code}: {_clip(f.evidence, 200)}")
        lines.append(f"  strategy: {_clip(c.strategy, 200)}")
    return "\n".join(lines)


def build_generation_feedback(candidates: List[Any], fitness: Any, horizon: Optional[int] = None,
                              budget_chars: int = DEFAULT_BUDGET_CHARS, judge_uninformative: bool = False,
                              search_note: str = "") -> str:
    """Feedback text for every evaluated candidate of a generation, within ``budget_chars``."""
    text = ""
    for level in (0, 1, 2):
        blocks = [candidate_block(c, fitness, level, horizon) for c in candidates]
        text = "\n".join(blocks)
        if len(text) <= budget_chars:
            break
    if len(text) > budget_chars:
        text = text[: budget_chars - 20] + "\n[truncated]"
    notes = []
    fs = funnel_summary(candidates)
    if fs:
        notes.append(fs)
    if judge_uninformative:
        notes.append("The visual judge flagged EVERY candidate this generation, so it did not discriminate between "
                     "them; candidates were ranked by fitness alone. Treat its verdicts as weak evidence.")
    if search_note:
        notes.append(search_note)
    return text + ("\n\nNotes:\n" + "\n".join(f"- {n}" for n in notes) if notes else "")
