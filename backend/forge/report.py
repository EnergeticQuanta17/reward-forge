import json
from typing import Dict, Any, List, Optional
from datetime import datetime

from .models import ForgeRecord, RewardCandidate


def _fmt_num(v: Any, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) else "—"


def _fmt_ci(ci: Optional[Dict[str, Any]], signed: bool = False) -> str:
    if not ci or ci.get("lower") is None or ci.get("upper") is None:
        return "—"
    spec = "+.2f" if signed else ".2f"
    return f"[{format(ci['lower'], spec)}, {format(ci['upper'], spec)}]"


def _arms(validation: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return ((validation or {}).get("comparison") or {}).get("arms") or {}


def validation_outcome(validation: Optional[Dict[str, Any]], direction: str = "maximize") -> str:
    """One of: 'better', 'worse', 'no_difference', 'inconclusive', 'reference_only', 'pending'.

    'better' means the treatment beat EVERY fair baseline arm (fitness-direct, and default-targeted when run) after
    Holm correction. A comparison that only has the untargeted default (rows saved before baseline arms existed, or
    every fair arm failed) is 'reference_only': it never supports a "beats the baseline" statement.
    """
    if not validation or not validation.get("comparison"):
        return "pending"
    comp = validation.get("comparison") or {}
    arms = _arms(validation)
    if arms:
        fair = [e for e in arms.values() if e.get("fair")]
        usable = [e for e in fair if e.get("comparable")]
        if not fair or len(usable) < len(fair):
            return "reference_only" if any(e.get("comparable") for e in arms.values()) else "inconclusive"
        if all(e.get("beats") for e in usable):
            return "better"
        if any(e.get("worse") for e in usable):
            return "worse"
        return "no_difference"
    ci = comp.get("confidence_interval") or {}
    if ci.get("lower") is None or ci.get("upper") is None:
        return "inconclusive"
    return "reference_only"  # legacy row: only the untargeted default ever ran


def ceiling_caveat(validation: Optional[Dict[str, Any]], contract: Optional[Any]) -> Optional[str]:
    """Warn when both arms sit at the same value (typically the episode-length ceiling)."""
    if not validation:
        return None
    base = (validation.get("baseline") or {}).get("estimate")
    treat = (validation.get("treatment") or {}).get("estimate")
    if not isinstance(base, (int, float)) or not isinstance(treat, (int, float)):
        return None
    ci = (validation.get("comparison") or {}).get("confidence_interval") or {}
    zero_width = ci.get("lower") is not None and abs((ci.get("upper") or 0) - (ci.get("lower") or 0)) < 1e-9
    threshold = None
    if contract is not None:
        fit = getattr(contract, "fitness", None) or (contract.get("fitness") if isinstance(contract, dict) else None)
        threshold = getattr(fit, "success_threshold", None) if fit is not None and not isinstance(fit, dict) else (fit or {}).get("success_threshold")
    at_threshold = threshold is not None and base >= threshold and treat >= threshold
    if (abs(base - treat) < 1e-9 and zero_width) or at_threshold:
        return (
            "Both arms reached the same score (likely the episode ceiling); this fitness cannot "
            "distinguish them. Use a fitness that measures the goal behaviour directly."
        )
    return None


def _fitness_desc(contract: Optional[Any]) -> str:
    desc = "fitness"
    if contract:
        fo = getattr(contract, "fitness", None) or (contract.get("fitness") if isinstance(contract, dict) else None)
        if fo:
            desc = getattr(fo, "description", None) or (fo.get("description") if isinstance(fo, dict) else None) or "fitness"
    desc = desc.strip().rstrip(".")
    # Long metric descriptions make the headline unreadable; the contract shows the full text.
    return "fitness" if len(desc) > 40 else desc


def _direction(contract: Optional[Any]) -> str:
    if contract:
        fo = getattr(contract, "fitness", None) or (contract.get("fitness") if isinstance(contract, dict) else None)
        if fo:
            return getattr(fo, "direction", None) or (fo.get("direction") if isinstance(fo, dict) else None) or "maximize"
    return "maximize"


def _gap(t_est: float, b_est: float) -> str:
    # A percentage only means something when both values sit on the same positive scale;
    # against a zero or negative baseline (e.g. -0.54 flips) report the absolute gap instead.
    if b_est > 1e-6 and t_est >= 0:
        rel = (t_est - b_est) / b_est * 100.0
        return f"{'+' if rel >= 0 else ''}{rel:.1f}%"
    return f"{t_est - b_est:+.2f}"


ARM_SHORT = {"fitness_direct": "fitness-direct baseline", "default_targeted": "goal-targeted default reward",
             "default": "untargeted default reward"}


def compute_report_headline(validation: Optional[Dict[str, Any]], contract: Optional[Any], best_candidate: Optional[Any]) -> str:
    """Statistical headline from validation data. Never says the forge "beat the default" unless it beat the fair arms."""
    if not validation or not validation.get("comparison"):
        return "Validation data pending or not completed across multi-seed baseline comparison."

    comp = validation.get("comparison") or {}
    base = validation.get("baseline") or {}
    treat = validation.get("treatment") or {}
    b_est, t_est = base.get("estimate"), treat.get("estimate")
    seeds = comp.get("paired_training_seeds") or len(base.get("per_training_seed", [])) or 1
    desc = _fitness_desc(contract)
    direction = _direction(contract)

    if b_est is None or t_est is None:
        return f"Validation complete across {seeds} seeds; insufficient evaluation episodes to establish comparative estimates."

    arms = _arms(validation)
    outcome = validation_outcome(validation, direction)
    ref = arms.get("default") or {}
    ref_txt = ""
    if ref.get("comparable"):
        ref_txt = (f" Reference only (the untargeted default reward optimises a different objective): "
                   f"{ref['baseline_estimate']:.2f}.")

    if not arms:
        # Legacy rows: the only baseline was the env's untargeted native reward.
        return (f"Reference only: the forge reward scored {t_est:.2f} vs {b_est:.2f} for the untargeted default reward "
                f"on {desc} ({seeds} seeds each). That default optimises a different objective, and no goal-matched "
                f"baseline was run, so this does not show the reward is better than a reasonable alternative.")

    fair = [e for e in arms.values() if e.get("fair") and e.get("comparable")]
    if not fair:
        return (f"No fair baseline could be compared (the fitness-direct arm failed or was skipped); the forge reward "
                f"scored {t_est:.2f} on {desc}.{ref_txt}")

    def arm_txt(e: Dict[str, Any]) -> str:
        ci = e.get("confidence_interval") or {}
        ci_s = f", 95% CI [{ci['lower']:+.2f}, {ci['upper']:+.2f}]" if ci.get("lower") is not None else ""
        return (f"{ARM_SHORT.get(e['arm'], e['arm'])} {e['baseline_estimate']:.2f} "
                f"({_gap(e['treatment_estimate'], e['baseline_estimate'])}{ci_s}, Holm-adjusted p={e['p_adjusted']:.3f})")

    detail = "; ".join(arm_txt(e) for e in fair)
    n_txt = f"{seeds} training seeds per arm"
    evidence = "Claim-ready." if comp.get("claim_ready") else "Exploratory, not claim-ready."
    if outcome == "better":
        head = f"Forge reward scored {t_est:.2f} on {desc}, above every fair baseline: {detail} ({n_txt})."
    elif outcome == "worse":
        head = f"Forge reward scored {t_est:.2f} on {desc}, below a fair baseline: {detail} ({n_txt})."
    else:
        head = (f"Forge reward scored {t_est:.2f} on {desc}; no significant advantage over the fair baselines: "
                f"{detail} ({n_txt}).")
    return f"{head}{ref_txt} {evidence}"


def winner_caveats(best: Optional[Any], direction: str, random_baseline: Optional[float],
                   final_judge: Optional[Dict[str, Any]] = None, all_flagged: bool = False) -> List[str]:
    """Plain warnings about a winner that was flagged or does not beat random play."""
    if best is None:
        return []
    notes = []
    high = [f.code for f in (best.flags or []) if f.severity == "high"]
    if high:
        suffix = " (every candidate had a serious flag)" if all_flagged else ""
        notes.append(f"Warning: the winning candidate was flagged during search ({', '.join(high)}){suffix}; "
                     "flags describe the short search policy, not the validated one.")
    if final_judge and not final_judge.get("skipped"):
        if not final_judge.get("matches_goal") and (final_judge.get("alignment") or 0) <= 3:
            notes.append(f"Warning: the visual judge also rated the VALIDATED policy poorly "
                         f"({final_judge.get('alignment')}/10).")
    elif high:
        notes.append("The validated policy was not judged visually, so the alignment claim is unverified.")
    score = best.score
    if score is not None and random_baseline is not None:
        beats = score > random_baseline if direction != "minimize" else score < random_baseline
        if not beats:
            notes.append(f"Warning: the winner's fitness ({score:.2f}) is not better than random actions ({random_baseline:.2f}).")
    return notes


def baseline_arm_rows(validation: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per baseline arm for the report (legacy rows: the single untargeted default, reference only)."""
    if not validation or not validation.get("comparison"):
        return []
    arms = _arms(validation)
    baselines = validation.get("baselines") or {}
    if not arms:
        b = validation.get("baseline") or {}
        return [{"arm": "default", "label": "Default reward (reference only: optimises a different objective)",
                 "fair": False, "reference_only": True, "estimate": b.get("estimate"),
                 "confidence_interval": b.get("confidence_interval"), "n": b.get("independent_training_runs"),
                 "difference": None, "p_adjusted": None, "beats": None}]
    rows = []
    for name, e in arms.items():
        summ = baselines.get(name) or {}
        rows.append({"arm": name, "label": e.get("label"), "fair": e.get("fair"), "reference_only": e.get("reference_only"),
                     "estimate": e.get("baseline_estimate", summ.get("estimate")),
                     "confidence_interval": summ.get("confidence_interval"),
                     "n": e.get("n_baseline"), "difference": e.get("estimate"),
                     "difference_ci": e.get("confidence_interval"), "p_value": e.get("p_value"),
                     "p_adjusted": e.get("p_adjusted"), "mann_whitney_p_adjusted": e.get("mann_whitney_p_adjusted"),
                     "beats": e.get("beats"), "rank_test_agrees": e.get("rank_test_agrees"),
                     "comparable": e.get("comparable"), "native_command": summ.get("native_command")})
    for sk in ((validation.get("comparison") or {}).get("skipped_arms") or []):
        rows.append({"arm": sk["arm"], "skipped": True, "reason": sk.get("reason"), "fair": sk["arm"] in ("fitness_direct", "default_targeted")})
    return rows


def funnel_rows(validation: Optional[Dict[str, Any]], arm_labels: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Milestone funnel of the validated winner and each baseline arm (empty when the contract had no milestones)."""
    v = validation or {}
    rows = []
    t = (v.get("treatment") or {}).get("funnel")
    if t:
        rows.append({"arm": "treatment", "label": "Forge winner", **t})
    for name, summ in (v.get("baselines") or {}).items():
        if (summ or {}).get("funnel"):
            rows.append({"arm": name, "label": (arm_labels or {}).get(name) or summ.get("label") or name, **summ["funnel"]})
    return rows


def _funnel_markdown(rows: List[Dict[str, Any]]) -> List[str]:
    if not rows or not rows[0].get("milestones"):
        return []
    names = [m["name"] for m in rows[0]["milestones"]]
    out = ["**Task funnel on the validation seeds** (share of evaluation episodes that got to each step, mean over training seeds):", "",
           "| Arm | " + " | ".join(names) + " | Funnel depth |", "|---|" + "---|" * (len(names) + 1)]
    for r in rows:
        by = {m["name"]: m for m in r.get("milestones") or []}
        cells = [f"{by[n]['reached_rate'] * 100:.0f}%" if n in by else "—" for n in names]
        d = r.get("funnel_depth_mean")
        out.append(f"| {r.get('label')} | " + " | ".join(cells) + f" | {'—' if d is None else f'{d:.2f}'} |")
    xc = [(r["label"], x) for r in rows for x in r.get("exploit_checks") or [] if x.get("rate")]
    if xc:
        out += ["", "Exploit checks that held: " + "; ".join(f"{lbl}: {x['name']} in {x['rate'] * 100:.0f}% of episodes" for lbl, x in xc)]
    return out + [""]


def build_report_data(forge: ForgeRecord) -> Dict[str, Any]:
    """Compile comprehensive report data structure from a Forge record."""
    candidates = forge.candidates or []
    evaluated_candidates = [c for c in candidates if c.status == "evaluated" and c.score is not None]

    # Sort by score respecting hacking flag penalty
    from .diagnostics import rank_candidates
    direction = forge.contract.fitness.direction if forge.contract else "maximize"
    ranked = rank_candidates(evaluated_candidates, direction=direction)
    best_candidate = ranked[0] if ranked else None
    # When validation compared several finalists, the validated pick is the winner.
    validated_id = ((forge.validation or {}).get("treatment") or {}).get("candidate_id")
    if validated_id:
        best_candidate = next((c for c in ranked if c.id == validated_id), best_candidate)

    # Hacking flags summary
    flagged_candidates = [
        {
            "id": c.id,
            "label": c.label,
            "generation": c.generation,
            "flags": [f.model_dump() for f in c.flags],
        }
        for c in candidates
        if c.flags
    ]

    headline = compute_report_headline(forge.validation, forge.contract, best_candidate)
    final_judge = ((forge.validation or {}).get("treatment") or {}).get("judge")
    from .diagnostics import judge_uninformative
    caveats = winner_caveats(best_candidate, direction, (forge.settings or {}).get("random_baseline_fitness"),
                             final_judge, all_flagged=judge_uninformative(evaluated_candidates))
    if caveats:
        headline = f"{' '.join(caveats)} {headline}"

    return {
        "forge_id": forge.id,
        "goal": forge.goal,
        "environment_id": forge.environment_id,
        "algorithm_id": forge.algorithm_id,
        "preset": forge.preset,
        "status": forge.status,
        "headline": headline,
        "created_at": forge.created_at,
        "updated_at": forge.updated_at,
        "contract": forge.contract.model_dump() if forge.contract else None,
        "provenance": {
            "engine": forge.engine,
            "llm_provider": forge.llm_provider,
            "prompt_version": forge.prompt_version,
            "llm_model": forge.llm_model,
            "usage": forge.usage.model_dump(),
        },
        "best_candidate": best_candidate.model_dump() if best_candidate else None,
        "candidate_count": len(candidates),
        "evaluated_count": len(evaluated_candidates),
        "reflections": forge.reflections or [],
        "flagged_candidates": flagged_candidates,
        "validation": forge.validation,
        "baseline_arms": baseline_arm_rows(forge.validation),
        "final_policy_judge": final_judge,
        "search_protocol": (forge.settings or {}).get("search_protocol"),
        "search_early_stop": (forge.settings or {}).get("search_early_stop"),
        "search_plateau_stop": (forge.settings or {}).get("search_plateau_stop"),
        "funnel": funnel_rows(forge.validation),
        "judge_uninformative_generations": (forge.settings or {}).get("judge_uninformative_generations") or [],
        **build_gpu_options_section(forge, best_candidate),
        "validation_outcome": validation_outcome(forge.validation, direction),
        "ceiling_caveat": ceiling_caveat(forge.validation, forge.contract),
    }


def build_gpu_options_section(forge: ForgeRecord, best_candidate: Optional[RewardCandidate]) -> Dict[str, Any]:
    """Domain randomisation, robustness and successive-halving data for the report (all from real runs; values
    are None when the option was not used)."""
    contract = forge.contract
    dr = getattr(contract, "domain_randomization", None) if contract else None
    dr = dr.model_dump() if dr is not None and not dr.is_empty() else None
    validation = forge.validation or {}
    treat = validation.get("treatment") or {}
    base = validation.get("baseline") or {}
    best_eval = (best_candidate.evaluation or {}) if best_candidate else {}
    robustness = None
    if dr:
        robustness = {
            "domain_randomization": dr,
            "winner_search_run": best_eval.get("robustness"),
            "winner_validation": treat.get("robustness"),
            "baseline_validation": base.get("robustness"),
            "note": "Training used the randomisation ranges above; the robustness scenarios evaluate the final "
                    "deterministic policy at the extremes of those ranges on the same fixed seeds and horizon.",
        }
    hv = (forge.settings or {}).get("halving_log")
    sh = getattr(contract, "successive_halving", None) if contract else None
    halving = None
    if hv or (sh is not None and sh.enabled):
        halving = {"enabled": True, "rungs_requested": getattr(sh, "rungs", None),
                   **(hv or {"generations": [], "note": "enabled but no generation has run halving yet"})}
    return {"domain_randomization": dr, "robustness": robustness, "successive_halving": halving}


def _engine_label(prov: Dict[str, Any]) -> str:
    engine = prov.get("engine")
    if engine == "fake" or prov.get("llm_model") == "fake-fixture":
        return "offline fixture (no LLM)"
    if engine == "agent" or prov.get("llm_provider") == "mcp-agent":
        return "MCP agent"
    return prov.get("llm_provider") or engine or "unknown"


def _usage_label(prov: Dict[str, Any]) -> str:
    usage = prov.get("usage") or {}
    engine = _engine_label(prov)
    if engine.startswith("offline"):
        return "none (offline fixture)"
    cost = usage.get("cost_usd")
    tokens = usage.get("total_tokens") or 0
    if cost is None:
        return "— (runs on your own agent plan)"
    return f"{tokens:,} tokens (${cost:.4f})"


def _interpretation_lines(text):
    """Render the contract interpretation as a nested bullet list (handles bullets or legacy prose)."""
    text = (text or "").strip()
    if not text:
        return ["- **Interpretation:** N/A"]
    items = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        stripped = line.lstrip("-•*· ").strip()
        if line[0] in "-•*·" or not items:
            items.append(stripped)
        else:
            items[-1] = f"{items[-1]} {stripped}"
    if len(items) == 1:
        return [f"- **Interpretation:** {items[0]}"]
    return ["- **Interpretation:**", *[f"  - {item}" for item in items]]


def _robustness_table(title: str, rb: Optional[Dict[str, Any]]) -> List[str]:
    if not rb or not rb.get("scenarios"):
        return []
    proto = rb.get("protocol") or {}
    out = [f"**{title}** (seeds {proto.get('seeds')}, horizon {proto.get('horizon')}, deterministic policy"
           + (f", mean of {rb['n_runs']} training runs" if rb.get("n_runs") else "") + ")", "",
           "| Scenario | Parameters | Mean native return | vs nominal | Mean length | Termination rate |",
           "|---|---|---|---|---|---|"]
    for sc in rb["scenarios"]:
        params = ", ".join(f"{k}={v}" for k, v in (sc.get("params") or {}).items()) or "env defaults"
        out.append(f"| `{sc['name']}` | {params} | {_fmt_num(sc.get('mean_return_native'))} | "
                   f"{_fmt_num(sc.get('delta_vs_nominal'))} | {_fmt_num(sc.get('mean_length'), 1)} | "
                   f"{_fmt_num(sc.get('termination_rate'))} |")
    if rb.get("worst_case"):
        rf = rb.get("retained_fraction")
        out.append("")
        out.append(f"Worst case: `{rb['worst_case']}`"
                   + (f" ({rf * 100:.0f}% of the nominal return retained)" if rf is not None else ""))
    out.append("")
    return out


def _gpu_options_markdown(report: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    dr = report.get("domain_randomization")
    rb = report.get("robustness")
    if dr:
        parts = [f"`{k}` {dr[k]}" for k in ("friction", "mass_scale") if dr.get(k)]
        if dr.get("push"):
            parts.append(f"`push` magnitude {dr['push']['magnitude_range']} m/s every {dr['push']['interval_range_s']} s")
        lines.extend(["## Domain Randomisation & Robustness", "",
                      "Training randomised (per environment): " + ", ".join(parts) + ". Only these fields were randomised.", ""])
        if rb:
            lines.extend([f"> {rb.get('note') or ''}", ""])
            lines.extend(_robustness_table("Forge winner, validation runs", rb.get("winner_validation")))
            lines.extend(_robustness_table("Primary baseline arm, validation runs", rb.get("baseline_validation")))
            if not rb.get("winner_validation"):
                lines.extend(_robustness_table("Forge winner, search run", rb.get("winner_search_run")))
    hv = report.get("successive_halving")
    if hv:
        lines.extend(["## Successive Halving", "",
                      hv.get("method") or "Sequential successive halving across candidates.", ""])
        sched = hv.get("schedule") or []
        if sched:
            lines.append("Rung schedule (cumulative env steps): "
                         + ", ".join(f"rung {r['rung']}: {r['cumulative_steps']:,}" for r in sched))
            lines.append("")
        for g in hv.get("generations") or []:
            lines.append(f"- Generation {int(g.get('generation', 0)) + 1} (full budget {int(g.get('full_budget_steps') or 0):,} steps):")
            for r in g.get("rungs") or []:
                scores = ", ".join(f"{cid.rsplit('_c_', 1)[-1]}={v:.2f}" for cid, v in (r.get("scores") or {}).items())
                lines.append(f"  - after {r['cumulative_steps']:,} steps: fitness [{scores}]; kept "
                             f"{len(r.get('kept') or [])}, eliminated {len(r.get('eliminated') or [])}")
            lines.append(f"  - survivors at full budget: {len(g.get('survivors') or [])}")
        lines.append("")
    return lines


def generate_markdown_report(report: Dict[str, Any]) -> str:
    """Render exportable Markdown report from report data."""
    goal = report.get("goal", "")
    env_id = report.get("environment_id", "")
    algo = report.get("algorithm_id", "")
    forge_id = report.get("forge_id", "")
    created_at = report.get("created_at", "")
    contract = report.get("contract") or {}
    fitness = contract.get("fitness") or {}
    best = report.get("best_candidate") or {}
    validation = report.get("validation") or {}
    flagged = report.get("flagged_candidates") or []

    lines = [
        f"# Reward Forge Report: {env_id}",
        "",
        f"**Forge ID:** `{forge_id}`  ",
        f"**Environment:** `{env_id}` | **Algorithm:** `{algo}` | **Date:** {created_at}  ",
        "",
    ]

    headline = report.get("headline")
    if headline:
        lines.extend([
            f"> **Validation Outcome:** {headline}",
            "",
        ])

    lines.extend([
        "## 1. Goal Contract",
        "",
        f"> **Objective:** {goal}",
        "",
        *_interpretation_lines(contract.get("interpretation")),
        f"- **Ground-Truth Fitness:** `{fitness.get('description', 'N/A')}`",
        f"  - Expression: `{fitness.get('per_step_expression', 'N/A')}`",
        f"  - Aggregate: `{fitness.get('aggregate', 'mean')}` ({fitness.get('direction', 'maximize')})",
        "",
        "## 2. Best Discovered Reward Policy",
        "",
    ])

    if best:
        lines.extend([
            f"### {best.get('label', 'Candidate')} (Generation {int(best.get('generation') or 0) + 1})",
            "",
            f"**Strategy:** {best.get('strategy', 'N/A')}  ",
            f"**Base Reward Mode:** `{best.get('base_reward_mode', 'replace')}`  ",
            f"**Evaluation Fitness Mean:** {(best.get('diagnostics') or {}).get('fitness_mean', 'N/A')}  ",
            "",
            "#### Reward Terms",
            "| Term Name | Formula Expression | Weight | Intent |",
            "|---|---|---|---|",
        ])
        for t in best.get("terms", []):
            lines.append(f"| `{t.get('name')}` | `{t.get('expression')}` | {t.get('weight')} | {t.get('intent')} |")
        lines.append("")
    else:
        lines.append("*No candidate was successfully evaluated.*\n")

    lines.extend([
        "## 3. Multi-Seed Validation vs Baselines",
        "",
    ])

    if validation and validation.get("comparison"):
        comp = validation["comparison"] or {}
        treat = validation.get("treatment") or {}
        t_seeds = treat.get("independent_training_runs", "—")
        rows = report.get("baseline_arms") or baseline_arm_rows(validation)
        lines.extend([
            "Unit of analysis: one trained policy per training seed. Welch t-test with a t-based 95% CI of the "
            "difference (Forge minus baseline), Mann-Whitney U as a rank-based check, Holm correction across baseline arms.",
            "",
            "| Arm | Mean fitness | 95% CI | Seeds | Forge - arm (95% CI) | Holm-adj. p (Welch / MWU) | Forge beats it |",
            "|---|---|---|---|---|---|---|",
            f"| **Forge winner** ({best.get('label', 'discovered reward')}) | {_fmt_num(treat.get('estimate'))} | "
            f"{_fmt_ci(treat.get('confidence_interval'))} | {t_seeds} | — | — | — |",
        ])
        for r in rows:
            if r.get("skipped"):
                lines.append(f"| {r['arm']} | skipped | — | — | — | — | {r.get('reason')} |")
                continue
            ref = " *(reference only)*" if r.get("reference_only") and "reference only" not in str(r.get("label")).lower() else ""
            beats = "—" if r.get("reference_only") or r.get("beats") is None else ("yes" if r["beats"] else "no")
            pa, pm = r.get("p_adjusted"), r.get("mann_whitney_p_adjusted")
            ptxt = f"{pa:.3f} / {pm:.3f}" if isinstance(pa, (int, float)) and isinstance(pm, (int, float)) else "—"
            diff = _fmt_num(r.get("difference"), 2) if r.get("difference") is not None else "—"
            dci = _fmt_ci(r.get("difference_ci"), signed=True) if r.get("difference_ci") else ""
            lines.append(f"| {r.get('label') or r['arm']}{ref} | {_fmt_num(r.get('estimate'))} | "
                         f"{_fmt_ci(r.get('confidence_interval'))} | {r.get('n', '—')} | {diff} {dci} | {ptxt} | {beats} |")
        lines.append("")
        if any(r.get("reference_only") for r in rows):
            lines.extend(["> The untargeted default reward optimises a different objective than this goal "
                          "(for example a joystick-tracking reward for a backwards-walking goal). It is shown for "
                          "reference only and is not a fair baseline.", ""])
        for r in rows:
            if r.get("native_command"):
                lines.extend([f"The goal-targeted default arm fixed the joystick command to `{r['native_command']}`.", ""])
        finalists = treat.get("finalists") or []
        if len(finalists) > 1:
            parts = ", ".join(
                f"{f.get('label')} {_fmt_num(f.get('validation_estimate'))} (search {_fmt_num(f.get('search_score'))})"
                for f in finalists
            )
            lines.extend([f"**Finalists re-tested on fresh seeds:** {parts}. The winner is the best on validation.", ""])
        outcome = validation_outcome(validation, fitness.get("direction", "maximize"))
        summary = {
            "better": "The Forge reward scored above every fair baseline arm after Holm correction.",
            "worse": "The Forge reward scored below a fair baseline arm after Holm correction.",
            "no_difference": "No significant difference from at least one fair baseline arm after Holm correction.",
            "reference_only": "Only the untargeted default reward (reference only) could be compared, so no baseline claim is made.",
            "inconclusive": f"Inconclusive: {comp.get('reason') or 'a comparison could not be computed.'}",
        }.get(outcome, "Validation pending.")
        claim = "claim-ready" if comp.get("claim_ready") else "exploratory (not claim-ready)"
        lines.append(f"**Outcome Summary:** {summary} Evidence level: {claim}.")
        blockers = comp.get("claim_blockers") or []
        if blockers:
            lines.append("")
            lines.append("Not claim-ready because: " + "; ".join(blockers) + ".")
        lines.append("")
        fj = report.get("final_policy_judge")
        if fj and not fj.get("skipped"):
            lines.extend([f"**Visual judge on the validated policy** (training seed {fj.get('training_seed')}, "
                          f"{fj.get('timesteps')} steps): alignment {fj.get('alignment')}/10, "
                          f"matches goal: {fj.get('matches_goal')}. {fj.get('behavior_summary')}", ""])
        elif fj:
            lines.extend([f"*Visual judge on the validated policy was skipped ({fj.get('skipped')}).*", ""])
        lines.extend(_funnel_markdown(report.get("funnel") or []))
        sp = report.get("search_protocol")
        if sp:
            lines.extend([f"**Search protocol:** {sp.get('caveat')}", ""])
        es, ps = report.get("search_early_stop"), report.get("search_plateau_stop")
        if es:
            lines.extend([f"The search stopped after generation {es['after_generation'] + 1} of {es['planned_generations']}: "
                          f"a full-budget candidate reached the stop score {es['stop_score']}.", ""])
        if ps:
            lines.extend([f"The search stopped after generation {ps['after_generation'] + 1} of {ps['planned_generations']}: "
                          f"the best (fitness, funnel depth) did not improve for {ps['patience']} generations "
                          f"(min delta {ps['min_delta']}).", ""])
        ju = report.get("judge_uninformative_generations") or []
        if ju:
            lines.extend([f"The visual judge flagged every candidate in generation(s) {', '.join(str(g + 1) for g in ju)}, "
                          "so it was uninformative there and candidates were ranked by fitness alone.", ""])
        caveat = report.get("ceiling_caveat")
        if caveat:
            lines.extend([f"> ⚠ **Caveat:** {caveat}", ""])
    else:
        lines.append("*Validation data pending or unavailable.*\n")

    lines.extend([
        "## 4. Reward Hacking & Anomaly Audit",
        "",
    ])

    if flagged:
        lines.append("The automated detector identified the following anomalous candidates during search:")
        lines.append("")
        for fc in flagged:
            lines.append(f"- **{fc.get('label')}** (Gen {int(fc.get('generation') or 0) + 1}):")
            for fl in fc.get("flags", []):
                lines.append(f"  - `[{fl.get('severity').upper()}] {fl.get('code')}`: {fl.get('evidence')}")
        lines.append("")
    else:
        lines.append("No reward hacking flags were triggered across search candidates.\n")

    lines.extend(_gpu_options_markdown(report))

    lines.extend([
        "## 5. Provenance",
        "",
        f"- **Prompt Template:** `{report.get('provenance', {}).get('prompt_version', 'forge-v1')}`",
        f"- **Reward design engine:** `{_engine_label(report.get('provenance', {}))}`",
        f"- **Model / client:** `{report.get('provenance', {}).get('llm_model') or 'N/A'}`",
        f"- **LLM usage:** {_usage_label(report.get('provenance', {}))}",
        "",
        "---",
        "*Generated automatically by RL Studio — Reward Forge*",
    ])

    return "\n".join(lines)
