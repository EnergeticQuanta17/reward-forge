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


def validation_outcome(validation: Optional[Dict[str, Any]], direction: str = "maximize") -> str:
    """One of: 'better', 'worse', 'no_difference', 'inconclusive', 'pending' (from the forge's view)."""
    if not validation or not validation.get("comparison"):
        return "pending"
    ci = (validation.get("comparison") or {}).get("confidence_interval") or {}
    lo, hi = ci.get("lower"), ci.get("upper")
    if lo is None or hi is None:
        return "inconclusive"
    if direction == "minimize":
        lo, hi = -hi, -lo
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "no_difference"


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


def compute_report_headline(validation: Optional[Dict[str, Any]], contract: Optional[Any], best_candidate: Optional[Any]) -> str:
    """Generate a rigorous statistical comparison headline sentence from validation data."""
    if not validation or not validation.get("comparison"):
        return "Validation data pending or not completed across multi-seed baseline comparison."

    comp = validation.get("comparison") or {}
    base = validation.get("baseline") or {}
    treat = validation.get("treatment") or {}

    b_est = base.get("estimate")
    t_est = treat.get("estimate")
    ci = comp.get("confidence_interval")
    seeds = comp.get("paired_training_seeds") or len(base.get("per_training_seed", [])) or 1

    fitness_desc = "fitness"
    if contract:
        fitness_obj = getattr(contract, "fitness", None) or (contract.get("fitness") if isinstance(contract, dict) else None)
        if fitness_obj:
            fitness_desc = getattr(fitness_obj, "description", None) or (fitness_obj.get("description") if isinstance(fitness_obj, dict) else None) or "fitness"

    fitness_desc = fitness_desc.strip().rstrip(".")
    # Long metric descriptions make the headline unreadable; the contract shows the full text.
    if len(fitness_desc) > 40:
        fitness_desc = "fitness"

    if b_est is None or t_est is None:
        return f"Validation complete across {seeds} seeds; insufficient evaluation episodes to establish comparative estimates."

    direction = "maximize"
    if contract:
        fobj = getattr(contract, "fitness", None) or (contract.get("fitness") if isinstance(contract, dict) else None)
        if fobj:
            direction = getattr(fobj, "direction", None) or (fobj.get("direction") if isinstance(fobj, dict) else None) or "maximize"

    # A percentage only means something when both values sit on the same positive scale;
    # against a zero or negative baseline (e.g. -0.54 flips) report the absolute gap instead.
    if b_est > 1e-6 and t_est >= 0:
        rel_pct = (t_est - b_est) / b_est * 100.0
        sign_rel = f"{'+' if rel_pct >= 0 else ''}{rel_pct:.1f}%"
    else:
        sign_rel = f"{t_est - b_est:+.2f}"

    if ci and ci.get("lower") is not None and ci.get("upper") is not None:
        ci_str = f"95% CI [{ci['lower']:+.2f}, {ci['upper']:+.2f}]"
        better = ci["lower"] > 0 if direction == "maximize" else ci["upper"] < 0
        worse = ci["upper"] < 0 if direction == "maximize" else ci["lower"] > 0
        if better:
            return f"Forge reward beat the default reward on {fitness_desc}: {t_est:.2f} vs {b_est:.2f} ({sign_rel}, {ci_str}, {seeds} seeds each)."
        elif worse:
            return f"Forge reward underperformed default reward on {fitness_desc}: {t_est:.2f} vs {b_est:.2f} ({sign_rel}, {ci_str}, {seeds} seeds each)."
        else:
            return f"Forge reward showed no statistically significant difference vs default on {fitness_desc}: {t_est:.2f} vs {b_est:.2f} ({sign_rel}, {ci_str}, {seeds} seeds each)."

    return f"Forge reward achieved {t_est:.2f} vs {b_est:.2f} default on {fitness_desc} across {seeds} seeds."


def winner_caveats(best: Optional[Any], direction: str, random_baseline: Optional[float]) -> List[str]:
    """Plain warnings about a winner that was flagged or does not beat random play."""
    if best is None:
        return []
    notes = []
    high = [f.code for f in (best.flags or []) if f.severity == "high"]
    if high:
        notes.append(f"Warning: the winning candidate was flagged ({', '.join(high)}); every candidate had a serious flag.")
    score = best.score
    if score is not None and random_baseline is not None:
        beats = score > random_baseline if direction != "minimize" else score < random_baseline
        if not beats:
            notes.append(f"Warning: the winner's fitness ({score:.2f}) is not better than random actions ({random_baseline:.2f}).")
    return notes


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
    caveats = winner_caveats(best_candidate, direction, (forge.settings or {}).get("random_baseline_fitness"))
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
            lines.extend(_robustness_table("Default-reward baseline, validation runs", rb.get("baseline_validation")))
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
        "## 3. Multi-Seed Validation vs Baseline",
        "",
    ])

    if validation and validation.get("comparison"):
        comp = validation["comparison"] or {}
        base = validation.get("baseline") or {}
        treat = validation.get("treatment") or {}
        b_seeds = base.get("independent_training_runs", "—")
        t_seeds = treat.get("independent_training_runs", "—")
        lines.extend([
            f"| Arm | Policy / Reward | Mean Fitness | 95% CI | Seeds |",
            "|---|---|---|---|---|",
            f"| **Baseline** | Default environment reward | {_fmt_num(base.get('estimate'))} | {_fmt_ci(base.get('confidence_interval'))} | {b_seeds} |",
            f"| **Forge Winner** | {best.get('label', 'Discovered reward')} | {_fmt_num(treat.get('estimate'))} | {_fmt_ci(treat.get('confidence_interval'))} | {t_seeds} |",
            "",
            f"**Paired difference (winner − baseline):** {_fmt_num(comp.get('estimate'), 2)} "
            f"(95% CI {_fmt_ci(comp.get('confidence_interval'), signed=True)}, "
            f"{comp.get('paired_training_seeds', 0)} paired seeds)",
            "",
        ])
        finalists = treat.get("finalists") or []
        if len(finalists) > 1:
            parts = ", ".join(
                f"{f.get('label')} {_fmt_num(f.get('validation_estimate'))} (search {_fmt_num(f.get('search_score'))})"
                for f in finalists
            )
            lines.extend([f"**Finalists re-tested on fresh seeds:** {parts}. The winner is the best on validation.", ""])
        outcome = validation_outcome(validation, fitness.get("direction", "maximize"))
        summary = {
            "better": "The Forge reward beat the default reward; the confidence interval excludes zero.",
            "worse": "The Forge reward did worse than the default reward; the confidence interval excludes zero.",
            "no_difference": "No statistically significant difference: the confidence interval includes zero.",
            "inconclusive": f"Inconclusive: {comp.get('reason') or 'a paired comparison could not be computed.'}",
        }.get(outcome, "Validation pending.")
        claim = "claim-ready" if comp.get("claim_ready") else "exploratory (not claim-ready)"
        lines.append(f"**Outcome Summary:** {summary} Evidence level: {claim}.")
        lines.append("")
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
