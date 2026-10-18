import json
from typing import Dict, Any, List, Optional
from datetime import datetime

from .models import ForgeRecord, RewardCandidate


def build_report_data(forge: ForgeRecord) -> Dict[str, Any]:
    """Compile comprehensive report data structure from a Forge record."""
    candidates = forge.candidates or []
    evaluated_candidates = [c for c in candidates if c.status == "evaluated" and c.score is not None]
    
    # Sort by score respecting hacking flag penalty
    from .diagnostics import rank_candidates
    direction = forge.contract.fitness.direction if forge.contract else "maximize"
    ranked = rank_candidates(evaluated_candidates, direction=direction)
    best_candidate = ranked[0] if ranked else None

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

    return {
        "forge_id": forge.id,
        "goal": forge.goal,
        "environment_id": forge.environment_id,
        "algorithm_id": forge.algorithm_id,
        "preset": forge.preset,
        "status": forge.status,
        "created_at": forge.created_at,
        "updated_at": forge.updated_at,
        "contract": forge.contract.model_dump() if forge.contract else None,
        "provenance": {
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
    }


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
        "## 1. Goal Contract",
        "",
        f"> **Objective:** {goal}",
        "",
        f"- **Interpretation:** {contract.get('interpretation', 'N/A')}",
        f"- **Ground-Truth Fitness:** `{fitness.get('description', 'N/A')}`",
        f"  - Expression: `{fitness.get('per_step_expression', 'N/A')}`",
        f"  - Aggregate: `{fitness.get('aggregate', 'mean')}` ({fitness.get('direction', 'maximize')})",
        "",
        "## 2. Best Discovered Reward Policy",
        "",
    ]

    if best:
        lines.extend([
            f"### {best.get('label', 'Candidate')} (Generation {best.get('generation', 0)})",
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
        comp = validation["comparison"]
        base = validation.get("baseline") or {}
        treat = validation.get("treatment") or {}
        lines.extend([
            "| Arm | Policy / Reward | Mean Fitness | Success Rate |",
            "|---|---|---|---|",
            f"| **Baseline** | Default Environment Reward | {base.get('mean_fitness', 'N/A')} | {base.get('success_rate', 'N/A')} |",
            f"| **Forge Winner** | {best.get('label', 'Discovered Reward')} | {treat.get('mean_fitness', 'N/A')} | {treat.get('success_rate', 'N/A')} |",
            "",
            f"**Outcome Summary:** {comp.get('summary', 'Treatment validated across multiple random seeds.')}",
            "",
        ])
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
            lines.append(f"- **{fc.get('label')}** (Gen {fc.get('generation')}):")
            for fl in fc.get("flags", []):
                lines.append(f"  - `[{fl.get('severity').upper()}] {fl.get('code')}`: {fl.get('evidence')}")
        lines.append("")
    else:
        lines.append("No reward hacking flags were triggered across search candidates.\n")

    lines.extend([
        "## 5. Provenance",
        "",
        f"- **Prompt Template:** `{report.get('provenance', {}).get('prompt_version', 'forge-v1')}`",
        f"- **LLM Model:** `{report.get('provenance', {}).get('llm_model', 'N/A')}`",
        f"- **Estimated Token Usage:** {report.get('provenance', {}).get('usage', {}).get('total_tokens', 0):,} tokens (${report.get('provenance', {}).get('usage', {}).get('cost_usd', 0.0):.4f})",
        "",
        "---",
        "*Generated automatically by RL Studio — Reward Forge*",
    ])

    return "\n".join(lines)
