#!/usr/bin/env python3
"""Export every completed real forge in forge.db to frontend/src/lib/results-data.json.

Every row carries its forge_id so each number is traceable to forge.db (Results Integrity
Rule). Test fixtures (engine/provider "fake") are excluded and only counted. Losses and
inconclusive runs are included. Nothing is typed by hand.

Usage: python backend/scripts/export_results.py [--db backend/database/forge.db] [--out PATH]
"""
import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Later re-tests of a forge's result. Shown next to the row so an early number is never read without them.
FOLLOW_UPS = {
    "forge_bb1934fe4158": {
        "text": ("Re-tested with 5 fresh seeds per arm. Over all 10 seeds: Forge 0.26, built-in reward 0.18 "
                 "(Welch p=0.59, no clear difference), trained on the score 0.00."),
        "source": "backend/experiments/aloha_peg/revalidate/summary.txt",
    },
}


def _arm(rep, key):
    v = (rep.get("validation") or {}).get(key) or {}
    ci = v.get("confidence_interval") or {}
    return {
        "estimate": v.get("estimate"),
        "ci_lower": ci.get("lower"),
        "ci_upper": ci.get("upper"),
        "training_seeds": v.get("independent_training_runs"),
        "claim_ready": v.get("claim_ready"),
    }


def build(db_path: Path) -> dict:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows, fixtures = [], 0
    for r in con.execute("select * from forges where status='completed' order by created_at"):
        if "fake" in ((r["engine"] or ""), (r["llm_provider"] or "")):
            fixtures += 1
            continue
        rep = json.loads(r["report_json"]) if r["report_json"] else {}
        prov = rep.get("provenance") or {}
        # Newer forges compare against several arms; there "baseline" is the fitness-direct arm, not the
        # environment's reward, so take the environment's reward from baselines["default"].
        arms = (rep.get("validation") or {}).get("baselines") or {}
        t = _arm(rep, "treatment")
        b = _arm({"validation": arms}, "default") if arms else _arm(rep, "baseline")
        direct = _arm({"validation": arms}, "fitness_direct") if arms else None
        flagged = rep.get("flagged_candidates") or []
        rows.append({
            "forge_id": r["id"],
            "goal": r["goal"],
            "environment_id": r["environment_id"],
            "date": (r["created_at"] or "")[:10],
            "preset": r["preset"],
            "llm_provider": r["llm_provider"],
            "llm_model": prov.get("llm_model") or r["llm_model"],
            "candidates_evaluated": rep.get("evaluated_count"),
            "outcome": rep.get("validation_outcome"),
            "forge_reward": t,
            "default_reward": b,
            "default_is_expert": bool((arms.get("default") or {}).get("fair")),
            "fitness_direct": direct,
            "follow_up": FOLLOW_UPS.get(r["id"]),
            # The comparison's verdict, not the Forge arm's own flag (that only says its seeds all finished).
            "claim_ready": bool(((rep.get("validation") or {}).get("comparison") or {}).get("claim_ready")),
            "flagged_candidates": len(flagged) if isinstance(flagged, list) else flagged,
            "headline": rep.get("headline"),
        })
    return {
        "source": "backend/database/forge.db",
        "generator": "backend/scripts/export_results.py",
        "excluded_test_fixtures": fixtures,
        "note": ("Exploratory results. 'default_reward' is the environment's built-in reward. When "
                 "'default_is_expert' is false it may optimise a different objective than the goal and is only a "
                 "reference. 'fitness_direct' trains on the scoring rule itself. 'outcome' compares against the "
                 "fair arms where a run has them, otherwise against the built-in reward."),
        "rows": rows,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "backend" / "database" / "forge.db"))
    ap.add_argument("--out", default=str(ROOT / "frontend" / "src" / "lib" / "results-data.json"))
    a = ap.parse_args()
    data = build(Path(a.db))
    Path(a.out).write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {a.out}: {len(data['rows'])} rows, {data['excluded_test_fixtures']} fixtures excluded")
