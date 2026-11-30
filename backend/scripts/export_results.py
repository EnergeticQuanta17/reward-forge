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
        t, b = _arm(rep, "treatment"), _arm(rep, "baseline")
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
            "claim_ready": bool(t["claim_ready"]) if t["claim_ready"] is not None else False,
            "flagged_candidates": len(flagged) if isinstance(flagged, list) else flagged,
            "headline": rep.get("headline"),
        })
    return {
        "source": "backend/database/forge.db",
        "generator": "backend/scripts/export_results.py",
        "excluded_test_fixtures": fixtures,
        "note": ("Exploratory results. 'default_reward' is the environment's built-in reward, which may "
                 "optimise a different objective than the goal; it is a reference, not a tuned control."),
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
