#!/usr/bin/env python3
"""Generate frontend/src/lib/gpu-landing-data.json from the GPU catalog + bench summary.

Counts come from backend/configs/gpu/gpu_env_catalog.json; throughput only from
backend/configs/gpu/bench_phase0_summary.json (the measured gflow jobs 78-81 results,
see .claude/plans/workstation/bench-results.md). Nothing is typed by hand.
Usage: python backend/scripts/gen_gpu_landing_data.py
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "backend" / "configs" / "gpu"
LABELS = {"brax": "Brax classics", "locomotion": "Playground locomotion",
          "manipulation": "Playground manipulation", "dm_control_suite": "dm_control suite"}

cat = json.loads((CFG / "gpu_env_catalog.json").read_text())
bench = json.loads((CFG / "bench_phase0_summary.json").read_text())
counts = collections.Counter(e["group"] for e in cat["envs"])
suites = [{"id": g, "label": LABELS.get(g, g), "count": n} for g, n in counts.items()]
rows = []
for key, pts in bench["throughput"].items():
    top = max(pts, key=lambda p: p["num_envs"])
    rows.append({"env": key.split(":", 1)[1], "suite": key.split(":", 1)[0], "num_envs": top["num_envs"],
                 "steps_per_s": top["steps_per_s"], "peak_vram_mb": top["peak_vram_mb"]})
out = {
    "total": len(cat["envs"]), "suites": suites,
    "catalog_source": "backend/configs/gpu/gpu_env_catalog.json",
    "bench": {"gpu": bench["gpu"], "source": bench["source"], "rows": rows,
              "note": "Random-action stepping with auto-reset, episode_length 1000; not training speed."},
}
dest = ROOT / "frontend" / "src" / "lib" / "gpu-landing-data.json"
dest.write_text(json.dumps(out, indent=2) + "\n")
print("wrote", dest)
