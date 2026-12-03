"""Analyse the Go1 handstand study.

    venv-jax/bin/python experiments/go1_handstand/analyze.py [--root runs/fair/go1_handstand] [--ref expert_default]

Per run (arm x training seed) it reads ``result.json`` (contract fitness, full horizon with termination fill) and
``eval_trace.npz`` and computes an independent, human-defined handstand metric from the recorded trajectories:

* nose_down   = -(world z of the trunk x axis): 1 = trunk pointing straight down, 0 = level.
* inverted    = nose_down >= 0.8 (trunk within ~37 deg of vertical) AND trunk origin height >= 0.30 m.
* hold        = fraction of the FULL horizon spent inverted (0 for every step after termination).
* fall        = the env terminated (front thigh / calf / hip hit the floor, or the trunk flipped).
* success     = no fall AND hold >= 0.5 (inverted for at least half of the 10 s episode).

Statistical unit = TRAINING SEED (eval episodes averaged within a seed first). Per arm: mean +- std (ddof=1);
Welch t-test and Mann-Whitney U (two-sided) of every arm vs the reference arm, Holm-corrected per metric.
Writes ``<root>/analysis.json`` and prints a markdown table.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_fair_bw", HERE.parent / "go1_backwards_fair" / "analyze.py")
_bw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bw)
quat_to_rot, holm, tests = _bw.quat_to_rot, _bw.holm, _bw.tests

# GO1_TASK=footstand: the same metric with the nose pointing UP (stand on the hind legs); "nose_down" then means
# "nose toward the goal direction".
TASK = os.getenv("GO1_TASK", "handstand")
NOSE_SIGN = -1.0 if TASK == "handstand" else 1.0
NOSE_DOWN_MIN = 0.8
# footstand: 0.45 m (keyframe 0.54 m); at 0.30 m knee-walking with an upright trunk (0.34-0.40 m, job 249) counted.
HEIGHT_MIN = 0.30 if TASK == "handstand" else 0.45
SUCCESS_HOLD = 0.5
METRICS = [("fitness", "contract fitness (full horizon)"), ("hold", "fraction of 10 s inverted"),
           ("success", "success rate"), ("fall_rate", "fall rate"), ("nose_down", "mean nose-down (live steps)")]


def episode_metrics(trace) -> list:
    qpos = np.asarray(trace["qpos"], np.float64)
    length, term = np.asarray(trace["length"]), np.asarray(trace["terminated"])
    H = qpos.shape[0] - 1
    out = []
    for k in range(qpos.shape[1]):
        n = int(length[k])
        R = quat_to_rot(qpos[1:n + 1, k, 3:7])
        nose_down = NOSE_SIGN * R[:, 2, 0]
        inv = (nose_down >= NOSE_DOWN_MIN) & (qpos[1:n + 1, k, 2] >= HEIGHT_MIN)
        hold = float(inv.sum() / H)
        fell = bool(term[k])
        out.append({"hold": hold, "fall": fell, "nose_down": float(nose_down.mean()) if n else 0.0,
                    "success": bool((not fell) and hold >= SUCCESS_HOLD), "length": n})
    return out


def load_run(d: Path) -> dict:
    res = json.loads((d / "result.json").read_text())
    eps = episode_metrics(np.load(d / "eval_trace.npz"))
    return {"fitness": (res.get("fitness") or {}).get("mean"),
            "hold": float(np.mean([e["hold"] for e in eps])),
            "success": float(np.mean([e["success"] for e in eps])),
            "fall_rate": float(np.mean([e["fall"] for e in eps])),
            "nose_down": float(np.mean([e["nose_down"] for e in eps])),
            "length": float(np.mean([e["length"] for e in eps])),
            "train_wall_s": res["training"].get("wall_clock_s"), "timesteps_done": res["training"].get("timesteps_done"),
            "video": str(d / "eval.mp4") if (d / "eval.mp4").is_file() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parents[1] / "runs" / "fair" / f"go1_{TASK}"))
    ap.add_argument("--ref", default="expert_default")
    args = ap.parse_args()
    root = Path(args.root)
    arms = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    runs = {a: {d.name[1:]: load_run(d) for d in sorted((root / a).glob("s*"))
                if (d / "result.json").is_file() and (d / "eval_trace.npz").is_file()} for a in arms}
    summary = {}
    for a in arms:
        summary[a] = {"n_seeds": len(runs[a]), "seeds": sorted(runs[a])}
        for key, _ in METRICS:
            v = [x[key] for x in runs[a].values() if x[key] is not None]
            summary[a][key] = {"mean": float(np.mean(v)) if v else None,
                               "std": float(np.std(v, ddof=1)) if len(v) > 1 else None, "values": v}
    comps = {}
    for key, _ in METRICS:
        raw = {a: tests(summary[a][key]["values"], summary[args.ref][key]["values"]) for a in arms
               if a != args.ref and args.ref in summary and summary[a][key]["values"] and summary[args.ref][key]["values"]}
        for t in ("welch_p", "mwu_p"):
            for a, p in holm({a: r[t] for a, r in raw.items() if r[t] is not None}).items():
                raw[a][t + "_holm"] = p
        comps[key] = raw
    out = {"reference_arm": args.ref, "unit": "training seed (eval episodes averaged first)",
           "success_definition": f"no termination and inverted (nose_down >= {NOSE_DOWN_MIN}, trunk z >= {HEIGHT_MIN} m) "
                                 f"for >= {SUCCESS_HOLD:.0%} of the full horizon",
           "per_arm": summary, "comparisons_vs_reference": comps, "per_run": runs}
    if root.is_dir():
        (root / "analysis.json").write_text(json.dumps(out, indent=2))
    f = lambda m: "n/a" if m["mean"] is None else (f"{m['mean']:.3f}" if m["std"] is None else f"{m['mean']:.3f} +- {m['std']:.3f}")
    print("| arm | n | " + " | ".join(l for _, l in METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for a in arms:
        print(f"| {a} | {summary[a]['n_seeds']} | " + " | ".join(f(summary[a][k]) for k, _ in METRICS) + " |")
    g = lambda v: "n/a" if v is None else f"{v:.4f}"
    print(f"\nvs {args.ref} (two-sided, Holm per metric)\n| metric | arm | Welch p (Holm) | MWU p (Holm) |\n|---|---|---|---|")
    for key, _ in METRICS:
        for a, t in comps[key].items():
            print(f"| {key} | {a} | {g(t.get('welch_p_holm'))} | {g(t.get('mwu_p_holm'))} |")


if __name__ == "__main__":
    main()
