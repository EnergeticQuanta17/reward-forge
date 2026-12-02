"""Analyse the Go1 backwards fair-test runs.

    venv-jax/bin/python experiments/go1_backwards_fair/analyze.py [--root runs/fair/go1_backwards]

Per run (arm x training seed) it reads ``result.json`` (contract fitness, full-horizon with termination fill) and
``eval_trace.npz`` and computes an independent, human-defined success metric from the recorded trajectories:

* backward speed  = -(v_world . x_axis_trunk): velocity of the trunk (qvel[0:3], world frame) projected on the trunk's own
  backward direction (the robot spawns with a random yaw, so world -x is meaningless). Averaged over the FULL horizon
  with 0 after a fall/termination.
* fall            = the env terminated, or the trunk up-vector z dropped below 0.5 (tilted > 60 deg) at any live step.
* tilt            = mean over live steps of |roll| + |pitch| of the trunk (rad).
* success         = no fall AND mean backward speed >= 0.5 m/s (episode level).

Statistical unit = TRAINING SEED: eval episodes are averaged within a seed first. Per arm: mean +- std (ddof=1) over
the seeds; Welch t-test and Mann-Whitney U (two-sided) of ``forge_scaled`` vs every other arm, Holm-corrected across
the comparisons of each metric. Writes ``<root>/analysis.json`` and ``<root>/results.json`` (same content) and prints
a markdown table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ["default_cmd1.0", "default_cmd1.5", "fitness_direct", "forge_unscaled", "forge_scaled"]
REF = "forge_scaled"
SUCCESS_SPEED = 0.5
FALL_UPZ = 0.5
METRICS = [("fitness", "contract fitness (full horizon)", "+"),
           ("back_speed", "backward speed m/s (full horizon, 0 after fall)", "+"),
           ("success", "success rate", "+"),
           ("fall_rate", "fall rate", "-"),
           ("tilt", "mean |roll|+|pitch| rad (live steps)", "-")]


def quat_to_rot(q):
    """q (...,4) wxyz -> rotation matrices (...,3,3) (body -> world)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - w * z); R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y); R[..., 2, 1] = 2 * (y * z + w * x); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def episode_metrics(trace) -> list:
    """Per eval episode metrics from an eval_trace.npz (arrays qpos/qvel with horizon+1 rows, row 0 = reset)."""
    qpos, qvel = np.asarray(trace["qpos"], np.float64), np.asarray(trace["qvel"], np.float64)
    length, term = np.asarray(trace["length"]), np.asarray(trace["terminated"])
    H = qpos.shape[0] - 1
    out = []
    for k in range(qpos.shape[1]):
        n = int(length[k])
        R = quat_to_rot(qpos[1:n + 1, k, 3:7])                       # states after each live step
        v = qvel[1:n + 1, k, 0:3]
        back = -np.einsum("ti,ti->t", v, R[:, :, 0])                 # velocity along the trunk's backward axis
        up_z = R[:, 2, 2]
        roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
        pitch = -np.arcsin(np.clip(R[:, 2, 0], -1, 1))
        fell = bool(term[k]) or bool(n > 0 and up_z.min() < FALL_UPZ)
        speed = float(back.sum() / H)                                # 0 for every step after termination
        out.append({"back_speed": speed, "fall": fell, "tilt": float(np.mean(np.abs(roll) + np.abs(pitch))) if n else 0.0,
                    "success": bool((not fell) and speed >= SUCCESS_SPEED), "length": n})
    return out


def load_run(d: Path):
    res = json.loads((d / "result.json").read_text())
    tr = np.load(d / "eval_trace.npz")
    eps = episode_metrics(tr)
    fit = (res.get("fitness") or {}).get("mean")
    return {"fitness": fit,
            "back_speed": float(np.mean([e["back_speed"] for e in eps])),
            "success": float(np.mean([e["success"] for e in eps])),
            "fall_rate": float(np.mean([e["fall"] for e in eps])),
            "tilt": float(np.mean([e["tilt"] for e in eps])),
            "length": float(np.mean([e["length"] for e in eps])),
            "peak_vram_mb": res["training"].get("peak_vram_mb"), "train_wall_s": res["training"].get("wall_clock_s"),
            "timesteps_done": res["training"].get("timesteps_done"),
            "protocol": (res.get("fitness") or {}).get("protocol")}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def tests(a, b):
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"welch_p": None, "mwu_p": None}
    if np.ptp(np.concatenate([a, b])) == 0:
        return {"welch_p": 1.0, "mwu_p": 1.0}
    w = stats.ttest_ind(a, b, equal_var=False).pvalue
    try:
        u = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    except ValueError:
        u = 1.0
    return {"welch_p": float(w), "mwu_p": float(u)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parents[1] / "runs" / "fair" / "go1_backwards"))
    args = ap.parse_args()
    root = Path(args.root)
    runs = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for d in sorted((root / arm).glob("s*")) if (root / arm).is_dir() else []:
            if (d / "result.json").is_file() and (d / "eval_trace.npz").is_file():
                runs[arm][d.name[1:]] = load_run(d)
    summary = {}
    for arm in ARMS:
        r = runs[arm]
        summary[arm] = {"n_seeds": len(r), "seeds": sorted(r)}
        for key, _, _ in METRICS:
            vals = [x[key] for x in r.values() if x[key] is not None]
            summary[arm][key] = {"mean": float(np.mean(vals)) if vals else None,
                                 "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None, "values": vals}
    comparisons = {}
    for key, _, _ in METRICS:
        raw = {}
        for arm in ARMS:
            if arm == REF or not summary[arm][key]["values"] or not summary[REF][key]["values"]:
                continue
            raw[arm] = tests(summary[REF][key]["values"], summary[arm][key]["values"])
        for tname in ("welch_p", "mwu_p"):
            adj = holm({a: t[tname] for a, t in raw.items() if t[tname] is not None})
            for a, p in adj.items():
                raw[a][tname + "_holm"] = p
        comparisons[key] = raw
    out = {"reference_arm": REF, "success_definition": f"no fall and mean backward speed >= {SUCCESS_SPEED} m/s over the "
           f"full horizon; fall = terminated or up_z < {FALL_UPZ}", "unit": "training seed (eval episodes averaged first)",
           "per_arm": summary, "comparisons_vs_reference": comparisons, "per_run": runs}
    (root / "results.json").write_text(json.dumps(out, indent=2))
    (root / "analysis.json").write_text(json.dumps(out, indent=2))

    f = lambda m: "n/a" if m["mean"] is None else (f"{m['mean']:.3f}" if m["std"] is None else f"{m['mean']:.3f} +- {m['std']:.3f}")
    print(f"| arm | n | " + " | ".join(lbl for _, lbl, _ in METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for arm in ARMS:
        print(f"| {arm} | {summary[arm]['n_seeds']} | " + " | ".join(f(summary[arm][k]) for k, _, _ in METRICS) + " |")
    print(f"\n{REF} vs other arms (two-sided; Holm across the {len(ARMS) - 1} comparisons per metric)")
    print("| metric | arm | Welch p | Welch p (Holm) | MWU p | MWU p (Holm) |")
    print("|---|---|---|---|---|---|")
    g = lambda v: "n/a" if v is None else f"{v:.4f}"
    for key, _, _ in METRICS:
        for arm, t in comparisons[key].items():
            print(f"| {key} | {arm} | {g(t['welch_p'])} | {g(t.get('welch_p_holm'))} | {g(t['mwu_p'])} | {g(t.get('mwu_p_holm'))} |")
    print(f"\nwrote {root / 'results.json'}")


if __name__ == "__main__":
    main()
