#!/usr/bin/env python
"""Sweep every GPU catalog env (Brax-* and Playground-*, category mujoco_gpu) through the mjx backend.

For each env, two runs via training.backends.brax_mjx.BraxMJXBackend (same call shape as gpu_train_smoke.py):
  default  default reward, num_envs = config default capped at 2048, ~2M env steps
  custom   a 2-term expression reward ("add" mode) built from the env's forge.stateVariables, ~0.5M env steps
Checks per run: worker exit OK (no exception), eval returns finite, policy_numpy.npz present and non-empty,
eval mp4 present and non-empty. Per-run results are written incrementally to backend/logs/gpu-sweep/results.json.

    scripts/run_gpu_sweep_all.sh [--only id1,id2] [--resume] [--default-steps 2000000] [--custom-steps 500000]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from training.backends import brax_mjx as bm  # noqa: E402
from rewards.policy_manager import RewardPolicy, RewardRule  # noqa: E402

CONFIG_DIR = BACKEND / "configs" / "environments"
RESULTS = BACKEND / "logs" / "gpu-sweep" / "results.json"   # overridable with --results
MAX_NUM_ENVS = 2048
EVAL_SEEDS = [42, 43, 44, 45, 46]
EVAL_HORIZON = 1000
NUM_EVALS = 8
MIN_TIMEOUT_S, MAX_TIMEOUT_S = 600, 1200


def timeout_for(steps: int) -> int:
    """Per-run wall-clock limit: 10 min floor (JIT compile + eval + video), +1 s per 5k steps, 20 min cap.
    Measured throughput of the sweep is 20k-300k env steps/s, so 2M steps normally needs 1-4 min."""
    return int(min(MAX_TIMEOUT_S, max(MIN_TIMEOUT_S, 300 + steps / 5000)))


def load_envs() -> list[dict]:
    """All mujoco_gpu catalog configs, sorted by id."""
    envs = []
    for f in sorted(CONFIG_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("category") == "mujoco_gpu" or d.get("gpu"):
            envs.append(d)
    return sorted(envs, key=lambda d: d["id"])


def custom_reward_terms(cfg: dict) -> list[tuple[str, str, float]]:
    """Two-term reward on two state variables of the env. Scalars are used as-is, vectors via [0]."""
    svs = cfg.get("forge", {}).get("stateVariables", [])
    if len(svs) < 2:
        raise ValueError(f"{cfg['id']} has fewer than 2 state variables")
    # prefer scalar variables first so the terms read naturally; fall back to element 0 of vectors
    ordered = sorted(svs, key=lambda v: 0 if not v.get("shape") else 1)
    picks = []
    for v in ordered[:2]:
        ref = f'state["{v["name"]}"]' if not v.get("shape") else f'state["{v["name"]}"][0]'
        picks.append((v["name"], ref))
    (n1, r1), (n2, r2) = picks
    return [(f"term_{n1}", r1, 1.0), (f"term_{n2}", f"-abs({r2})", 0.5)]


def make_policy(env_id: str, terms: list[tuple[str, str, float]]) -> RewardPolicy:
    rules = [RewardRule(id=f"r{i}", observation="", condition="Expression", name=n, expression=e, reward=w)
             for i, (n, e, w) in enumerate(terms)]
    return RewardPolicy(id="sweep-custom", name="sweep-custom", environment_id=env_id, rules=rules,
                        base_reward_mode="add")


def finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def run_one(cfg: dict, run: str, steps: int, out_root: Path) -> dict:
    env_id = cfg["id"]
    gb = cfg.get("gpu_backend", {})
    num_envs = min(int(gb.get("default_num_envs") or MAX_NUM_ENVS), MAX_NUM_ENVS)
    row = {"env": env_id, "run": run, "num_envs": num_envs, "requested_steps": steps,
           "timeout_s": timeout_for(steps)}
    policy = None
    if run == "custom":
        terms = custom_reward_terms(cfg)
        row["reward_terms"] = [{"name": n, "expression": e, "weight": w} for n, e, w in terms]
        policy = make_policy(env_id, terms)
    t0 = time.time()
    try:
        res = bm.BraxMJXBackend().train(
            environment_id=env_id, algorithm="PPO", reward_policy=policy, total_timesteps=steps, seed=0,
            output_dir=str(out_root / env_id / run), session_id=f"sweep-{env_id}-{run}",
            eval_seeds=EVAL_SEEDS, eval_horizon=EVAL_HORIZON, num_evals=NUM_EVALS, timeout_s=timeout_for(steps),
            compute={"lock_timeout_s": 1800, "num_envs": num_envs})
        r = res["result"]
        ev = r["eval"]
        row["timesteps_done"] = r["training"]["timesteps_done"]
        row["step_budget"] = r["training"].get("step_budget")
        wl = Path(res["output_dir"]) / "worker.log"
        row["worker_log_bytes"] = wl.stat().st_size if wl.is_file() else None
        row["train_wall_s"] = r["training"]["wall_clock_s"]
        row["peak_vram_mb"] = r["training"].get("peak_vram_mb")
        row["eval_mean_return_native"] = ev.get("mean_return_native")
        row["eval_mean_return_shaped"] = ev.get("mean_return_shaped")
        row["eval_episodes"] = len(ev.get("episodes", []))
        checks = {
            "worker_ok": True,
            "finite_returns": bool(ev.get("episodes")) and all(
                finite(e.get("return_native")) and finite(e.get("return_shaped", 0.0)) for e in ev["episodes"]),
            "policy_npz": Path(res["checkpoint_path"]).is_file() and Path(res["checkpoint_path"]).stat().st_size > 0,
            "eval_mp4": bool(res.get("video_path")) and Path(res["video_path"]).is_file()
                        and Path(res["video_path"]).stat().st_size > 1000,
        }
        row["checks"] = checks
        row["status"] = "pass" if all(checks.values()) else "fail"
        if row["status"] == "fail":
            bad = [k for k, v in checks.items() if not v]
            row["error"] = f"checks failed: {', '.join(bad)}"[:300]
    except Exception as e:  # noqa: BLE001 - record and continue with the next env
        row["status"] = "error"
        row["error"] = f"{type(e).__name__}: {e}"[:300]
        row["traceback_tail"] = traceback.format_exc()[-600:]
    row["wall_clock_s"] = round(time.time() - t0, 1)
    return row


def load_results() -> list[dict]:
    try:
        return json.loads(RESULTS.read_text())
    except (OSError, ValueError):
        return []


def save_results(rows: list[dict]) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, indent=2, default=str))
    os.replace(tmp, RESULTS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated env ids to run")
    ap.add_argument("--resume", action="store_true", help="skip (env, run) pairs already passing in results.json")
    ap.add_argument("--default-steps", type=int, default=2_000_000)
    ap.add_argument("--custom-steps", type=int, default=500_000)
    ap.add_argument("--results", default="", help="results json path (default logs/gpu-sweep/results.json); "
                    "runs go to <results dir>/runs")
    ap.add_argument("--runs", default="default,custom", help="subset of default,custom")
    a = ap.parse_args()
    global RESULTS
    if a.results:
        RESULTS = Path(a.results).resolve()

    envs = load_envs()
    if a.only:
        wanted = {s.strip() for s in a.only.split(",") if s.strip()}
        unknown = wanted - {e["id"] for e in envs}
        if unknown:
            print(f"unknown env ids: {sorted(unknown)}", file=sys.stderr)
            return 2
        envs = [e for e in envs if e["id"] in wanted]
    runs = [r for r in a.runs.split(",") if r]
    out_root = RESULTS.parent / "runs"
    out_root.mkdir(parents=True, exist_ok=True)

    rows = load_results()
    passing = {(r["env"], r["run"]) for r in rows if r.get("status") == "pass"}
    print(f"{len(envs)} envs, runs={runs}, resume={a.resume}", flush=True)
    for cfg in envs:
        for run in runs:
            key = (cfg["id"], run)
            if a.resume and key in passing:
                print(f"[skip] {cfg['id']} {run} (already passing)", flush=True)
                continue
            steps = a.default_steps if run == "default" else a.custom_steps
            print(f"===== {cfg['id']} [{run}] steps={steps:,}", flush=True)
            row = run_one(cfg, run, steps, out_root)
            print(json.dumps({k: v for k, v in row.items() if k != "traceback_tail"}, default=str), flush=True)
            # replace any previous record for this (env, run), then persist immediately
            rows = [r for r in rows if (r.get("env"), r.get("run")) != key] + [row]
            save_results(rows)
    selected = {e["id"] for e in envs}
    fails = [r for r in rows if r.get("status") != "pass" and r["env"] in selected and r["run"] in runs]
    print(f"DONE pass={sum(r.get('status') == 'pass' for r in rows)} not_pass={len(fails)} -> {RESULTS}", flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
