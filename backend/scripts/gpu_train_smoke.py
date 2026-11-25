#!/usr/bin/env python
"""End-to-end GPU backend smoke test through the main-venv backend API (submit via gflow, never run bare).

Trains with training.backends.brax_mjx.BraxMJXBackend (-> JAX worker subprocess in venv-jax, real GPU):
  hopper    Brax hopper, custom reward via state["..."] expressions (+ Gymnasium Hopper-v5 twin evaluation)
  humanoid  Brax humanoid, default reward
  go1       Playground Go1JoystickFlatTerrain, default reward (Playground tuned PPO config)
  cheetah   Playground (dm_control) CheetahRun, default reward
and checks: artifacts exist, eval returns are finite, the eval mp4 is non-empty, VRAM returns to baseline after each
worker exits, the GPU lock is free afterwards. Writes backend/logs/gpu-smoke/<tag>/summary.json.

    scripts/run_gpu_train_smoke.sh --tag smoke1 [--cases hopper humanoid go1 cheetah] [--scale 1.0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from training.backends import brax_mjx as bm  # noqa: E402
from rewards.policy_manager import RewardPolicy, RewardRule  # noqa: E402

# (env, base budget in env steps, custom reward)
CASES = {
    "hopper": dict(env="Brax-Hopper", steps=10_000_000, twin="Hopper-v5", reward=[
        ("forward", 'state["forward_vel"]', 1.0), ("upright", '-abs(state["torso_pitch"])', 0.5),
        ("height", 'clip(state["torso_z"], 0, 1.3) - 1.0', 1.0)]),
    "humanoid": dict(env="Brax-Humanoid", steps=15_000_000, twin="Humanoid-v5", reward=None),
    "go1": dict(env="Playground-Go1JoystickFlatTerrain", steps=20_000_000, twin=None, reward=None),
    "cheetah": dict(env="Playground-CheetahRun", steps=20_000_000, twin=None, reward=None),
}


def vram_used_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        return int(out)
    except Exception:
        return None


def make_policy(case: dict) -> RewardPolicy | None:
    if not case["reward"]:
        return None
    rules = [RewardRule(id=f"r{i}", observation="", condition="Expression", name=n, expression=e, reward=w)
             for i, (n, e, w) in enumerate(case["reward"])]
    return RewardPolicy(id="smoke", name="smoke", environment_id=case["env"], rules=rules, base_reward_mode="add")


def run_case(name: str, case: dict, out_root: Path, scale: float, seed: int) -> dict:
    steps = int(case["steps"] * scale)
    policy = make_policy(case)
    updates = []

    def on_progress(msg: str):
        d = json.loads(msg)["data"]
        updates.append((d["current_timestep"], d["average_reward"], d.get("steps_per_second")))
        print(f"[{name}] step {d['current_timestep']:>10,} / {d['total_timesteps']:,} reward {d['average_reward']:.2f} "
              f"elapsed {d['elapsed_time_seconds']}s sps {d.get('steps_per_second')}", flush=True)

    before = vram_used_mb()
    t0 = time.time()
    res = bm.BraxMJXBackend().train(environment_id=case["env"], algorithm="PPO", reward_policy=policy,
                                    total_timesteps=steps, seed=seed, output_dir=str(out_root / name),
                                    progress_callback=on_progress, session_id=f"smoke-{name}",
                                    eval_seeds=[42, 43, 44, 45, 46], eval_horizon=1000, num_evals=8,
                                    timeout_s=3000, compute={"lock_timeout_s": 600})
    wall = time.time() - t0
    time.sleep(3)
    after = vram_used_mb()
    r = res["result"]
    row = {"case": name, "env": case["env"], "timesteps": r["training"]["timesteps_done"],
           "train_wall_s": r["training"]["wall_clock_s"], "steps_per_s": r["training"]["steps_per_s"],
           "total_job_wall_s": round(wall, 1), "peak_vram_mb": r["training"]["peak_vram_mb"],
           "num_envs": r["provenance"]["num_envs"], "params_source": r["provenance"]["ppo_params_source"],
           "mean_return_native": r["eval"]["mean_return_native"], "std_return_native": r["eval"]["std_return_native"],
           "mean_return_shaped": r["eval"]["mean_return_shaped"], "mean_length": r["eval"]["mean_length"],
           "termination_rate": r["eval"]["termination_rate"], "episodes": r["eval"]["episodes"],
           "curve": [(c["step"], c.get("eval/episode_reward")) for c in r["training"]["curve"]],
           "video": r.get("video"), "numpy_policy_max_diff": r["numpy_policy"]["max_abs_diff_vs_jax"],
           "gpu": r["provenance"]["gpu"], "vram_before_mb": before, "vram_after_mb": after,
           "progress_updates": len(updates), "result_path": res["result_path"]}
    if case["twin"]:
        try:
            tw = bm.twin_evaluation(res, case["twin"], seeds=[42, 43, 44, 45, 46], max_steps=1000,
                                    reward_policy=None)
            if tw.get("available"):
                ev = tw["evaluation"]
                row["twin"] = {"available": True, "env": case["twin"], "parity": tw["parity"],
                               "mean_return_env": ev["env_return_mean"], "episode_length_mean": ev["episode_length_mean"],
                               "termination_rate": ev["termination_rate"],
                               "episodes": [{k: e[k] for k in ("seed", "return_env", "length", "terminated")}
                                            for e in ev["episodes"]]}
            else:
                row["twin"] = {"available": False, "reason": tw["reason"], "parity": tw["parity"]}
        except Exception as e:  # noqa: BLE001
            row["twin"] = {"available": False, "reason": f"{type(e).__name__}: {e}"}
    # checks
    checks = {
        "artifacts": all(Path(p).is_file() for p in res["result"]["artifacts"].values()),
        "finite_returns": all(abs(e["return_native"]) < 1e9 for e in r["eval"]["episodes"]),
        "video_nonempty": bool(res["video_path"]) and Path(res["video_path"]).stat().st_size > 1000,
        "numpy_export_matches_jax": r["numpy_policy"]["max_abs_diff_vs_jax"] < 2e-2,
        "progress_streamed": len(updates) >= 2,
        "vram_freed": (before is None or after is None) or after <= before + 300,
    }
    row["checks"] = checks
    row["ok"] = all(checks.values())
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every step budget")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out_root = BACKEND / "logs" / "gpu-smoke" / a.tag
    out_root.mkdir(parents=True, exist_ok=True)
    from forge.gpu_lock import GPULock
    rows, failed = [], False
    for name in a.cases:
        print(f"===== {name}: {CASES[name]['env']}", flush=True)
        try:
            row = run_case(name, CASES[name], out_root, a.scale, a.seed)
        except Exception as e:  # noqa: BLE001
            row = {"case": name, "env": CASES[name]["env"], "ok": False, "error": f"{type(e).__name__}: {e}"}
        print(json.dumps({k: v for k, v in row.items() if k not in ("episodes", "curve")}, default=str), flush=True)
        rows.append(row)
        failed |= not row["ok"]
        (out_root / "summary.json").write_text(json.dumps(rows, indent=2, default=str))
    GPULock().acquire(shared=False, timeout=5, what="smoke post-check").release()   # lock must be free again
    print("SUMMARY", "FAILED" if failed else "PASSED", out_root / "summary.json", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
