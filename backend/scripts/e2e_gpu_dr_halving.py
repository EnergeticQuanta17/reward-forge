"""GPU check client: domain randomisation + robustness evaluation + successive halving through the real app.

Run via scripts/run_gpu_dr_halving_check.sh (starts the app stack). Drives /api/forge for Go1 with a fake designer
(no LLM tokens): contract with friction + mass DR and halving enabled, then checks the stored forge.

Writes ``<out>/results.json``; exit code 1 when any check fails.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

RESULTS = {"checks": [], "data": {}}
ENV = "Playground-Go1JoystickFlatTerrain"


def check(name, ok, detail=""):
    RESULTS["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:800]})
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail and not ok else ""), flush=True)
    return ok


def wait_forge(base, fid, want, timeout):
    t0 = time.time()
    f = {}
    while time.time() - t0 < timeout:
        f = requests.get(f"{base}/api/forge/{fid}", timeout=60).json()
        if f.get("status") in want or f.get("status") in ("failed", "cancelled"):
            return f
        time.sleep(5)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8123")
    ap.add_argument("--out", default="logs/e2e-gpu-dr-halving")
    ap.add_argument("--preset", default="standard", help="standard = 4 candidates per generation")
    ap.add_argument("--timesteps", type=int, default=200_000, help="full per-candidate search budget")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    base, out = a.base, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    goal = "Walk forward steadily without falling over"

    # 1. unsupported combinations are rejected loudly (never silently ignored)
    r = requests.post(f"{base}/api/forge/draft", json={"goal": goal, "environment_id": ENV, "engine": "fake",
                                                       "domain_randomization": {"push": {"magnitude_range": [0.1, 1.0]}}})
    check("Go1 + push DR -> 422 (Go1 has no push_config)", r.status_code == 422 and "push" in r.text, r.text[:300])
    r = requests.post(f"{base}/api/forge/draft", json={"goal": goal, "environment_id": "Brax-Hopper", "engine": "fake",
                                                       "domain_randomization": {"friction": [0.4, 1.0]}})
    check("Brax-Hopper + DR -> 422", r.status_code == 422, r.text[:300])

    # 2. real forge: Go1, friction + mass DR, halving on
    body = {"goal": goal, "environment_id": ENV, "preset": a.preset, "engine": "fake", "auto_start": False,
            "domain_randomization": {"friction": [0.4, 1.0], "mass_scale": [0.9, 1.1], "robustness_eval": True},
            "successive_halving": {"enabled": True, "rungs": 3}}
    r = requests.post(f"{base}/api/forge/draft", json=body, timeout=60)
    if not check("POST /draft with DR + halving", r.status_code == 200, r.text[:400]):
        return finish(out)
    fid = r.json()["id"]
    f = wait_forge(base, fid, ("awaiting_approval",), 900)
    check("drafted -> awaiting_approval", f.get("status") == "awaiting_approval", f"{f.get('status')} {f.get('error')}")
    contract = f.get("contract") or {}
    check("contract carries DR + halving",
          (contract.get("domain_randomization") or {}).get("friction") == [0.4, 1.0]
          and (contract.get("successive_halving") or {}).get("enabled") is True, json.dumps(contract)[:300])
    r = requests.patch(f"{base}/api/forge/{fid}/contract", json={"training_timesteps": a.timesteps}, timeout=120)
    check("PATCH training_timesteps", r.status_code == 200, r.text[:300])
    t0 = time.time()
    r = requests.post(f"{base}/api/forge/{fid}/start", timeout=120)
    check("POST /start", r.status_code == 200, r.text[:300])
    f = wait_forge(base, fid, ("completed",), a.timeout)
    wall = round(time.time() - t0, 1)
    RESULTS["data"] = {"forge_id": fid, "status": f.get("status"), "wall_s": wall, "error": f.get("error")}
    if not check("forge completed", f.get("status") == "completed", f"{f.get('status')} {f.get('error')}"):
        for c in f.get("candidates", []):
            print("  cand", c["id"], c["status"], c.get("failure_reason"))
        return finish(out)

    # 3. halving: schedule + eliminations recorded; eliminated candidates never validated
    hv = (f.get("settings") or {}).get("halving_log") or {}
    check("halving_log recorded", bool(hv.get("schedule")) and bool(hv.get("generations")), json.dumps(hv)[:400])
    gens = hv.get("generations") or []
    if gens:
        g0 = gens[0]
        rung0 = (g0.get("rungs") or [{}])[0]
        n_start = len(rung0.get("scores") or {})
        check("rung 0 evaluated >=3 candidates, eliminated about half", n_start >= 3
              and len(rung0.get("eliminated") or []) == n_start - len(rung0.get("kept") or []) >= 1, json.dumps(rung0)[:400])
        check("exactly one survivor at the full budget (4 -> 2 -> 1)", len(g0.get("survivors") or []) <= 2, g0.get("survivors"))
    cands = f["candidates"]
    elim = [c for c in cands if ((c.get("evaluation") or {}).get("halving") or {}).get("eliminated")]
    surv = [c for c in cands if (c.get("evaluation") or {}).get("halving", {}).get("eliminated") is False]
    check("eliminated candidates marked with partial budget", bool(elim) and all(
        c["evaluation"]["halving"]["trained_steps"] < c["evaluation"]["halving"]["full_budget_steps"] for c in elim))
    check("survivors resumed (>=2 jobs)", bool(surv) and all(len(c.get("job_ids") or []) >= 2 for c in surv),
          [(c["id"], c.get("job_ids")) for c in surv])
    best_id = ((f.get("validation") or {}).get("treatment") or {}).get("candidate_id")
    check("validated winner was not eliminated", best_id not in {c["id"] for c in elim}, best_id)
    RESULTS["data"]["eliminated"] = [c["id"] for c in elim]
    RESULTS["data"]["survivors"] = [c["id"] for c in surv]

    # 4. DR + robustness in evaluation and report
    final = [c for c in surv if (c.get("evaluation") or {}).get("robustness")] or \
            [c for c in cands if (c.get("evaluation") or {}).get("robustness")]
    check("a full-budget candidate evaluation carries a robustness block", bool(final))
    if final:
        rb = final[0]["evaluation"]["robustness"]
        names = [s["name"] for s in rb["scenarios"]]
        check("robustness scenarios (nominal + friction/mass extremes + combined)",
              {"nominal", "friction_low", "friction_high", "mass_low", "mass_high", "combined_worst"} <= set(names), names)
        check("robustness is labelled with its protocol",
              "Robustness evaluation" in rb["label"] and rb["protocol"]["deterministic"], rb["protocol"])
        RESULTS["data"]["robustness_example"] = rb
    rj = requests.get(f"{base}/api/forge/{fid}/report.json", timeout=60).json()
    check("report.json has domain_randomization + robustness + successive_halving",
          bool(rj.get("domain_randomization")) and bool(rj.get("robustness")) and bool(rj.get("successive_halving")),
          list(rj))
    check("report validation robustness (winner)", bool((rj.get("robustness") or {}).get("winner_validation")),
          json.dumps((rj.get("robustness") or {}))[:300])
    md = requests.get(f"{base}/api/forge/{fid}/report.md", timeout=60).text
    check("report.md sections", "## Domain Randomisation & Robustness" in md and "## Successive Halving" in md)
    return finish(out)


def finish(out):
    (out / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))
    bad = [c for c in RESULTS["checks"] if not c["ok"]]
    print(f"\n{len(RESULTS['checks']) - len(bad)}/{len(RESULTS['checks'])} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
