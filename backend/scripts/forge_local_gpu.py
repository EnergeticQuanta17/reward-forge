"""Drive ONE full Reward Forge through the real app API (uvicorn + RQ + Redis) and export it as a showcase.

Used by scripts/run_gpu_forge_local.sh, which starts the stack with FORGE_LLM_PROVIDER=local. The driver
  1. POST /api/forge/draft  (engine from --engine, default local): the designer drafts the contract,
  2. optionally PATCHes the fitness (--fitness-json) so a forge on another backend measures the same quantity,
  3. POST /start and waits for completion while sampling GET /api/gpu/telemetry every few seconds, logging every
     change of GPU owner (idle / judge = llama-server / training = mjx) with VRAM -> <out>/gpu_timeline.jsonl,
  4. checks report.json (forge_id, environment_id, validation, media) and that the reported numbers equal the rows
     in forge.db, then exports the bundle with scripts/export_showcase.sh (API path, media included),
  5. writes <out>/summary.json (wall times, owner transitions, checks). Nothing is edited or rounded: numbers are
     read back from the API / forge.db exactly as stored.

Exit code 1 when the forge fails or any integrity check fails (the bundle is still exported when the forge
completed, so a poor result can be inspected, but the summary says what failed).
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)[:500]})
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail and not ok else ""), flush=True)
    return bool(ok)


class GpuMonitor(threading.Thread):
    """Samples /api/gpu/telemetry (owner from the flock holder + VRAM) and records every owner change."""

    def __init__(self, base, path, period=3.0):
        super().__init__(daemon=True)
        self.base, self.path, self.period = base, path, period
        self.stop = threading.Event()
        self.transitions = []
        self.status = None   # latest forge status, set by the main loop
        self.peak_mem = 0.0

    def run(self):
        last = None
        with open(self.path, "w") as fh:
            while not self.stop.is_set():
                try:
                    t = requests.get(f"{self.base}/api/gpu/telemetry", timeout=10).json()
                except Exception:
                    time.sleep(self.period)
                    continue
                owner = t.get("owner")
                mem = t.get("memory_used_mb") or 0.0
                self.peak_mem = max(self.peak_mem, mem)
                if owner != last:
                    row = {"t": round(time.time(), 1), "owner": owner, "mem_mb": mem, "forge_status": self.status,
                           "util_pct": t.get("utilization_pct"), "holders": t.get("holders")}
                    self.transitions.append(row)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(f"[gpu] owner {last} -> {owner}  vram={mem:.0f} MB util={t.get('utilization_pct')}% "
                          f"forge={self.status}", flush=True)
                    last = owner
                self.stop.wait(self.period)


def recorded_search_budget(fid):
    """Per-candidate search budget the orchestrator actually used (forge.db halving log), or None if not yet known."""
    try:
        sys.path.insert(0, str(BACKEND))
        from core.config import FORGE_DB_PATH
        con = sqlite3.connect(str(FORGE_DB_PATH))
        row = con.execute("select settings_json from forges where id=?", (fid,)).fetchone()
        con.close()
        gens = ((json.loads(row[0] or "{}") if row else {}).get("halving_log") or {}).get("generations") or []
        return gens[0].get("full_budget_steps") if gens else None
    except Exception:  # noqa: BLE001
        return None


def wait_status(base, fid, want, timeout, mon=None, every=10.0, expect_budget=None):
    """Poll until the forge reaches a wanted status. With expect_budget, cancel the forge as soon as the recorded
    search budget differs from it (forge 239/241 silently trained at 1M instead of the requested 50M)."""
    t0 = time.time()
    budget_checked = expect_budget is None
    f = {}
    last = None
    while time.time() - t0 < timeout:
        try:
            f = requests.get(f"{base}/api/forge/{fid}", timeout=60).json()
        except Exception:
            time.sleep(every)
            continue
        st = (f.get("status"), f.get("current_generation"))
        if mon:
            mon.status = f.get("status")
        if st != last:
            print(f"[forge] {fid} status={f.get('status')} gen={f.get('current_generation')}/"
                  f"{f.get('total_generations')} (+{time.time() - t0:.0f}s)", flush=True)
            last = st
        if not budget_checked:
            got = recorded_search_budget(fid)
            if got is not None:
                budget_checked = True
                if not check("search budget == FORGE_GPU_SEARCH_TIMESTEPS", int(got) == int(expect_budget),
                             f"recorded {got}, requested {expect_budget}"):
                    requests.post(f"{base}/api/forge/{fid}/cancel", timeout=60)
                    f["status"] = "cancelled"
                    return f
        if f.get("status") in want or f.get("status") in ("failed", "cancelled"):
            return f
        time.sleep(every)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8123")
    ap.add_argument("--env", required=True)
    ap.add_argument("--goal", required=True)
    ap.add_argument("--preset", default="quick")
    ap.add_argument("--engine", default="local")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fitness-json", default="", help="JSON file with a FitnessSpec to PATCH onto the drafted contract")
    ap.add_argument("--draft-timeout", type=int, default=3600)
    ap.add_argument("--run-timeout", type=int, default=9000)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--tag", default="")   # consumed by run_gpu_forge_local.sh
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = a.base
    summary = {"env": a.env, "goal": a.goal, "preset": a.preset, "engine": a.engine, "slug": a.slug,
               "gflow_job_id": os.getenv("GFLOW_JOB_ID"), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    mon = GpuMonitor(base, out / "gpu_timeline.jsonl")
    mon.start()
    t_all = time.time()
    fid = None
    try:
        caps = requests.get(f"{base}/api/forge/capabilities", timeout=60).json()
        summary["capabilities_engine"] = (caps.get("engines") or {}).get(a.engine)
        check(f"engine {a.engine} ready", bool((summary["capabilities_engine"] or {}).get("ready", True)),
              summary["capabilities_engine"])
        r = requests.post(f"{base}/api/forge/draft", json={"goal": a.goal, "environment_id": a.env, "preset": a.preset,
                                                           "engine": a.engine, "auto_start": False}, timeout=60)
        if not check("POST /draft", r.status_code == 200, r.text[:400]):
            return finish(summary, mon, t_all, out, 1)
        fid = r.json()["id"]
        summary["forge_id"] = fid
        summary["llm_model"] = r.json().get("llm_model")
        f = wait_status(base, fid, ("awaiting_approval",), a.draft_timeout, mon)
        summary["draft_s"] = round(time.time() - t_all, 1)
        if not check("drafted -> awaiting_approval", f.get("status") == "awaiting_approval",
                     f"{f.get('status')} {f.get('error')}"):
            return finish(summary, mon, t_all, out, 1)
        summary["contract_as_drafted"] = f.get("contract")
        if a.fitness_json:
            fit = json.loads(Path(a.fitness_json).read_text())
            pr = requests.patch(f"{base}/api/forge/{fid}/contract", json={"fitness": fit}, timeout=600)
            check("PATCH fitness (parity)", pr.status_code == 200, pr.text[:600])
            summary["patched_fitness"] = fit
            f = requests.get(f"{base}/api/forge/{fid}", timeout=60).json()
        summary["random_baseline_fitness"] = (f.get("settings") or {}).get("random_baseline_fitness")
        t_run = time.time()
        r = requests.post(f"{base}/api/forge/{fid}/start", timeout=300)
        check("POST /start", r.status_code == 200, r.text[:300])
        req = os.getenv("FORGE_GPU_SEARCH_TIMESTEPS")
        f = wait_status(base, fid, ("completed",), a.run_timeout, mon,
                        expect_budget=int(float(req)) if req and a.env.startswith(("Brax-", "Playground-")) else None)
        summary["search_and_validation_s"] = round(time.time() - t_run, 1)
        summary["status"] = f.get("status")
        summary["error"] = f.get("error")
        if not check("forge completed", f.get("status") == "completed", f"{f.get('status')} {f.get('error')}"):
            for c in f.get("candidates", []):
                print("  cand", c["id"], c["status"], c.get("failure_reason"), flush=True)
            return finish(summary, mon, t_all, out, 1)
        verify_and_export(a, base, fid, f, summary, out)
    except Exception as e:  # noqa: BLE001
        import traceback
        check("driver raised", False, traceback.format_exc()[-800:])
    return finish(summary, mon, t_all, out, 1 if any(not c["ok"] for c in CHECKS) else 0)


def verify_and_export(a, base, fid, f, summary, out):
    rep = requests.get(f"{base}/api/forge/{fid}/report.json", timeout=120)
    if not check("report.json served", rep.status_code == 200, rep.text[:200]):
        return
    rj = rep.json()
    check("report carries forge_id", rj.get("forge_id") == fid, rj.get("forge_id"))
    check("report carries environment_id", rj.get("environment_id") == a.env, rj.get("environment_id"))
    val = rj.get("validation")
    check("report carries validation", bool(val), str(val)[:200])
    best = rj.get("best_candidate") or {}
    summary["best_candidate"] = best.get("id")
    summary["best_score"] = best.get("score")
    summary["headline"] = rj.get("headline")
    summary["validation_outcome"] = rj.get("validation_outcome")
    summary["validation"] = {k: (val or {}).get(k) for k in ("baseline", "treatment", "comparison")}
    ev = [c for c in f.get("candidates", []) if c.get("status") == "evaluated"]
    summary["candidates"] = [{"id": c["id"], "generation": c["generation"], "label": c["label"],
                             "status": c["status"], "score": c.get("score"), "failure": c.get("failure_reason"),
                             "trainer_backend": (c.get("evaluation") or {}).get("trainer_backend"),
                             "training_compute": (c.get("evaluation") or {}).get("training_compute")}
                            for c in f.get("candidates", [])]
    summary["n_evaluated"] = len(ev)
    summary["reflections"] = len(f.get("reflections", []))
    # numbers in the report == rows in forge.db
    try:
        sys.path.insert(0, str(BACKEND))
        from core.config import FORGE_DB_PATH
        con = sqlite3.connect(str(FORGE_DB_PATH))
        check("forge row in forge.db", con.execute("select count(*) from forges where id=?", (fid,)).fetchone()[0] == 1)
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        summary["forge_db"] = str(FORGE_DB_PATH)
        if "forge_candidates" in tables and best.get("id"):
            row = con.execute("select score from forge_candidates where id=? and forge_id=?",
                              (best["id"], fid)).fetchone()
            check("report best score == forge.db score", row is not None and row[0] == best.get("score"),
                  (row, best.get("score")))
            scores = {r[0]: r[1] for r in con.execute("select id, score from forge_candidates where forge_id=?", (fid,))}
            bad = [c["id"] for c in summary["candidates"] if scores.get(c["id"]) != c["score"]]
            check("every candidate score == forge.db", not bad, bad)
        con.close()
    except Exception as e:  # noqa: BLE001
        check("forge.db traceability", False, repr(e))
    if a.no_export:
        return
    target = ROOT / "frontend" / "public" / "showcase" / a.slug
    env = dict(os.environ, API_BASE=base)
    p = subprocess.run([str(ROOT / "scripts" / "export_showcase.sh"), fid, a.slug], capture_output=True, text=True,
                       env=env, timeout=600)
    (out / "export.log").write_text(p.stdout + p.stderr)
    check("export_showcase.sh", p.returncode == 0, p.stderr[-300:])
    media = sorted((target / "media").glob("*")) if (target / "media").is_dir() else []
    summary["media_files"] = [m.name for m in media]
    check("showcase media/ non-empty", len(media) > 0, len(media))
    check("exported report.json matches forge_id",
          (target / "report.json").exists() and json.loads((target / "report.json").read_text()).get("forge_id") == fid)


def finish(summary, mon, t_all, out, rc):
    mon.stop.set()
    mon.join(timeout=10)
    summary["total_wall_s"] = round(time.time() - t_all, 1)
    summary["gpu_owner_transitions"] = mon.transitions
    summary["gpu_peak_vram_mb"] = mon.peak_mem
    summary["checks"] = CHECKS
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    bad = [c for c in CHECKS if not c["ok"]]
    print(f"\nforge {summary.get('forge_id')} status={summary.get('status')} total_wall={summary['total_wall_s']}s "
          f"owner_transitions={len(mon.transitions)} checks failed={len(bad)}", flush=True)
    return rc or (1 if bad else 0)


if __name__ == "__main__":
    sys.path.insert(0, str(BACKEND))
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
