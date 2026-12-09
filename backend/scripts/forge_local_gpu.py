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

Preemption (gflow --preemptible): the driver polls $GFLOW_PREEMPT_FILE (and SIGTERM) between polls. On request it
leaves the forge in its resumable status (never cancels), saves <out>/resume_state.json, and exits 0 with
"preempted": true in summary.preempted-<n>.json. When gflow requeues the job (GFLOW_RESTART_COUNT > 0) the driver
reads resume_state.json and re-attaches to the SAME forge instead of drafting a new one: the backend's
resume_all() restarts running/validating forges and re-attaches to their jobs.

Exit code 1 when the forge fails or any integrity check fails (the bundle is still exported when the forge
completed, so a poor result can be inspected, but the summary says what failed).
"""
import argparse
import json
import os
import signal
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
PREEMPT = threading.Event()     # set by the SIGTERM handler
STATE_NAME = "resume_state.json"


def preempt_requested():
    """gflow asks a preemptible job to stop by creating $GFLOW_PREEMPT_FILE, then sends SIGTERM."""
    pf = os.getenv("GFLOW_PREEMPT_FILE")
    return PREEMPT.is_set() or bool(pf and os.path.exists(pf))


def restart_count():
    try:
        return int(os.getenv("GFLOW_RESTART_COUNT") or 0)
    except ValueError:
        return 0


def save_state(out, **fields):
    """Merge fields into <out>/resume_state.json, atomically (tmp + os.replace)."""
    path = Path(out) / STATE_NAME
    state = load_state(out) or {}
    state.update(fields)
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    os.replace(tmp, path)
    return state


def load_state(out):
    try:
        return json.loads((Path(out) / STATE_NAME).read_text())
    except (OSError, ValueError):
        return None


def progress_line(f, phase="run"):
    """GFLOW_PROGRESS in coarse forge steps: draft (1) + generations (G) + validation (1) + export (1)."""
    gens = int(f.get("total_generations") or 1)
    total = gens + 3
    st = f.get("status")
    if st in ("drafting", None):
        done = 0
    elif st in ("awaiting_approval",) :
        done = 1
    elif st == "validating":
        done = 1 + gens
    elif st == "completed":
        done = 2 + gens
    else:
        done = 1 + min(int(f.get("current_generation") or 0), gens)
    return f"GFLOW_PROGRESS {done}/{total}"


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
        with open(self.path, "a") as fh:   # append: a requeued job keeps the evidence of earlier segments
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
    search budget differs from it (forge 239/241 silently trained at 1M instead of the requested 50M).
    Between polls: print GFLOW_PROGRESS and honour a preemption request (returns {"_preempted": True, ...} with
    the last seen forge dict; the forge itself is left untouched)."""
    t0 = time.time()
    budget_checked = expect_budget is None
    f = {}
    last = None
    while time.time() - t0 < timeout:
        if preempt_requested():
            return {**f, "_preempted": True}
        try:
            f = requests.get(f"{base}/api/forge/{fid}", timeout=60).json()
        except Exception:
            time.sleep(every)
            continue
        print(progress_line(f), flush=True)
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
        # sleep in short slices so a preemption request is noticed within ~1 s
        end = time.time() + every
        while time.time() < end and not preempt_requested():
            time.sleep(min(1.0, max(0.0, end - time.time())))
    return f


def resume_forge(base, out, state, draft_timeout):
    """Re-attach to the forge recorded in resume_state.json after a gflow requeue.

    Returns (action, forge_dict) where action is one of
      "attached"  forge is running/validating (backend resume_all restarted its loop) -> keep waiting,
      "completed" forge already finished -> go to verify/export,
      "start"     forge is awaiting approval -> the caller (re)patches and POSTs /start,
      "redraft"   drafting never finished (draft-phase failure; nothing trained yet) -> caller drafts anew,
      "failed"    forge failed/cancelled/missing,
      "preempted" preempted again while waiting.
    """
    fid = state["forge_id"]
    r = requests.get(f"{base}/api/forge/{fid}", timeout=60)
    if r.status_code != 200:
        check("resume: forge exists", False, f"{fid}: HTTP {r.status_code}")
        return "failed", {}
    f = r.json()
    st = f.get("status")
    print(f"[resume] forge {fid} status={st} phase={state.get('phase')}", flush=True)
    if st == "paused":
        requests.post(f"{base}/api/forge/{fid}/resume", timeout=120)
        return "attached", f
    if st in ("running", "validating"):
        return "attached", f
    if st == "drafting":
        # resume_interrupted_drafts() relaunches the draft thread at app startup
        f = wait_status(base, fid, ("awaiting_approval",), draft_timeout)
        if f.get("_preempted"):
            return "preempted", f
        st = f.get("status")
    if st == "awaiting_approval":
        return "start", f
    if st == "completed":
        return "completed", f
    if state.get("phase") in (None, "drafting") and st in ("failed",):
        return "redraft", f
    return "failed", f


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
    tag = a.tag or out.name
    restart = restart_count()
    state = load_state(out)
    resuming = bool(restart > 0 and state and state.get("forge_id"))
    summary["restart_count"] = restart
    summary["previous_segments"] = sorted(x.name for x in out.glob("summary.preempted-*.json"))
    signal.signal(signal.SIGTERM, lambda *_: PREEMPT.set())
    mon = GpuMonitor(base, out / "gpu_timeline.jsonl")
    mon.start()
    t_all = time.time()
    fid = None
    try:
        caps = requests.get(f"{base}/api/forge/capabilities", timeout=60).json()
        summary["capabilities_engine"] = (caps.get("engines") or {}).get(a.engine)
        check(f"engine {a.engine} ready", bool((summary["capabilities_engine"] or {}).get("ready", True)),
              summary["capabilities_engine"])
        action, f = None, {}
        patched = False
        if resuming:
            fid = state["forge_id"]
            summary.update(resumed=True, forge_id=fid, resumed_phase=state.get("phase"))
            patched = bool(state.get("patched"))
            action, f = resume_forge(base, out, state, a.draft_timeout)
            if action == "preempted":
                return finish_preempted(summary, mon, t_all, out, fid)
            if action == "failed":
                check("resumed forge is resumable", False, f"{fid} status={f.get('status')} {f.get('error')}")
                return finish(summary, mon, t_all, out, 1)
            if action == "redraft":
                print(f"[resume] drafting of {fid} failed before any training; drafting a new forge", flush=True)
                fid, patched = None, False
        if action in (None, "redraft"):
            body = {"goal": a.goal, "environment_id": a.env, "preset": a.preset, "engine": a.engine, "auto_start": False}
            if a.fitness_json:   # the drafting prompt then knows the fitness, milestones and exploit checks (gen 0)
                body["fitness"] = json.loads(Path(a.fitness_json).read_text())
            r = requests.post(f"{base}/api/forge/draft", json=body, timeout=60)
            if not check("POST /draft", r.status_code == 200, r.text[:400]):
                return finish(summary, mon, t_all, out, 1)
            fid = r.json()["id"]
            summary["forge_id"] = fid
            summary["llm_model"] = r.json().get("llm_model")
            save_state(out, forge_id=fid, tag=tag, phase="drafting", patched=False,
                       gflow_job_id=os.getenv("GFLOW_JOB_ID"))
            f = wait_status(base, fid, ("awaiting_approval",), a.draft_timeout, mon)
            if f.get("_preempted"):
                return finish_preempted(summary, mon, t_all, out, fid)
            summary["draft_s"] = round(time.time() - t_all, 1)
            if not check("drafted -> awaiting_approval", f.get("status") == "awaiting_approval",
                         f"{f.get('status')} {f.get('error')}"):
                return finish(summary, mon, t_all, out, 1)
            action = "start"
        summary["contract_as_drafted"] = f.get("contract")
        if action == "start":
            if a.fitness_json and not patched:
                fit = json.loads(Path(a.fitness_json).read_text())
                pr = requests.patch(f"{base}/api/forge/{fid}/contract", json={"fitness": fit}, timeout=600)
                check("PATCH fitness (parity)", pr.status_code == 200, pr.text[:600])
                summary["patched_fitness"] = fit
                f = requests.get(f"{base}/api/forge/{fid}", timeout=60).json()
            save_state(out, phase="drafted", patched=True)
            summary["random_baseline_fitness"] = (f.get("settings") or {}).get("random_baseline_fitness")
            if preempt_requested():
                return finish_preempted(summary, mon, t_all, out, fid)
            # phase is persisted BEFORE /start: if we die in between, resume sees awaiting_approval and starts it
            save_state(out, phase="run")
            r = requests.post(f"{base}/api/forge/{fid}/start", timeout=300)
            check("POST /start", r.status_code == 200, r.text[:300])
        elif action == "completed":
            f = requests.get(f"{base}/api/forge/{fid}", timeout=60).json()
        else:   # attached: the backend's resume_all() already restarted the loop
            save_state(out, phase="run")
        t_run = time.time()
        req = os.getenv("FORGE_GPU_SEARCH_TIMESTEPS")
        f = wait_status(base, fid, ("completed",), a.run_timeout, mon,
                        expect_budget=int(float(req)) if req and a.env.startswith(("Brax-", "Playground-")) else None)
        if f.get("_preempted"):
            return finish_preempted(summary, mon, t_all, out, fid)
        summary["search_and_validation_s"] = round(time.time() - t_run, 1)
        summary["status"] = f.get("status")
        summary["error"] = f.get("error")
        if not check("forge completed", f.get("status") == "completed", f"{f.get('status')} {f.get('error')}"):
            for c in f.get("candidates", []):
                print("  cand", c["id"], c["status"], c.get("failure_reason"), flush=True)
            return finish(summary, mon, t_all, out, 1)
        save_state(out, phase="completed")
        print(progress_line(f), flush=True)
        verify_and_export(a, base, fid, f, summary, out)
        save_state(out, phase="exported")
    except Exception as e:  # noqa: BLE001
        if preempt_requested():   # e.g. uvicorn already got the group SIGTERM and dropped our request
            return finish_preempted(summary, mon, t_all, out, summary.get("forge_id"))
        import traceback
        check("driver raised", False, traceback.format_exc()[-800:])
    return finish(summary, mon, t_all, out, 1 if any(not c["ok"] for c in CHECKS) else 0)


def finish_preempted(summary, mon, t_all, out, fid):
    """Stop politely: the forge stays in its resumable status (we never cancel); exit 0 so gflow requeues us."""
    save_state(out, preempted=True, preempted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    summary["preempted"] = True
    print(f"[preempt] stopping; forge {fid} left resumable, state in {out / STATE_NAME}", flush=True)
    return finish(summary, mon, t_all, out, 0, name=f"summary.preempted-{restart_count()}.json")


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


def finish(summary, mon, t_all, out, rc, name="summary.json"):
    mon.stop.set()
    mon.join(timeout=10)
    summary["total_wall_s"] = round(time.time() - t_all, 1)
    summary["gpu_owner_transitions"] = mon.transitions
    summary["gpu_peak_vram_mb"] = mon.peak_mem
    summary["checks"] = CHECKS
    (out / name).write_text(json.dumps(summary, indent=2, default=str))
    bad = [c for c in CHECKS if not c["ok"]]
    print(f"\nforge {summary.get('forge_id')} status={summary.get('status')} total_wall={summary['total_wall_s']}s "
          f"owner_transitions={len(mon.transitions)} checks failed={len(bad)}", flush=True)
    return rc or (1 if bad else 0)


if __name__ == "__main__":
    sys.path.insert(0, str(BACKEND))
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
