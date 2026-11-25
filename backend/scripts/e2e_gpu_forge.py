"""Forge + CPU-regression stages of scripts/e2e_gpu_app.py."""
import os
import sqlite3
import time
from pathlib import Path

import requests

GOAL = {
    "Brax-Hopper": "Hop forward as fast as possible without falling over",
    "Playground-Go1JoystickFlatTerrain": "Walk forward steadily without falling over",
    "CartPole-v1": "Keep the pole balanced near the center of the track",
}


def _wait_forge(base, fid, want, timeout):
    t0 = time.time()
    f = {}
    while time.time() - t0 < timeout:
        f = requests.get(f"{base}/api/forge/{fid}", timeout=60).json()
        if f.get("status") in want or f.get("status") in ("failed", "cancelled"):
            return f
        time.sleep(5)
    return f


def run_forge(base, check, results, env, preset="quick", timeout=3000, engine="fake", tag=None):
    tag = tag or f"forge[{env}]"
    gpu = env.startswith(("Brax-", "Playground-"))
    t0 = time.time()
    r = requests.post(f"{base}/api/forge/draft", json={"goal": GOAL.get(env, "Reach a high score steadily"),
                                                       "environment_id": env, "preset": preset, "engine": engine,
                                                       "auto_start": False}, timeout=60)
    if not check(f"{tag}: POST /draft", r.status_code == 200, r.text[:400]):
        return None
    fid = r.json()["id"]
    f = _wait_forge(base, fid, ("awaiting_approval",), 900)
    if not check(f"{tag}: drafted -> awaiting_approval", f.get("status") == "awaiting_approval",
                 f"{f.get('status')} {f.get('error')}"):
        return fid
    t_draft = time.time() - t0
    baseline = (f.get("settings") or {}).get("random_baseline_fitness")
    check(f"{tag}: random baseline computed", baseline is not None, baseline)
    r = requests.post(f"{base}/api/forge/{fid}/start", timeout=120)
    check(f"{tag}: POST /start", r.status_code == 200, r.text[:300])
    t1 = time.time()
    f = _wait_forge(base, fid, ("completed",), timeout)
    wall = round(time.time() - t1, 1)
    d = {"forge_id": fid, "status": f.get("status"), "error": f.get("error"), "draft_s": round(t_draft, 1),
         "search_and_validation_wall_s": wall, "random_baseline": baseline}
    results["data"][tag] = d
    if not check(f"{tag}: forge completed", f.get("status") == "completed", f"{f.get('status')} {f.get('error')}"):
        for c in f.get("candidates", []):
            print("  cand", c["id"], c["status"], c.get("failure_reason"), c.get("validation_errors"))
        return fid
    cands = f["candidates"]
    ev = [c for c in cands if c["status"] == "evaluated"]
    d["candidates"] = [{"id": c["id"], "gen": c["generation"], "status": c["status"], "score": c.get("score"),
                        "label": c["label"], "failure": c.get("failure_reason")} for c in cands]
    check(f"{tag}: >=3 candidates evaluated", len(ev) >= 3, [(c["id"], c["status"], c.get("failure_reason")) for c in cands])
    check(f"{tag}: reflection stored", len(f.get("reflections", [])) >= 1, len(f.get("reflections", [])))
    gen_max = max(c["generation"] for c in cands)
    check(f"{tag}: ran >=2 generations", gen_max >= 1, gen_max)
    for c in ev:
        e = c.get("evaluation") or {}
        tc = e.get("training_compute") or {}
        pv = e.get("provenance") or {}
        ok = (not gpu) or (e.get("trainer_backend") == "mjx" and {"n_envs", "steps_per_s", "device"} <= set(tc)
              and pv.get("num_envs") and (pv.get("gpu") or {}).get("device") and pv.get("versions"))
        if gpu:
          check(f"{tag}: {c['id']} evaluation carries backend/compute/provenance", ok,
              {"tb": e.get("trainer_backend"), "tc": tc, "pv": list(pv)})
        frames = e.get("keyframe_paths") or e.get("judge_packet_images") or []
        check(f"{tag}: {c['id']} judge frames exist on disk", bool(frames) and all(os.path.exists(p) for p in frames),
              f"{len(frames)} frames, err={e.get('judge_packet_error') or e.get('keyframe_error')}")
        check(f"{tag}: {c['id']} judge verdict + diagnostics", bool(c.get("judge")) and bool(c.get("diagnostics")))
    d["evaluator_of_record"] = sorted({(c.get("evaluation") or {}).get("evaluator_of_record") for c in ev})
    val = f.get("validation")
    check(f"{tag}: validation present", bool(val), str(val)[:200])
    rep = requests.get(f"{base}/api/forge/{fid}/report.json", timeout=60)
    check(f"{tag}: report.json", rep.status_code == 200, rep.text[:200])
    md = requests.get(f"{base}/api/forge/{fid}/report.md", timeout=60)
    check(f"{tag}: report.md mentions forge_id", md.status_code == 200 and fid in md.text)
    if rep.status_code == 200:
        rj = rep.json()
        best = rj.get("best_candidate") or {}
        d["best_candidate"] = best.get("id")
        d["best_score"] = best.get("score")
        d["headline"] = rj.get("headline")
        bev = best.get("evaluation") or {}
        if gpu:
            check(f"{tag}: report best candidate keeps provenance", (bev.get("provenance") or {}).get("num_envs") is not None)
    # traceability: the stored rows in forge.db match the API/report numbers
    try:
        from database.forge_store import ForgeStore
        from core.config import FORGE_DB_PATH as db
        con = sqlite3.connect(str(db))
        row = con.execute("select count(*) from forges where id=?", (fid,)).fetchone()
        cs = {r[0]: r[1] for r in con.execute("select id, score from forge_candidates where forge_id=?", (fid,))} \
            if con.execute("select name from sqlite_master where name='forge_candidates'").fetchone() else {}
        con.close()
        check(f"{tag}: forge row in forge.db", row[0] == 1)
        if cs and d.get("best_candidate"):
            check(f"{tag}: report best score == forge.db score", cs.get(d["best_candidate"]) == d["best_score"],
                  (cs.get(d["best_candidate"]), d["best_score"]))
    except Exception as e:  # noqa: BLE001
        check(f"{tag}: forge.db traceability", False, repr(e))
    sc = requests.get(f"{base}/api/forge/{fid}/showcase", timeout=120)
    check(f"{tag}: showcase bundle", sc.status_code == 200, sc.status_code)
    return fid


def stage_forge(base, check, results):
    for env in os.environ.get("E2E_FORGE_ENVS", "Brax-Hopper").split(","):
        run_forge(base, check, results, env)


def stage_cpu(base, check, results):
    import requests as rq
    body = {"name": "e2e cpu Hopper-v5", "environment": "Hopper-v5", "algorithm": "PPO", "episodes": 5,
            "totalTimesteps": 20000, "seed": 3}
    t0 = time.time()
    r = rq.post(f"{base}/api/jobs", json=body, timeout=60)
    check("cpu: POST /api/jobs Hopper-v5", r.status_code == 200, r.text[:300])
    if r.status_code == 200:
        jid = r.json()["id"]
        j = {}
        while time.time() - t0 < 900:
            j = rq.get(f"{base}/api/jobs/{jid}", timeout=30).json()
            if j.get("status") in ("completed", "failed", "cancelled"):
                break
            time.sleep(3)
        results["data"]["cpu:Hopper-v5"] = {"job_id": jid, "status": j.get("status"), "error": j.get("errorMessage"),
                                            "wall_clock_s": round(time.time() - t0, 1)}
        check("cpu: Hopper-v5 sb3 job completed", j.get("status") == "completed", j.get("errorMessage"))
        sid = j.get("sessionId")
        if sid:
            s = rq.get(f"{base}/sessions/{sid}", timeout=30)
            check("cpu: session in /sessions/<id>", s.status_code == 200)
            check("cpu: not routed to mjx", (s.json().get("hyperparameters") or {}).get("backend") != "mjx")
    run_forge(base, check, results, "CartPole-v1", tag="cpu-forge[CartPole-v1]", timeout=1200)


def stage_ws(base, check, results, ws):
    """Dashboard path: WS start_training for a GPU env with only hyperparameters.num_envs (no total_timesteps)."""
    t0 = time.time()
    sid = f"e2e-ws-{int(t0)}"
    ws.send("start_training", {"session_id": sid, "environment": "Brax-Hopper", "algorithm": "PPO",
                               "hyperparameters": {"num_envs": 512}})
    ok = None
    while time.time() - t0 < 60 and ok is None:
        ok = next((m for m in ws.msgs if m.get("type") == "training_start_success"
                   and m["data"].get("session_id") == sid), None)
        time.sleep(0.5)
    if not check("ws: start_training(Brax-Hopper) -> training_start_success", ok is not None,
                 [m for m in ws.msgs if m.get("type") == "error"][-1:]):
        return
    d = ok["data"]
    check("ws: routed to mjx job with default timesteps from env config", d.get("backend") == "mjx"
          and d.get("total_timesteps") == 6553600 and d.get("job_id"), d)
    j = {}
    while time.time() - t0 < 900:
        j = requests.get(f"{base}/api/jobs/{d['job_id']}", timeout=30).json()
        if j.get("status") in ("completed", "failed", "cancelled"):
            break
        time.sleep(3)
    check("ws: job completed", j.get("status") == "completed", j.get("errorMessage"))
    tu = [m["data"] for m in ws.msgs if m.get("type") == "training_update" and m["data"].get("session_id") == sid]
    check("ws: training_update streamed for the dashboard session", len(tu) >= 2, len(tu))
    check("ws: training_update carries backend/num_envs/steps_per_second",
          any(u.get("backend") == "mjx" and u.get("num_envs") == 512 and u.get("steps_per_second") for u in tu),
          tu[-1:] )
    results["data"]["ws:Brax-Hopper"] = {"job_id": d.get("job_id"), "wall_clock_s": round(time.time() - t0, 1),
                                          "status": j.get("status"), "updates": len(tu)}
