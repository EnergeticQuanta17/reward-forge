"""API-driven end-to-end test client for the GPU (mjx) paths of the real app. Run via scripts/e2e_gpu_app.sh.

Stages (``--stages``, comma separated):
  listing  GET /environments: 60 mujoco_gpu envs with backend/gpu fields
  train    POST /api/jobs for GPU envs (RQ -> jobs/gpu_training.py), watch progress over the WebSocket,
           check artifacts and the runs APIs
  forge    full Reward Forge (fake designer/judge) on GPU envs via /api/forge
  cpu      CPU/sb3 regression: a training job on Hopper-v5
Writes ``<out>/results.json``; exit code 1 when any check fails.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import requests

RESULTS = {"checks": [], "data": {}}


def check(name, ok, detail=""):
    RESULTS["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:600]})
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail and not ok else ""), flush=True)
    return ok


class Ws:
    """Collects every WebSocket message in a background thread."""

    def __init__(self, base):
        import threading
        import websockets.sync.client as wsc
        self.msgs = []
        self.conn = wsc.connect(base.replace("http", "ws") + "/ws", max_size=None)
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        try:
            for raw in self.conn:
                try:
                    self.msgs.append(json.loads(raw))
                except ValueError:
                    pass
        except Exception:
            pass

    def send(self, type_, data):
        self.conn.send(json.dumps({"type": type_, "data": data}))

    def of(self, type_):
        return [m for m in self.msgs if m.get("type") == type_]


def wait_job(base, job_id, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = requests.get(f"{base}/api/jobs/{job_id}", timeout=30).json()
        if j.get("status") in ("completed", "failed", "cancelled"):
            return j
        time.sleep(3)
    return {"status": "timeout"}


def stage_listing(base):
    r = requests.get(f"{base}/environments", timeout=60).json()
    envs = r["available_environments"]
    gpu = [e for e in envs if e.get("category") == "mujoco_gpu"]
    check("listing: 60 mujoco_gpu envs", len(gpu) == 60, len(gpu))
    check("listing: backend/gpu fields", all(e.get("backend") == "mjx" and e.get("gpu") is True for e in gpu))
    check("listing: category present", "mujoco_gpu" in r["categories"])
    cpu = [e for e in envs if e.get("category") != "mujoco_gpu"]
    check("listing: CPU envs still listed and not flagged gpu", cpu and not any(e.get("gpu") for e in cpu), len(cpu))
    cap = requests.get(f"{base}/api/forge/capabilities", timeout=30).json()
    RESULTS["data"]["forge_capabilities_supported_envs"] = list(cap.get("supported_envs", {}))
    check("listing: forge capabilities include Brax-Hopper", "Brax-Hopper" in cap.get("supported_envs", {}),
          list(cap.get("supported_envs", {})))


def stage_train(base, ws, cases, out):
    for env, steps, nenvs in cases:
        t0 = time.time()
        body = {"name": f"e2e {env}", "environment": env, "algorithm": "PPO", "episodes": 1, "totalTimesteps": steps,
                "seed": 7, "hyperparameters": {"num_envs": nenvs}, "tags": {"evaluate": "forge", "role": "search",
                                                                              "eval_episodes": "3"}}
        r = requests.post(f"{base}/api/jobs", json=body, timeout=60)
        if not check(f"train[{env}]: POST /api/jobs", r.status_code == 200, r.text[:300]):
            continue
        job = r.json()
        ws.send("start_watching_job", {"job_id": job["id"]})
        j = wait_job(base, job["id"], 1500)
        wall = round(time.time() - t0, 1)
        check(f"train[{env}]: job completed", j.get("status") == "completed", j.get("errorMessage") or j.get("status"))
        upd = [m for m in ws.of("job_updated") if (m.get("data", {}).get("job") or {}).get("id") == job["id"]]
        tu = [m for m in ws.msgs if m.get("type") == "training_update"]
        check(f"train[{env}]: progress streamed over WS (job_updated/training_update)", len(upd) + len(tu) >= 2,
              f"job_updated={len(upd)} training_update={len(tu)}")
        d = {"job_id": job["id"], "status": j.get("status"), "wall_clock_s": wall, "session_id": j.get("sessionId"),
             "model_path": j.get("modelPath"), "video_path": j.get("videoPath"), "error": j.get("errorMessage"),
             "ws_job_updated": len(upd)}
        RESULTS["data"][f"train:{env}"] = d
        if j.get("status") != "completed":
            continue
        sid = j["sessionId"]
        runs = [r_ for r_ in requests.get(f"{base}/loop-traces", timeout=60).json()["runs"] if r_["session_id"] == sid]
        check(f"train[{env}]: run listed in /loop-traces", bool(runs), len(runs))
        sess = requests.get(f"{base}/sessions", timeout=60).json()["sessions"]
        check(f"train[{env}]: session listed in /sessions", any(s.get("session_id") == sid or s.get("id") == sid
                                                              for s in sess))
        gs = requests.get(f"{base}/sessions/{sid}", timeout=60)
        check(f"train[{env}]: GET /sessions/<id>", gs.status_code == 200, gs.text[:200])
        if runs:
            rid = runs[0]["run_id"]
            d["run_id"] = rid
            for fn, ct in (("mjx_result.json", "json"), ("forge_evaluation.json", "json"), ("config.json", "json"),
                           ("metrics.json", "json"), ("manifest.json", "json"), ("policy_numpy.npz", None)):
                a = requests.get(f"{base}/sessions/{sid}/runs/{rid}/artifacts/{fn}", timeout=60)
                check(f"train[{env}]: artifact {fn} served", a.status_code == 200, a.status_code)
                if fn == "forge_evaluation.json" and a.status_code == 200:
                    fe = a.json()
                    d["forge_evaluation_keys"] = sorted(fe)
                    d["evaluator_of_record"] = fe.get("evaluator_of_record")
                    d["fitness_mean"] = fe.get("fitness_mean")
                    d["trainer_backend"] = fe.get("trainer_backend")
                    d["provenance_backend"] = (fe.get("provenance") or {}).get("backend")
                    d["num_envs"] = (fe.get("provenance") or {}).get("num_envs")
                    d["video_url"] = fe.get("video_url")
            v = runs[0].get("video_url") or j.get("videoPath")
            check(f"train[{env}]: eval mp4 recorded", bool(v), v)
            if v:
                vr = requests.get(base + v if v.startswith("/") else v, timeout=60)
                check(f"train[{env}]: eval mp4 downloadable", vr.status_code == 200 and len(vr.content) > 1000,
                      f"{vr.status_code} {len(vr.content)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8123")
    ap.add_argument("--out", default="logs/e2e-gpu-app/local")
    ap.add_argument("--stages", default="listing,train")
    ap.add_argument("--tag", default="")
    ap.add_argument("--train-cases", default="Brax-Hopper:1000000:1024,Playground-Go1JoystickFlatTerrain:1000000:512")
    ap.add_argument("--forge-envs", default="")
    a = ap.parse_args()
    if a.forge_envs:
        import os
        os.environ["E2E_FORGE_ENVS"] = a.forge_envs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = a.stages.split(",")
    ws = Ws(a.base)
    try:
        for st in stages:
            t0 = time.time()
            try:
                if st == "listing":
                    stage_listing(a.base)
                elif st == "train":
                    cases = [(c.split(":")[0], int(c.split(":")[1]), int(c.split(":")[2]))
                             for c in a.train_cases.split(",")]
                    stage_train(a.base, ws, cases, out)
                elif st == "forge":
                    from scripts.e2e_gpu_forge import stage_forge  # noqa: F401
                    stage_forge(a.base, check, RESULTS)
                elif st == "ws":
                    from scripts.e2e_gpu_forge import stage_ws
                    stage_ws(a.base, check, RESULTS, ws)
                elif st == "cpu":
                    from scripts.e2e_gpu_forge import stage_cpu
                    stage_cpu(a.base, check, RESULTS)
            except Exception as e:  # noqa: BLE001
                import traceback
                check(f"stage {st} raised", False, traceback.format_exc()[-500:])
            RESULTS["data"][f"stage_wall_s:{st}"] = round(time.time() - t0, 1)
    finally:
        (out / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))
    bad = [c for c in RESULTS["checks"] if not c["ok"]]
    print(f"\n{len(RESULTS['checks']) - len(bad)} passed, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import os
    rc = main()
    sys.stdout.flush()
    os._exit(rc)   # the websocket reader thread can keep the interpreter alive
