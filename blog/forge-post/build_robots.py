"""Pack decimated Go1/G1 meshes + recorded qpos traces into robots.json for the 3D tour page.
Run from backend/:  JAX_PLATFORMS=cpu PYTHONPATH=. venv-jax/bin/python ../blog/forge-post/build_robots.py
Every trace is a recorded test run (first eval episode); sources are stored in robots.json["src"]."""
import base64, glob, json, os, sys
import numpy as np, mujoco

from experiments.coach.frames import model as go1_model
from experiments.coach.reference import R as REF
from gpu_worker.custom_envs.g1_model import load_mj_model
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robots.json")
b64 = lambda a: base64.b64encode(a.tobytes()).decode()

def cluster(v, f, t):
    lo, hi = .0005, .05
    for _ in range(18):
        h = (lo * hi) ** .5; _, inv = np.unique(np.floor(v / h).astype(int), axis=0, return_inverse=True); inv = inv.reshape(-1); g = inv[f]
        g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]; g = g[np.unique(np.sort(g, 1), axis=0, return_index=True)[1]]
        if len(g) > t: lo = h
        else: hi = h; best = (inv, g)
    inv, g = best; k = inv.max() + 1; c = np.bincount(inv, minlength=k)
    return np.stack([np.bincount(inv, v[:, a], k) / c for a in range(3)], 1), g

def robot(m, budget):
    bodies, meshes, idx = [], [], {}
    for b in range(1, m.nbody):
        V, F, n = [], [], 0
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
            if m.geom_contype[g] or m.geom_group[g] == 3: continue
            k = m.geom_dataid[g]; a, c = m.mesh_vertadr[k], m.mesh_vertnum[k]; fa, fc = m.mesh_faceadr[k], m.mesh_facenum[k]
            Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, m.geom_quat[g])
            V.append(m.mesh_vert[a:a+c] @ Rm.reshape(3, 3).T + m.geom_pos[g]); F.append(m.mesh_face[fa:fa+fc] + n); n += c
        mi = -1
        if V:
            v, f = np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32)
            v, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True); f = inv.reshape(-1)[f]
            f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])].astype(np.int32)
            name = m.body(b).name; t = next((x for k, x in budget.items() if k in name), budget[""])
            if len(f) > t: v, f = cluster(v, f, t)
            mi = len(meshes); meshes.append({"v": b64(np.round(v * 10000).astype("<i2")), "f": b64(f.astype("<u2")), "n": len(f)})
        j = m.body_jntadr[b]; hinge = j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        bodies.append({"name": m.body(b).name, "par": int(m.body_parentid[b]) - 1, "pos": m.body_pos[b].round(5).tolist(), "quat": m.body_quat[b].round(6).tolist(),
                       "ax": m.jnt_axis[j].tolist() if hinge else None, "jp": m.jnt_pos[j].tolist() if hinge else None, "q": int(m.jnt_qposadr[j]) if j >= 0 else -1, "mesh": mi})
    return {"bodies": bodies, "meshes": meshes}

T, SRC = {}, {}
def add(key, q, n, src, secs=10.0):
    q = np.asarray(q[:max(int(n), 2)][:int(secs * 50)])[::2].copy()      # 25 fps
    w, x, y, z = q[0, 3:7]; q[:, :2] -= q[0, :2]
    s = np.concatenate([q[:, :3] * 1000, q[:, 3:7] * 32000, q[:, 7:] * 5000], 1)
    T[key] = {"n": len(q), "d": b64(np.clip(np.round(s), -32767, 32767).astype("<i2"))}; SRC[key] = src
def npz(key, p, i=0, **k):
    z = np.load(p); n = z["length"][i]; add(key, z["qpos"][:, i], n if z["terminated"][i] else len(z["qpos"]), os.path.dirname(p), **k)

# footstand forge_2b6718d14e67: match run folders to candidates by their reward terms, stage by seed (42 / 1042 / 2042 / finals)
D = json.load(open(os.path.join(os.path.dirname(OUT), "data.json"))); FG = D["forges"]["forge_2b6718d14e67"]
key = lambda ts: json.dumps([(t["name"], t["expression"], float(t["weight"])) for t in ts])
K = {key(c["terms"]): c["id"] for c in FG["cands"]}
for p in glob.glob("runs/*/*/mjx/job_spec.json"):
    if os.path.getmtime(p) < 1796324000: continue
    s = json.load(open(p))
    if "Footstand" not in s["env_id"]: continue
    d, sd, ts = os.path.dirname(p), s["seed"], s["total_timesteps"]
    cid = K.get(key(s["reward"]["terms"])) if s.get("reward") else None
    if not os.path.exists(d + "/eval_trace.npz"): print("no trace", d); continue
    if cid and ts < 1e8: npz(f"{cid}_r{ {42:1,1042:2,2042:3}[sd] }", d + "/eval_trace.npz")
    elif cid == "g1_1": npz(f"win_{sd}", d + "/eval_trace.npz")
    elif not s.get("reward") and sd == 11: npz("expert", d + "/eval_trace.npz")
npz("headstand", "runs/fair/go1_handstand/fitness_direct/s11/eval_trace.npz")
npz("knee", "runs/fair/go1_footstand/fitness_direct/s11/eval_trace.npz")
npz("handstand", "runs/fair/go1_handstand/forge_eureka/s11/eval_trace.npz")
def ref(k, tag, g):
    i = list(REF).index(g); z = np.load(f"runs/{tag}/b{i//16*16:03d}.npz"); add(k, z["qpos"][i % 16, 0], z["alive"][i % 16, 0].sum(), "runs/" + tag, 6)
ref("hop_belly", "keep/coach_hidden_score_round1", "hop"); ref("hop_face", "keep/coach_hidden_score_round2", "hop")
W = json.load(open("runs/coach/wishes/index.json"))
for k in ("lava", "statue"):
    z = np.load("runs/coach/wishes/" + W[k]["file"]); s = W[k]["slot"]; add(k, z["qpos"][s, 0], z["alive"][s, 0].sum(), "runs/coach/wishes " + k, 6)
G = "runs/g1_handstand/"
npz("g1_fall", G + "failed_job308_ungated_armvel/s11/eval_trace.npz"); npz("g1_kick", G + "G1HandstandV2/s11/eval_trace.npz"); npz("g1_hold", G + "G1HandstandHoldV2/s23/eval_trace.npz")
out = {"go1": robot(go1_model(), {"trunk": 5000, "hip": 1800, "thigh": 2000, "calf": 2000, "": 1500}),
       "g1": robot(load_mj_model("box", 2.0), {"torso": 7000, "pelvis": 2500, "wrist_yaw": 3000, "": 2000}), "t": T, "src": SRC}
json.dump(out, open(OUT, "w"), separators=(",", ":"))
for r in ("go1", "g1"): print(r, sum(x["n"] for x in out[r]["meshes"]), [(b["name"], b["mesh"] >= 0) for b in out[r]["bodies"]][:40])
print({k: v["n"] for k, v in sorted(T.items())}, os.path.getsize(OUT))
