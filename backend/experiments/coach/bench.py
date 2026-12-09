"""Gate 1: compile-once speed, VM == compile_jax, and footstand result reproduced (forge_2b6718d14e67 winner)."""
import json, os, sqlite3, sys, time
sys.path.insert(0, os.getcwd())
from gpu_worker.common import configure_xla_env, install_brax_jax_shims
configure_xla_env(True)
import jax, numpy as np
install_brax_jax_shims()
from experiments.coach.population import Population
from experiments.coach.vm import OFF, compile_reward, NF, run_vm
out = "runs/coach/bench"; os.makedirs(out, exist_ok=True)
db = sqlite3.connect("file:database/forge.db?mode=ro", uri=True)
row = db.execute("select id,terms_json from forge_candidates where forge_id='forge_2b6718d14e67' order by score desc limit 1").fetchone()
terms = json.loads(row[1]); print(row[0], json.dumps(terms))
win = compile_reward(terms)
# VM vs the existing compiler on random features
from rewards.compile_jax import compile_jax
from rewards.state_schema import get_schema
from experiments.coach.vm import VARS
rng = np.random.default_rng(0); F = rng.normal(size=(256, NF)).astype(np.float32)
st = {n: (F[:, OFF[n][0]] if k == 0 else F[:, OFF[n][0]:OFF[n][0] + k]) for n, k in VARS}
tot = 0
for t in terms:
    tot = tot + t["weight"] * np.asarray(compile_jax(t["expression"], schema=get_schema("Playground-Go1Footstand", "mjx"))({"state": st}))
vm = np.asarray(run_vm(win["code"], win["consts"], win["scale"], F)) / 0.02
print("VM_DIFF", float(np.abs(vm - tot).max()), flush=True)
direct = compile_reward([{"expression": '1.0 if (state["forward_vec"][2] >= 0.8 and state["torso_z"] >= 0.45) else 0.0', "weight": 1.0}])
def hold(r):
    f, a = r["feat"], r["alive"]
    return (((f[..., OFF["forward_vec"][0] + 2] >= .8) & (f[..., OFF["torso_z"][0]] >= .45)) * a).mean(-1).mean(-1)
res = {}
N, M = int(os.environ.get("N", 16)), int(os.environ.get("M", 512))
t = time.time(); P = Population(n=N, m=M); print("build", time.time() - t)
for tag, steps, seed in (("compile", 2_000_00, 0), ("speed", 4_000_000, 1), ("foot12", 12_500_000, 2)):
    t = time.time()
    r = P.run([win] * (N // 2) + [direct] * (N // 2), steps, seed, tc=[1] * N)
    h = hold(r)
    res[tag] = dict(wall=time.time() - t, train_s=r["train_s"], eval_s=r["eval_s"], steps=r["steps"], sps=r["steps"] * N / r["train_s"],
                    hold_winner=h[:N // 2].tolist(), hold_direct=h[N // 2:].tolist())
    print("RES", tag, json.dumps(res[tag]), flush=True)
    json.dump(res, open(f"{out}/bench_{N}x{M}.json", "w"), indent=1)
np.savez_compressed(f"{out}/foot12.npz", qpos=r["qpos"][:, 0], alive=r["alive"][:, 0])
t = time.time()
r = P.run([win] * N, int(os.environ.get("LONG", 100_000_000)) if os.environ.get("LONG") else 30_000_000, 3, tc=[1] * N,
          on_chunk=lambda c, n, rr, ts: print(f"GFLOW_PROGRESS {c}/{n}", flush=True))
res["long"] = dict(wall=time.time() - t, steps=r["steps"], hold=hold(r).tolist()); print("RES long", res["long"])
json.dump(res, open(f"{out}/bench_{N}x{M}.json", "w"), indent=1)
