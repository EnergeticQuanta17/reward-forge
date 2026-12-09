"""Physics side of the coach: reads one JSON request per stdin line, trains up to N dogs, answers 'COACH {json}'.
request: {"rewards": [terms...], "goals": [gid...], "steps": int, "seed": int, "save": path|null, "nofall": [0/1..]}"""
import json, os, sys, traceback
sys.path.insert(0, os.getcwd())
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
from gpu_worker.common import configure_xla_env, install_brax_jax_shims
configure_xla_env(True)
import numpy as np
install_brax_jax_shims()
from experiments.coach.goals import score
from experiments.coach.population import Population
from experiments.coach.vm import compile_reward


def say(o):
    sys.stdout.write("\nCOACH " + json.dumps(o) + "\n"); sys.stdout.flush()


P = Population(n=int(os.environ.get("COACH_N", 16)), m=int(os.environ.get("COACH_M", 512)))
say({"ready": True, "n": P.n})
for line in sys.stdin:
    try:
        q = json.loads(line)
        progs = [compile_reward(t) for t in q["rewards"]]
        r = P.run(progs, int(q["steps"]), int(q.get("seed", 0)), nofall=q.get("nofall"))
        k = len(progs)
        sc = [score(g, r["feat"][i], r["alive"][i]) if g else None for i, g in enumerate(q.get("goals") or [None] * k)]
        if q.get("save"):
            os.makedirs(os.path.dirname(q["save"]), exist_ok=True)
            np.savez_compressed(q["save"], qpos=r["qpos"][:k, :2].astype(np.float32), alive=r["alive"][:k, :2].astype(np.int8))
        say({"scores": sc, "survive": [float(r["alive"][i][:, -1].mean()) for i in range(k)],
             "train_s": round(r["train_s"], 2), "eval_s": round(r["eval_s"], 2), "steps": r["steps"]})
    except Exception as e:
        traceback.print_exc()
        say({"error": f"{type(e).__name__}: {e}"})
