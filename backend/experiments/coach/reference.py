"""Sanity check: can a hand-written reward (by Claude) reach a decent score on every goal? Also the 'hand-written' reference arm."""
import json, os, subprocess, sys
sys.path.insert(0, os.getcwd())
U, STILL = "up_z", "-0.3*(base_lin_vel[0]**2+base_lin_vel[1]**2)"
def V(i, t): return f"exp(-4*(base_lin_vel[{i}]-({t}))**2)"
def W(t): return f"exp(-1.0*(base_ang_vel[2]-({t}))**2)"
LOW, TALL = "-5*abs(torso_z-0.13)", "6*min(torso_z,0.36)"
def paw(*idx): return [(3, f"clip(feet_height[{i}],0,0.15)/0.15") for i in idx] + [(.4, f"feet_contact[{i}]") for i in range(4) if i not in idx]
fw, bk, lf, rt = V(0, .8), V(0, -.8), V(1, .6), V(1, -.6)
R = {
 "tall": [(1, TALL), (1, U), (1, STILL)], "crouch": [(1, LOW), (1, U), (1, STILL)],
 "sit": [(2, "exp(-8*(forward_vec[2]-0.55)**2)"), (.5, "feet_contact[0]+feet_contact[1]"), (1, STILL)],
 "bow": [(2, "exp(-8*(forward_vec[2]+0.45)**2)"), (.5, "feet_contact[2]+feet_contact[3]"), (1, STILL)],
 "beg": [(1, "forward_vec[2]"), (4, "min(torso_z,0.53)")], "handstand": [(1, "-forward_vec[2]"), (4, "min(torso_z,0.5)")],
 "paw_fr": paw(0) + [(1, U), (1, STILL)], "paw_fl": paw(1) + [(1, U), (1, STILL)], "paw_rr": paw(2) + [(1, U), (1, STILL)],
 "diag": paw(0, 3) + [(2, U)], "lean_l": [(2, "min(gravity_body[1],0.45)"), (.5, "min(up_z,0.8)"), (1, STILL)],
 "lean_r": [(2, "min(-gravity_body[1],0.45)"), (.5, "min(up_z,0.8)"), (1, STILL)],
 "walk": [(2, fw), (1, U)], "run": [(1.5, "base_lin_vel[0]"), (1, U)], "back": [(2, bk), (1, U)], "left": [(2, lf), (1, U)], "right": [(2, rt), (1, U)],
 "spin_l": [(1, "min(base_ang_vel[2],3.5)"), (1, U), (1, STILL)], "spin_r": [(1, "min(-base_ang_vel[2],3.5)"), (1, U), (1, STILL)],
 "hop": [(2, "1 if max(feet_contact[0],feet_contact[1],feet_contact[2],feet_contact[3])<0.5 else 0"), (1, U), (1, STILL)],
 "sneak": [(2, fw), (1, LOW), (1, U)], "walk_noseup": [(2, fw), (3, "min(forward_vec[2],0.28)"), (1, U)], "back_nosedown": [(2, bk), (3, "min(-forward_vec[2],0.28)"), (1, U)],
 "spin_l_low": [(1, "min(base_ang_vel[2],3.5)"), (2, LOW), (1, U)], "limp_fr": [(2, fw), (2, "clip(feet_height[0],0,0.12)/0.12"), (1, U)],
 "left_low": [(2, lf), (1, LOW), (1, U)], "bound": [(1, "min(base_lin_vel[0],1.6)"), (1.5, "1 if max(feet_contact[0],feet_contact[1],feet_contact[2],feet_contact[3])<0.5 else 0"), (1, U)],
 "arc": [(2, V(0, .6)), (1, W(1.1)), (1, U)],
 "h_spin_r_low": [(1, "min(-base_ang_vel[2],3.5)"), (2, LOW), (1, U)], "h_limp_rl": [(2, fw), (2, "clip(feet_height[3],0,0.12)/0.12"), (1, U)],
 "h_diag2": paw(1, 2) + [(2, U)], "h_back_low": [(2, bk), (1, LOW), (1, U)], "h_right_noseup": [(2, rt), (3, "min(forward_vec[2],0.28)"), (1, U)],
 "h_walk_lean": [(2, V(0, .6)), (3, "min(-gravity_body[1],0.3)"), (1, U)], "h_run_tall": [(1, "min(base_lin_vel[0],1.7)"), (1, TALL), (1, U)],
 "h_hop_spin": [(1.5, "1 if max(feet_contact[0],feet_contact[1],feet_contact[2],feet_contact[3])<0.5 else 0"), (1, "min(base_ang_vel[2],2.2)"), (1, U)],
 "h_paw_rl": paw(3) + [(1, U), (1, STILL)], "h_back_arc": [(2, V(0, -.6)), (1, W(1.1)), (1, U)],
 "h_three_spin": [(1, "min(-base_ang_vel[2],1.8)"), (2, "clip(feet_height[1],0,0.12)/0.12"), (1, U)],
 "h_low_paw": [(1, LOW), (2, "clip(feet_height[0],0,0.15)/0.15"), (1, U)],
}
if __name__ == "__main__":
    from experiments.coach.goals import ALL
    assert set(R) == set(ALL), set(R) ^ set(ALL)
    N, steps = 16, int(sys.argv[1]) if len(sys.argv) > 1 else 6_000_000
    tag = sys.argv[2] if len(sys.argv) > 2 else "ref"
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out = f"runs/coach/{tag}"; os.makedirs(out, exist_ok=True)
    p = subprocess.Popen(["venv-jax/bin/python", "-u", "experiments/coach/dog_server.py"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, stderr=open(out + "/err.log", "w"), env=dict(os.environ, PYTHONPATH=".", COACH_N=str(N)))
    def read():
        for l in p.stdout:
            if l.startswith("COACH "): return json.loads(l[6:])
        raise SystemExit("server died")
    read(); res = {}
    todo = [(g, s) for s in range(seeds) for g in R]
    for b in range(0, len(todo), N):
        part = todo[b:b + N]
        rw = [[{"weight": w, "expression": e} for w, e in R[g]] for g, _ in part]
        p.stdin.write(json.dumps(dict(rewards=rw, goals=[g for g, _ in part], steps=steps, seed=100 + b, save=f"{out}/b{b:03d}.npz")) + "\n"); p.stdin.flush()
        r = read(); print(r.get("error"), r.get("train_s"), flush=True)
        for (g, s), sc, sv in zip(part, r["scores"], r["survive"]):
            res.setdefault(g, []).append(sc); print(f"{g:16s} {sc:.3f} survive {sv:.2f}", flush=True)
        json.dump(res, open(out + "/scores.json", "w"), indent=1)
        print(f"GFLOW_PROGRESS {b + len(part)}/{len(todo)}", flush=True)
    p.stdin.close()
