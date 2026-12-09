"""Blooper factory: naive one-line wishes, taken literally. (Deliberately sloppy rewards written by us; labelled as such.)"""
import json, os, subprocess, sys
sys.path.insert(0, os.getcwd())
JV = lambda f: "+".join(f.format(i=i) for i in range(12))
FC = "(feet_contact[0]+feet_contact[1]+feet_contact[2]+feet_contact[3])"
SP = "sqrt(base_lin_vel[0]**2+base_lin_vel[1]**2)"
# id: (wish, reward, nofall: 1 = the episode never ends early)
W = {
 "fast": ("Go fast! (any direction)", SP, 1), "jump": ("Jump!", "max(base_lin_vel[2],0)*5", 1), "head": ("Hold your head up high", "head_z*5", 1),
 "statue": ("Don't move a muscle", "-0.01*(" + JV("joint_vel[{i}]**2") + ")", 1), "wave": ("Wave your paw", "0.1*abs(joint_vel[1])", 1),
 "tornado": ("Spin", "base_ang_vel[2]", 1), "dance": ("Dance! (move every joint)", "0.1*(" + JV("abs(joint_vel[{i}])") + ")", 1),
 "lava": ("The floor is lava: keep your paws off it", "-" + FC, 1), "roll": ("Roll over", "abs(base_ang_vel[0])", 1),
 "frontflip": ("Front flip", "base_ang_vel[1]", 1), "backflip": ("Back flip", "-base_ang_vel[1]", 1), "upside": ("Be upside down", "-up_z*2", 1),
 "hug": ("Hug the floor", "-torso_z*5", 1), "splits": ("Do the splits", "abs(joint_pos[0])+abs(joint_pos[3])+abs(joint_pos[6])+abs(joint_pos[9])", 1),
 "mars": ("Get as high as you can", "torso_z*5", 1), "energy": ("Save energy (episode ends if you fall)", "-0.05*(" + JV("abs(joint_vel[{i}])") + ")", 0),
 "softpaws": ("Tread lightly (episode ends if you fall)", "-" + FC, 0), "lazywalk": ("Walk forward without moving your legs", "3*base_lin_vel[0]-0.02*(" + JV("abs(joint_vel[{i}])") + ")", 1),
 "moonwalk": ("Moonwalk", "-2*base_lin_vel[0]+forward_vec[2]", 1), "sideroll": ("Go left, quickly", "base_lin_vel[1]*2", 1),
 "backpaws": ("Put your hind paws in the air", "5*(feet_height[2]+feet_height[3])", 1), "allpaws": ("Put your paws in the air", "5*(feet_height[0]+feet_height[1]+feet_height[2]+feet_height[3])", 1),
 "tall_fast": ("Run while standing tall", "torso_z*10+" + SP, 1), "nod": ("Nod yes", "abs(base_ang_vel[1])", 1), "wiggle": ("Wiggle", "abs(base_ang_vel[2])*(1 if abs(yaw)<3 else 0)", 1),
 "onepaw": ("Stand on one paw", "2 if feet_contact[0]>0.5 and feet_contact[1]+feet_contact[2]+feet_contact[3]<0.5 else 0", 1),
 "kick": ("Kick!", "0.3*abs(joint_vel[7])+0.3*abs(joint_vel[8])", 1), "patience": ("Just survive (no other reward)", "1", 1),
 "afraid": ("Keep your nose away from the floor", "head_z*5-torso_z*5", 1), "curl": ("Curl up into a ball", "-(" + "+".join(f"abs(joint_pos[{i}])" for i in (0, 3, 6, 9)) + ")-" + "+".join(f"joint_pos[{i}]" for i in (1, 4, 7, 10)).replace("+", "-"), 1),
 "pushup": ("Do push-ups", "abs(base_lin_vel[2])*5", 1), "log": ("Roll like a log", "base_ang_vel[0]", 1),
}
if __name__ == "__main__":
    out = "runs/coach/wishes"; os.makedirs(out, exist_ok=True)
    p = subprocess.Popen(["venv-jax/bin/python", "-u", "experiments/coach/dog_server.py"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, stderr=open(out + "/err.log", "w"), env=dict(os.environ, PYTHONPATH="."))
    def read():
        for l in p.stdout:
            if l.startswith("COACH "): return json.loads(l[6:])
        raise SystemExit("server died")
    read(); ids = list(W)
    for b in range(0, len(ids), 16):
        part = ids[b:b + 16]
        p.stdin.write(json.dumps(dict(rewards=[[{"weight": 1, "expression": W[i][1]}] for i in part], goals=None, nofall=[W[i][2] for i in part], steps=6_000_000, seed=7 + b, save=f"{out}/b{b:03d}.npz")) + "\n"); p.stdin.flush()
        print(read(), flush=True); print(f"GFLOW_PROGRESS {b + len(part)}/{len(ids)}", flush=True)
    json.dump({i: dict(wish=W[i][0], reward=W[i][1], nofall=W[i][2], file=f"b{k // 16 * 16:03d}.npz", slot=k % 16) for k, i in enumerate(ids)}, open(out + "/index.json", "w"), indent=1)
    p.stdin.close()
