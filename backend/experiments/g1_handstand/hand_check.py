"""Hand quality check for a G1 handstand eval trace: wrist chatter and how far the rendered hand sinks into / hovers
over the floor. usage: venv-jax/bin/python experiments/g1_handstand/hand_check.py <run_dir> [<run_dir> ...]"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gpu_worker import envs as E  # noqa: E402


def check(run_dir: Path) -> dict:
    spec = json.loads((run_dir / "spec.json").read_text())
    _, m, _, _, _ = E.load_base_env(spec["env_id"], num_envs=128)
    d = mujoco.MjData(m)
    tr = np.load(run_dir / "eval_trace.npz")
    out = {"run": str(run_dir), "env": spec["env_id"], "seeds": []}
    wr = [m.jnt_qposadr[m.joint(f"{s}_wrist_{j}_joint").id] for s in ("left", "right") for j in ("roll", "pitch", "yaw")]
    hands = []
    for side in ("left", "right"):
        mid = m.mesh(f"{side}_rubber_hand").id
        g = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[i] == mid][0]
        a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        hands.append((g, m.mesh_vert[a:a + k][::20]))
    for s in range(tr["qpos"].shape[1]):
        n = int(tr["length"][s]) + 1
        q = tr["qpos"][:n, s]
        low = []
        for t in range(n):
            d.qpos[:] = q[t]
            mujoco.mj_kinematics(m, d)
            low.append(min((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min() for g, v in hands))
        low = np.array(low) * 100
        dq = np.diff(q[:, wr], axis=0)
        flips = (np.sign(dq[1:]) != np.sign(dq[:-1])).mean()
        out["seeds"].append({"seed": int(tr["seeds"][s]), "frames": n,
                             "hand_lowest_cm_median": round(float(np.median(low)), 2),
                             "hand_lowest_cm_min": round(float(low.min()), 2),
                             "wrist_roll_step_rad_median": round(float(np.median(np.abs(dq[:, [0, 3]]))), 3),
                             "wrist_step_rad_median": round(float(np.median(np.abs(dq))), 3),
                             "wrist_sign_flip_rate": round(float(flips), 2)})
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = check(Path(p))
        print(json.dumps(r, indent=1))
        (Path(p) / "hand_check.json").write_text(json.dumps(r, indent=1))
