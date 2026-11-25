"""Named state schemas for the GPU (``mjx``) backend: Brax/MJX and MuJoCo Playground envs.

Same idea as the Gymnasium schemas in ``state_schema.py`` (reward expressions read
``state["torso_z"]`` instead of ``obs[i]``) but the variables are resolved from the simulator
state (MJX ``Data``: ``qpos``/``qvel``/``xpos``) instead of the observation vector, so they work
for envs whose observation is a dict or has hundreds of dimensions.

Importing this module is cheap and needs neither JAX nor MuJoCo; the extractors import
``jax.numpy`` lazily and only run inside the JAX worker (``backend/gpu_worker``).

Env ids are the app-level catalog ids: ``Brax-Hopper`` ... and ``Playground-<RegistryName>``.
Variable names deliberately mirror the Gymnasium schemas (``torso_z``, ``forward_vel``,
``joint_pos`` ...) so one reward text means the same thing on both backends of a robot.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from .state_schema import StateSchema, StateVar, register_schema

MJX = "mjx"

# (suite, simulator env name) for every Tier A env; catalog id is "Brax-<Name>".
BRAX_ENVS: Dict[str, str] = {
    "Brax-Hopper": "hopper", "Brax-HalfCheetah": "halfcheetah", "Brax-Walker2d": "walker2d",
    "Brax-Ant": "ant", "Brax-Humanoid": "humanoid", "Brax-HumanoidStandup": "humanoidstandup",
}
# Gymnasium v5 twin of each Brax env (same MuJoCo model family) for dual evaluation.
GYM_TWINS: Dict[str, str] = {
    "Brax-Hopper": "Hopper-v5", "Brax-HalfCheetah": "HalfCheetah-v5", "Brax-Walker2d": "Walker2d-v5",
    "Brax-Ant": "Ant-v5", "Brax-Humanoid": "Humanoid-v5", "Brax-HumanoidStandup": "HumanoidStandup-v5",
}


# Brax hopper/walker2d store the rootz slide joint relative to the start pose (qpos[1] = 0 at reset) while the
# Gymnasium models store the absolute height (qpos[1] = 1.25 at reset); Brax's OBSERVATION already uses the absolute
# height, so observations agree. Same physical state:
#   gym_qpos = brax_qpos + TWIN_QPOS_OFFSET ;  gym_obs = brax_obs + TWIN_OBS_SHIFT (empty: layouts agree).
# Verified empirically (torso xpos + observations) by training/backends/numpy_policy.check_obs_parity.
TWIN_QPOS_OFFSET: Dict[str, Dict[int, float]] = {"Hopper-v5": {1: 1.25}, "Walker2d-v5": {1: 1.25}}
TWIN_OBS_SHIFT: Dict[str, Dict[int, float]] = {}


def V(name: str, n: Optional[int], units: str, desc: str) -> StateVar:
    return StateVar(name, () if n is None else (n,), units, desc, source=None)


_X = [
    V("torso_x", None, "m", "Torso x position in the world."),
    V("step_x_velocity", None, "m/s",
      "x velocity of the torso averaged over the last control step (finite difference of x position)."),
]
_QUAT = "Torso orientation quaternion [w, x, y, z]; the world-up component of the torso z axis is 1 - 2*(x^2 + y^2)."

_VARS: Dict[str, List[StateVar]] = {}
_NOTES: Dict[str, str] = {}


def _planar(env_id, joints, jdesc, clip, extra_note=""):
    n = joints
    _VARS[env_id] = [
        V("torso_z", None, "m", "Height of the torso above the ground (HalfCheetah: rootz offset from the start pose)."),
        V("torso_pitch", None, "rad", "Torso pitch angle (0 = upright, positive = leaning forward toward +x)."),
        V("joint_pos", n, "rad", jdesc),
        V("forward_vel", None, "m/s", "Instantaneous x velocity of the torso" + (" (clipped to +-10)." if clip else ".")),
        V("vertical_vel", None, "m/s", "Instantaneous z velocity of the torso" + (" (clipped to +-10)." if clip else ".")),
        V("pitch_rate", None, "rad/s", "Torso pitch angular velocity" + (" (clipped to +-10)." if clip else ".")),
        V("joint_vel", n, "rad/s", "Joint angular velocities, same order as joint_pos" + (" (clipped to +-10)." if clip else ".")),
    ] + _X
    _NOTES[env_id] = extra_note


_planar("Brax-Hopper", 3, "Joint angles [thigh, leg, foot].", True, "Velocities are clipped to [-10, 10] like the Gymnasium obs.")
_planar("Brax-Walker2d", 6, "Joint angles [right thigh, right leg, right foot, left thigh, left leg, left foot].", True,
        "Velocities are clipped to [-10, 10] like the Gymnasium obs.")
_planar("Brax-HalfCheetah", 6, "Joint angles [bthigh, bshin, bfoot, fthigh, fshin, ffoot].", False)


def _free_base(env_id, n_joints, jdesc, with_x=True):
    _VARS[env_id] = [
        V("torso_z", None, "m", "Height of the torso above the ground."),
        V("torso_quat", 4, "", _QUAT),
        V("joint_pos", n_joints, "rad", jdesc),
        V("base_lin_vel", 3, "m/s", "Torso linear velocity [x, y, z] in the world frame."),
        V("base_ang_vel", 3, "rad/s", "Torso angular velocity [x, y, z]."),
        V("joint_vel", n_joints, "rad/s", "Joint angular velocities, same order as joint_pos."),
    ] + (_X if with_x else [])


_free_base("Brax-Ant", 8, "Hip/ankle joint angles [hip1, ankle1, hip2, ankle2, hip3, ankle3, hip4, ankle4].")
_HUM_J = ("Joint angles [abdomen_z, abdomen_y, abdomen_x, right_hip_x, right_hip_z, right_hip_y, right_knee, "
          "left_hip_x, left_hip_z, left_hip_y, left_knee, right_shoulder1, right_shoulder2, right_elbow, "
          "left_shoulder1, left_shoulder2, left_elbow].")
_free_base("Brax-Humanoid", 17, _HUM_J)
_free_base("Brax-HumanoidStandup", 17, _HUM_J)

_LEG = ("Quadruped joint angles, order [FR_hip, FR_thigh, FR_calf, FL_hip, FL_thigh, FL_calf, "
        "RR_hip, RR_thigh, RR_calf, RL_hip, RL_thigh, RL_calf].")
_VARS["Playground-Go1JoystickFlatTerrain"] = [
    V("torso_x", None, "m", "Trunk x position in the world."),
    V("torso_y", None, "m", "Trunk y position in the world."),
    V("torso_z", None, "m", "Trunk height above the ground."),
    V("base_quat", 4, "", "Trunk orientation quaternion [w, x, y, z]."),
    V("up_z", None, "", "World-up component of the trunk z axis (1 = upright, 0 = on its side, <0 = upside down)."),
    V("world_lin_vel", 3, "m/s", "Trunk linear velocity [x, y, z] in the WORLD frame."),
    V("base_lin_vel", 3, "m/s", "Trunk linear velocity [forward, left, up] in the trunk (heading) frame."),
    V("base_ang_vel", 3, "rad/s", "Trunk angular velocity [roll, pitch, yaw rate] in the trunk frame."),
    V("command", 3, "", "Joystick command [forward vel m/s, lateral vel m/s, yaw rate rad/s] the policy is asked to track."),
    V("joint_pos", 12, "rad", _LEG),
    V("joint_vel", 12, "rad/s", "Joint angular velocities, same order as joint_pos."),
]
_NOTES["Playground-Go1JoystickFlatTerrain"] = (
    "Default reward tracks `command`; replace/add terms to change the gait. Control step is 20 ms, episode 1000 steps.")

_G1_J = ("29 actuated joints: left leg [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll], right leg (same 6), "
         "waist [yaw, roll, pitch], left arm [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, "
         "wrist_yaw], right arm (same 7).")
_VARS["Playground-G1JoystickFlatTerrain"] = [
    V("torso_x", None, "m", "Pelvis x position in the world."),
    V("torso_y", None, "m", "Pelvis y position in the world."),
    V("torso_z", None, "m", "Pelvis height above the ground."),
    V("base_quat", 4, "", "Pelvis orientation quaternion [w, x, y, z]."),
    V("up_z", None, "", "World-up component of the pelvis z axis (1 = upright)."),
    V("world_lin_vel", 3, "m/s", "Pelvis linear velocity [x, y, z] in the WORLD frame."),
    V("base_lin_vel", 3, "m/s", "Pelvis linear velocity [forward, left, up] in the pelvis frame."),
    V("base_ang_vel", 3, "rad/s", "Pelvis angular velocity [roll, pitch, yaw rate] in the pelvis frame."),
    V("command", 3, "", "Joystick command [forward vel m/s, lateral vel m/s, yaw rate rad/s]."),
    V("joint_pos", 29, "rad", _G1_J),
    V("joint_vel", 29, "rad/s", "Joint angular velocities, same order as joint_pos."),
]
_NOTES["Playground-G1JoystickFlatTerrain"] = "Control step is 20 ms, episode 1000 steps."

_VARS["Playground-CheetahRun"] = [
    V("torso_x", None, "m", "Torso x position."),
    V("torso_z", None, "m", "Torso height offset (rootz joint, relative to the start pose)."),
    V("torso_pitch", None, "rad", "Torso pitch angle."),
    V("joint_pos", 6, "rad", "Joint angles [bthigh, bshin, bfoot, fthigh, fshin, ffoot]."),
    V("forward_vel", None, "m/s", "x velocity of the torso (dm_control's run reward tracks this, target 10 m/s)."),
    V("vertical_vel", None, "m/s", "z velocity of the torso."),
    V("pitch_rate", None, "rad/s", "Torso pitch angular velocity."),
    V("joint_vel", 6, "rad/s", "Joint angular velocities, same order as joint_pos."),
]
_VARS["Playground-WalkerWalk"] = [
    V("torso_x", None, "m", "Torso x position."),
    V("torso_z", None, "m", "Torso height above the ground."),
    V("torso_pitch", None, "rad", "Torso pitch angle."),
    V("joint_pos", 6, "rad", "Joint angles [right hip, right knee, right ankle, left hip, left knee, left ankle]."),
    V("forward_vel", None, "m/s", "x velocity of the torso."),
    V("vertical_vel", None, "m/s", "z velocity of the torso."),
    V("pitch_rate", None, "rad/s", "Torso pitch angular velocity."),
    V("joint_vel", 6, "rad/s", "Joint angular velocities, same order as joint_pos."),
]
_VARS["Playground-HumanoidWalk"] = [
    V("torso_x", None, "m", "Torso x position."),
    V("torso_y", None, "m", "Torso y position."),
    V("torso_z", None, "m", "Torso height above the ground."),
    V("head_z", None, "m", "Head height above the ground."),
    V("torso_quat", 4, "", _QUAT),
    V("up_z", None, "", "World-up component of the torso z axis (1 = upright)."),
    V("joint_pos", 21, "rad", "21 joint angles (abdomen 3, right leg 6, left leg 6, right arm 3, left arm 3)."),
    V("base_lin_vel", 3, "m/s", "Torso linear velocity [x, y, z] in the world frame."),
    V("base_ang_vel", 3, "rad/s", "Torso angular velocity."),
    V("joint_vel", 21, "rad/s", "Joint angular velocities, same order as joint_pos."),
]
_NOTES["Playground-HumanoidWalk"] = "dm_control humanoid, control step 25 ms; its default walk task rewards upright height and forward speed."

# Envs that have a schema, per suite: used by the catalog ("forge": true).
SCHEMA_ENV_IDS = sorted(_VARS)


def mjx_schema(env_id: str) -> Optional[StateSchema]:
    return _REGISTERED.get(env_id)


_REGISTERED: Dict[str, StateSchema] = {}
for _eid, _vars in _VARS.items():
    _REGISTERED[_eid] = register_schema(StateSchema(_eid, MJX, {v.name: v for v in _vars}, _NOTES.get(_eid, "")))


# ---------------------------------------------------------------------------- extractors (JAX)
# An extractor maps one env's (unbatched) simulator state to {name: array}. They run inside the
# JAX worker under jit/vmap, so they use ``jnp`` only. ``build_extractor(env_id, mj_model)``
# resolves any model-dependent indices (body ids, joint addresses) once, at trace time.

def _quat_up_z(q):
    return 1.0 - 2.0 * (q[..., 1] ** 2 + q[..., 2] ** 2)


def _rot_inv(q, v):
    """Rotate world-frame vector ``v`` into the frame of quaternion ``q`` ([w, x, y, z])."""
    import jax.numpy as jnp
    w, x, y, z = q[0], q[1], q[2], q[3]
    # R(q)^T v  (conjugate rotation)
    qv = jnp.array([-x, -y, -z])
    t = 2.0 * jnp.cross(qv, v)
    return v + w * t + jnp.cross(qv, t)


def build_extractor(env_id: str, mj_model) -> Callable[..., Dict[str, Any]]:
    """Return ``f(data, prev_data=None, info=None, dt=None) -> {name: array}`` for ``env_id``.

    ``data``/``prev_data`` are MJX ``Data`` (or Brax's mjx pipeline state): they expose ``qpos``,
    ``qvel`` and ``xpos``.
    """
    import jax.numpy as jnp

    def _x_vars(d, pd, dt):
        out = {"torso_x": d.qpos[0]}
        if pd is not None and dt:
            out["step_x_velocity"] = (d.qpos[0] - pd.qpos[0]) / dt
        else:
            out["step_x_velocity"] = jnp.zeros_like(d.qpos[0])
        return out

    if env_id in ("Brax-Hopper", "Brax-Walker2d", "Brax-HalfCheetah"):
        clip = env_id != "Brax-HalfCheetah"
        nj = 3 if env_id == "Brax-Hopper" else 6

        def f(data, prev_data=None, info=None, dt=None):
            c = (lambda v: jnp.clip(v, -10.0, 10.0)) if clip else (lambda v: v)
            # absolute torso height (Brax's rootz joint is relative to the start pose; Gymnasium's is absolute)
            tz = data.xpos[1, 2] if env_id != "Brax-HalfCheetah" else data.qpos[1]
            out = {"torso_z": tz, "torso_pitch": data.qpos[2], "joint_pos": data.qpos[3:3 + nj],
                   "forward_vel": c(data.qvel[0]), "vertical_vel": c(data.qvel[1]), "pitch_rate": c(data.qvel[2]),
                   "joint_vel": c(data.qvel[3:3 + nj])}
            out.update(_x_vars(data, prev_data, dt))
            return out
        return f

    if env_id in ("Brax-Ant", "Brax-Humanoid", "Brax-HumanoidStandup"):
        nj = 8 if env_id == "Brax-Ant" else 17

        def f(data, prev_data=None, info=None, dt=None):
            out = {"torso_z": data.qpos[2], "torso_quat": data.qpos[3:7], "joint_pos": data.qpos[7:7 + nj],
                   "base_lin_vel": data.qvel[0:3], "base_ang_vel": data.qvel[3:6], "joint_vel": data.qvel[6:6 + nj]}
            out.update(_x_vars(data, prev_data, dt))
            return out
        return f

    if env_id in ("Playground-Go1JoystickFlatTerrain", "Playground-G1JoystickFlatTerrain"):
        nj = 12 if "Go1" in env_id else 29

        def f(data, prev_data=None, info=None, dt=None):
            q = data.qpos[3:7]
            cmd = info["command"] if isinstance(info, dict) and "command" in info else jnp.zeros(3)
            return {"torso_x": data.qpos[0], "torso_y": data.qpos[1], "torso_z": data.qpos[2], "base_quat": q,
                    "up_z": _quat_up_z(q), "world_lin_vel": data.qvel[0:3],
                    "base_lin_vel": _rot_inv(q, data.qvel[0:3]), "base_ang_vel": data.qvel[3:6],
                    "command": jnp.asarray(cmd), "joint_pos": data.qpos[7:7 + nj], "joint_vel": data.qvel[6:6 + nj]}
        return f

    if env_id == "Playground-CheetahRun":
        def f(data, prev_data=None, info=None, dt=None):
            return {"torso_x": data.qpos[0], "torso_z": data.qpos[1], "torso_pitch": data.qpos[2],
                    "joint_pos": data.qpos[3:9], "forward_vel": data.qvel[0], "vertical_vel": data.qvel[1],
                    "pitch_rate": data.qvel[2], "joint_vel": data.qvel[3:9]}
        return f

    if env_id == "Playground-WalkerWalk":
        import mujoco

        def jadr(name):
            j = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
            return int(mj_model.jnt_qposadr[j]), int(mj_model.jnt_dofadr[j])
        (zq, zv), (xq, xv), (pq, pv) = jadr("rootz"), jadr("rootx"), jadr("rooty")
        torso = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        j0 = jadr("right_hip")

        def f(data, prev_data=None, info=None, dt=None):
            return {"torso_x": data.xpos[torso, 0], "torso_z": data.xpos[torso, 2], "torso_pitch": data.qpos[pq],
                    "joint_pos": data.qpos[j0[0]:j0[0] + 6], "forward_vel": data.qvel[xv],
                    "vertical_vel": data.qvel[zv], "pitch_rate": data.qvel[pv], "joint_vel": data.qvel[j0[1]:j0[1] + 6]}
        return f

    if env_id == "Playground-HumanoidWalk":
        import mujoco
        head = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "head")

        def f(data, prev_data=None, info=None, dt=None):
            q = data.qpos[3:7]
            return {"torso_x": data.qpos[0], "torso_y": data.qpos[1], "torso_z": data.qpos[2],
                    "head_z": data.xpos[head, 2], "torso_quat": q, "up_z": _quat_up_z(q),
                    "joint_pos": data.qpos[7:28], "base_lin_vel": data.qvel[0:3], "base_ang_vel": data.qvel[3:6],
                    "joint_vel": data.qvel[6:27]}
        return f

    raise KeyError(f"No mjx state extractor for {env_id!r}; schema envs: {SCHEMA_ENV_IDS}")
