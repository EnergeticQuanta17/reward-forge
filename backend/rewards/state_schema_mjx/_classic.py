"""Brax Tier A envs and the planar dm_control locomotion tasks (CheetahRun, Walker*, Humanoid*).

Variable names deliberately mirror the Gymnasium schemas (``torso_z``, ``forward_vel``, ``joint_pos`` ...)
so one reward text means the same thing on both backends of a robot.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ._core import V, define, obj_id, quat_up_z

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

_X = [
    V("torso_x", None, "m", "Torso x position in the world."),
    V("step_x_velocity", None, "m/s",
      "x velocity of the torso averaged over the last control step (finite difference of x position)."),
]
_QUAT = "Torso orientation quaternion [w, x, y, z]; the world-up component of the torso z axis is 1 - 2*(x^2 + y^2)."


def _x_vars(d, pd, dt):
    import jax.numpy as jnp
    out = {"torso_x": d.qpos[0]}
    if pd is not None and dt:
        out["step_x_velocity"] = (d.qpos[0] - pd.qpos[0]) / dt
    else:
        out["step_x_velocity"] = jnp.zeros_like(d.qpos[0])
    return out


# ---------------------------------------------------------------------------- Brax planar
def _planar(env_id, nj, jdesc, clip, extra_note=""):
    variables = [
        V("torso_z", None, "m", "Height of the torso above the ground (HalfCheetah: rootz offset from the start pose)."),
        V("torso_pitch", None, "rad", "Torso pitch angle (0 = upright, positive = leaning forward toward +x)."),
        V("joint_pos", nj, "rad", jdesc),
        V("forward_vel", None, "m/s", "Instantaneous x velocity of the torso" + (" (clipped to +-10)." if clip else ".")),
        V("vertical_vel", None, "m/s", "Instantaneous z velocity of the torso" + (" (clipped to +-10)." if clip else ".")),
        V("pitch_rate", None, "rad/s", "Torso pitch angular velocity" + (" (clipped to +-10)." if clip else ".")),
        V("joint_vel", nj, "rad/s", "Joint angular velocities, same order as joint_pos" + (" (clipped to +-10)." if clip else ".")),
    ] + _X

    def factory(mj_model):
        import jax.numpy as jnp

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
    define(env_id, variables, extra_note, factory)


_planar("Brax-Hopper", 3, "Joint angles [thigh, leg, foot].", True, "Velocities are clipped to [-10, 10] like the Gymnasium obs.")
_planar("Brax-Walker2d", 6, "Joint angles [right thigh, right leg, right foot, left thigh, left leg, left foot].", True,
        "Velocities are clipped to [-10, 10] like the Gymnasium obs.")
_planar("Brax-HalfCheetah", 6, "Joint angles [bthigh, bshin, bfoot, fthigh, fshin, ffoot].", False)


# ---------------------------------------------------------------------------- Brax free-base
def _free_base(env_id, nj, jdesc):
    variables = [
        V("torso_z", None, "m", "Height of the torso above the ground."),
        V("torso_quat", 4, "", _QUAT),
        V("joint_pos", nj, "rad", jdesc),
        V("base_lin_vel", 3, "m/s", "Torso linear velocity [x, y, z] in the world frame."),
        V("base_ang_vel", 3, "rad/s", "Torso angular velocity [x, y, z]."),
        V("joint_vel", nj, "rad/s", "Joint angular velocities, same order as joint_pos."),
    ] + _X

    def factory(mj_model):
        def f(data, prev_data=None, info=None, dt=None):
            out = {"torso_z": data.qpos[2], "torso_quat": data.qpos[3:7], "joint_pos": data.qpos[7:7 + nj],
                   "base_lin_vel": data.qvel[0:3], "base_ang_vel": data.qvel[3:6], "joint_vel": data.qvel[6:6 + nj]}
            out.update(_x_vars(data, prev_data, dt))
            return out
        return f
    define(env_id, variables, "", factory)


_free_base("Brax-Ant", 8, "Hip/ankle joint angles [hip1, ankle1, hip2, ankle2, hip3, ankle3, hip4, ankle4].")
_HUM_J = ("Joint angles [abdomen_z, abdomen_y, abdomen_x, right_hip_x, right_hip_z, right_hip_y, right_knee, "
          "left_hip_x, left_hip_z, left_hip_y, left_knee, right_shoulder1, right_shoulder2, right_elbow, "
          "left_shoulder1, left_shoulder2, left_elbow].")
_free_base("Brax-Humanoid", 17, _HUM_J)
_free_base("Brax-HumanoidStandup", 17, _HUM_J)


# ---------------------------------------------------------------------------- dm_control cheetah / walker / humanoid
def _cheetah_factory(mj_model):
    def f(data, prev_data=None, info=None, dt=None):
        return {"torso_x": data.qpos[0], "torso_z": data.qpos[1], "torso_pitch": data.qpos[2],
                "joint_pos": data.qpos[3:9], "forward_vel": data.qvel[0], "vertical_vel": data.qvel[1],
                "pitch_rate": data.qvel[2], "joint_vel": data.qvel[3:9]}
    return f


define("Playground-CheetahRun", [
    V("torso_x", None, "m", "Torso x position."),
    V("torso_z", None, "m", "Torso height offset (rootz joint, relative to the start pose)."),
    V("torso_pitch", None, "rad", "Torso pitch angle."),
    V("joint_pos", 6, "rad", "Joint angles [bthigh, bshin, bfoot, fthigh, fshin, ffoot]."),
    V("forward_vel", None, "m/s", "x velocity of the torso (dm_control's run reward tracks this, target 10 m/s)."),
    V("vertical_vel", None, "m/s", "z velocity of the torso."),
    V("pitch_rate", None, "rad/s", "Torso pitch angular velocity."),
    V("joint_vel", 6, "rad/s", "Joint angular velocities, same order as joint_pos."),
], "", _cheetah_factory)


def _walker_factory(mj_model):
    import mujoco  # noqa: F401  (build time only)
    from ._core import dof_adr, qpos_adr
    zq, zv = qpos_adr(mj_model, "rootz"), dof_adr(mj_model, "rootz")
    xv = dof_adr(mj_model, "rootx")
    pq, pv = qpos_adr(mj_model, "rooty"), dof_adr(mj_model, "rooty")
    torso = obj_id(mj_model, "body", "torso")
    j0q, j0v = qpos_adr(mj_model, "right_hip"), dof_adr(mj_model, "right_hip")

    def f(data, prev_data=None, info=None, dt=None):
        return {"torso_x": data.xpos[torso, 0], "torso_z": data.xpos[torso, 2], "torso_pitch": data.qpos[pq],
                "joint_pos": data.qpos[j0q:j0q + 6], "forward_vel": data.qvel[xv],
                "vertical_vel": data.qvel[zv], "pitch_rate": data.qvel[pv], "joint_vel": data.qvel[j0v:j0v + 6]}
    return f


_WALKER_VARS = [
    V("torso_x", None, "m", "Torso x position."),
    V("torso_z", None, "m", "Torso height above the ground."),
    V("torso_pitch", None, "rad", "Torso pitch angle."),
    V("joint_pos", 6, "rad", "Joint angles [right hip, right knee, right ankle, left hip, left knee, left ankle]."),
    V("forward_vel", None, "m/s", "x velocity of the torso."),
    V("vertical_vel", None, "m/s", "z velocity of the torso."),
    V("pitch_rate", None, "rad/s", "Torso pitch angular velocity."),
    V("joint_vel", 6, "rad/s", "Joint angular velocities, same order as joint_pos."),
]
define("Playground-WalkerWalk", _WALKER_VARS, "dm_control walker, control step 25 ms; walk target speed 1 m/s.", _walker_factory)
define("Playground-WalkerRun", _WALKER_VARS, "dm_control walker, control step 25 ms; run target speed 8 m/s.", _walker_factory)
define("Playground-WalkerStand", _WALKER_VARS,
       "dm_control walker, control step 25 ms; stand task rewards torso height and uprightness, not speed.", _walker_factory)


def _humanoid_factory(mj_model):
    from ._core import sensor_slice
    head = obj_id(mj_model, "body", "head")
    cadr, _ = sensor_slice(mj_model, "torso_subtreelinvel")

    def f(data, prev_data=None, info=None, dt=None):
        q = data.qpos[3:7]
        return {"torso_x": data.qpos[0], "torso_y": data.qpos[1], "torso_z": data.qpos[2],
                "head_z": data.xpos[head, 2], "torso_quat": q, "up_z": quat_up_z(q),
                "joint_pos": data.qpos[7:28], "base_lin_vel": data.qvel[0:3], "base_ang_vel": data.qvel[3:6],
                "joint_vel": data.qvel[6:27], "com_vel": data.sensordata[cadr:cadr + 3]}
    return f


_HUMANOID_VARS = [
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
    V("com_vel", 3, "m/s", "Velocity [x, y, z] of the whole-body center of mass in the world frame "
                           "(the move/stand reward uses its horizontal part)."),
]
define("Playground-HumanoidWalk", _HUMANOID_VARS,
       "dm_control humanoid, control step 25 ms; walk rewards upright head height and horizontal speed 1 m/s.",
       _humanoid_factory)
define("Playground-HumanoidRun", _HUMANOID_VARS,
       "dm_control humanoid, control step 25 ms; run rewards upright head height and horizontal speed 10 m/s.",
       _humanoid_factory)
define("Playground-HumanoidStand", _HUMANOID_VARS,
       "dm_control humanoid, control step 25 ms; stand rewards upright head height and NOT moving horizontally.",
       _humanoid_factory)


# ---------------------------------------------------------------------------- Brax cart-pole / arm tasks
# Brax 0.14.2 ships these MJX-compatible tasks next to the Tier A set. They have NO Gymnasium twin in GYM_TWINS:
# the Brax observation layouts differ from the Gymnasium v5 ones (e.g. reacher 11 vs 10 dims, double pendulum 8 vs 9),
# so twin evaluation would never pass the obs-parity check. ("swimmer" is not offered: Brax's swimmer has no mjx backend.)
BRAX_ENVS.update({"Brax-InvertedPendulum": "inverted_pendulum", "Brax-InvertedDoublePendulum": "inverted_double_pendulum",
                  "Brax-Pusher": "pusher", "Brax-Reacher": "reacher"})

define("Brax-InvertedPendulum", [
    V("cart_x", None, "m", "Cart position along the rail."),
    V("pole_angle", None, "rad", "Pole angle from vertical (0 = upright); the episode ends when |angle| > 0.2."),
    V("cart_vel", None, "m/s", "Cart velocity."),
    V("pole_vel", None, "rad/s", "Pole angular velocity."),
], "Control step 40 ms; the single action is scaled to the actuator range. Default reward is +1 per step alive.",
    lambda mj_model: (lambda data, prev_data=None, info=None, dt=None: {
        "cart_x": data.qpos[0], "pole_angle": data.qpos[1], "cart_vel": data.qvel[0], "pole_vel": data.qvel[1]}))


def _idp_factory(mj_model):
    from ._core import obj_id as _oid
    tip = _oid(mj_model, "site", "tip")

    def f(data, prev_data=None, info=None, dt=None):
        return {"cart_x": data.qpos[0], "pole_angles": data.qpos[1:3], "cart_vel": data.qvel[0],
                "pole_vels": data.qvel[1:3], "tip_x": data.site_xpos[tip, 0], "tip_z": data.site_xpos[tip, 2]}
    return f


define("Brax-InvertedDoublePendulum", [
    V("cart_x", None, "m", "Cart position along the rail."),
    V("pole_angles", 2, "rad", "Angles [lower pole, upper pole relative to the lower] (0 = upright)."),
    V("cart_vel", None, "m/s", "Cart velocity."),
    V("pole_vels", 2, "rad/s", "Angular velocities [lower pole, upper pole]."),
    V("tip_x", None, "m", "World x of the upper pole's tip."),
    V("tip_z", None, "m", "World height of the upper pole's tip (the episode ends when it drops to 1 m or below)."),
], "Control step 20 ms. Default reward: 10 alive bonus minus tip distance and velocity penalties.", _idp_factory)


def _reacher_factory(mj_model):
    from ._core import obj_id as _oid
    tip = _oid(mj_model, "geom", "fingertip")

    def f(data, prev_data=None, info=None, dt=None):
        import jax.numpy as jnp
        tip_pos = data.geom_xpos[tip]
        target = jnp.concatenate([data.qpos[2:4], jnp.zeros(1)])
        return {"joint_pos": data.qpos[0:2], "joint_vel": data.qvel[0:2], "target_pos": data.qpos[2:4],
                "tip_pos": tip_pos, "tip_to_target": tip_pos - target,
                "tip_dist": jnp.linalg.norm(tip_pos - target)}
    return f


define("Brax-Reacher", [
    V("joint_pos", 2, "rad", "Arm joint angles [shoulder, elbow]."),
    V("joint_vel", 2, "rad/s", "Arm joint angular velocities."),
    V("target_pos", 2, "m", "Target [x, y] position (resampled every episode)."),
    V("tip_pos", 3, "m", "World position [x, y, z] of the fingertip."),
    V("tip_to_target", 3, "m", "Vector from the fingertip to the target (z of the target is 0)."),
    V("tip_dist", None, "m", "Distance from the fingertip to the target."),
], "Planar 2-link arm, control step 20 ms. Default reward: -tip distance - squared action.", _reacher_factory)


def _pusher_factory(mj_model):
    from ._core import obj_id as _oid
    tips, obj, goal = (_oid(mj_model, "body", n) for n in ("r_wrist_flex_link", "object", "goal"))

    def f(data, prev_data=None, info=None, dt=None):
        import jax.numpy as jnp
        t, o, g = data.xipos[tips], data.xipos[obj], data.xipos[goal]
        return {"joint_pos": data.qpos[0:7], "joint_vel": data.qvel[0:7], "arm_tip_pos": t, "object_pos": o,
                "goal_pos": g, "tip_to_object": jnp.linalg.norm(o - t), "object_to_goal": jnp.linalg.norm(o - g)}
    return f


define("Brax-Pusher", [
    V("joint_pos", 7, "rad", "7 arm joint angles (shoulder pan/lift, upper-arm roll, elbow, forearm roll, wrist flex/roll)."),
    V("joint_vel", 7, "rad/s", "Arm joint angular velocities."),
    V("arm_tip_pos", 3, "m", "World position of the arm tip (wrist flex link center of mass)."),
    V("object_pos", 3, "m", "World position of the pushed object."),
    V("goal_pos", 3, "m", "World position of the goal."),
    V("tip_to_object", None, "m", "Distance from the arm tip to the object."),
    V("object_to_goal", None, "m", "Distance from the object to the goal (what the task minimises)."),
], "7-DoF PR2-style arm pushing a cylinder to a goal, control step 50 ms. Default reward: -object-goal distance, "
   "-0.5 tip-object distance, -0.1 squared action.", _pusher_factory)
