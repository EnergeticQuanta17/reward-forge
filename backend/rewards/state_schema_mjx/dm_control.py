"""MuJoCo Playground ``dm_control_suite`` tasks (the planar / small-state families).

Cheetah, Walker and Humanoid live in ``_classic.py``. Here: acrobot, ball-in-cup, cartpole (4 variants),
finger (spin / turn), fish, hopper, pendulum, point mass, reacher and swimmer. Variables are the physically
meaningful quantities each task's reward is built from (angles with their zero convention spelled out, target
distances, heights, speeds), resolved from ``qpos`` / ``qvel`` / body, site and geom poses and the model's own
sensors.
"""
from __future__ import annotations

from ._core import V, define, obj_id, sensor_slice


def _sensor(m, name):
    adr, dim = sensor_slice(m, name)
    return adr, dim


# ---------------------------------------------------------------------------- acrobot
def _acrobot_factory(m):
    import jax.numpy as jnp
    upper, lower = obj_id(m, "body", "upper_arm"), obj_id(m, "body", "lower_arm")
    tip, target = obj_id(m, "site", "tip"), obj_id(m, "site", "target")

    def f(data, prev_data=None, info=None, dt=None):
        ids = jnp.array([upper, lower])
        return {"joint_pos": data.qpos[0:2], "joint_vel": data.qvel[0:2],
                "arm_up": data.xmat[ids, 2, 2], "arm_side": data.xmat[ids, 0, 2],
                "tip_pos": data.site_xpos[tip], "target_pos": data.site_xpos[target],
                "tip_to_target_dist": jnp.linalg.norm(data.site_xpos[target] - data.site_xpos[tip])}
    return f


_ACRO_VARS = [
    V("joint_pos", 2, "rad", "Joint angles [shoulder, elbow]. 0 = both arms straight up (tip at the target); +-pi = hanging down. "
                             "The joints are unlimited (angles may exceed +-pi)."),
    V("joint_vel", 2, "rad/s", "Joint angular velocities [shoulder, elbow]."),
    V("arm_up", 2, "", "World-up component of each arm's axis, [upper arm, lower arm]: +1 pointing straight up, -1 hanging down."),
    V("arm_side", 2, "", "World-x component of each arm's axis, [upper arm, lower arm]."),
    V("tip_pos", 3, "m", "World position [x, y, z] of the lower arm tip (z = 4 m when fully upright, 0 when hanging down)."),
    V("target_pos", 3, "m", "World position [x, y, z] of the target the tip must reach (at the top, z = 4 m)."),
    V("tip_to_target_dist", None, "m", "Distance from the tip to the target (the reward is 1 inside the target radius)."),
]
define("Playground-AcrobotSwingup", _ACRO_VARS,
       "dm_control acrobot, control step 10 ms, only the elbow is actuated (action 1-D). Dense reward from tip_to_target_dist.",
       _acrobot_factory)
define("Playground-AcrobotSwingupSparse", _ACRO_VARS,
       "dm_control acrobot, control step 10 ms, only the elbow is actuated. Sparse default reward: only inside the target radius.",
       _acrobot_factory)


# ---------------------------------------------------------------------------- cartpole
def _cartpole_factory(m):
    pole = obj_id(m, "body", "pole_1")

    def f(data, prev_data=None, info=None, dt=None):
        return {"cart_pos": data.qpos[0], "cart_vel": data.qvel[0], "pole_angle": data.qpos[1],
                "pole_vel": data.qvel[1], "pole_cos": data.xmat[pole, 2, 2], "pole_sin": data.xmat[pole, 0, 2]}
    return f


_CART_VARS = [
    V("cart_pos", None, "m", "Cart position along the rail (0 = center, positive = +x)."),
    V("cart_vel", None, "m/s", "Cart velocity."),
    V("pole_angle", None, "rad", "Pole hinge angle: 0 = pole straight up, positive = tilted toward +x, +-pi = hanging down "
                                 "(unwrapped: the swing-up task can wind past +-pi)."),
    V("pole_vel", None, "rad/s", "Pole angular velocity."),
    V("pole_cos", None, "", "World-up component of the pole axis: +1 upright, -1 hanging down (the dense reward uses (cos + 1) / 2)."),
    V("pole_sin", None, "", "World-x component of the pole axis: positive when the pole leans toward +x."),
]
_CART_NOTE = "dm_control cartpole, control step 10 ms, 1-D action (force on the cart)."
define("Playground-CartpoleBalance", _CART_VARS,
       _CART_NOTE + " Balance: the pole starts near upright. Dense reward = upright * centered * small control * small velocity.",
       _cartpole_factory)
define("Playground-CartpoleBalanceSparse", _CART_VARS,
       _CART_NOTE + " Balance, sparse: the pole starts near upright; default reward only when upright and centered.",
       _cartpole_factory)
define("Playground-CartpoleSwingup", _CART_VARS,
       _CART_NOTE + " Swing-up: the pole starts hanging down (pole_angle near +-pi, pole_cos near -1).", _cartpole_factory)
define("Playground-CartpoleSwingupSparse", _CART_VARS,
       _CART_NOTE + " Swing-up, sparse: starts hanging down; default reward only when upright and centered.", _cartpole_factory)


# ---------------------------------------------------------------------------- ball in cup
def _bic_factory(m):
    import jax.numpy as jnp
    ball, cup = obj_id(m, "body", "ball"), obj_id(m, "body", "cup")
    target = obj_id(m, "site", "target")
    xz = jnp.array([0, 2])

    def f(data, prev_data=None, info=None, dt=None):
        b = data.xpos[ball][xz]
        t = data.site_xpos[target][xz]
        return {"cup_pos": data.xpos[cup][xz], "cup_vel": data.qvel[0:2], "ball_pos": b, "ball_vel": data.qvel[2:4],
                "target_pos": t, "ball_to_target": b - t, "ball_to_target_dist": jnp.linalg.norm(b - t)}
    return f


define("Playground-BallInCup", [
    V("cup_pos", 2, "m", "Cup position [x, z] in the world plane (z up)."),
    V("cup_vel", 2, "m/s", "Cup velocity [x, z]."),
    V("ball_pos", 2, "m", "Ball position [x, z] in the world plane (z up)."),
    V("ball_vel", 2, "m/s", "Ball velocity [x, z]."),
    V("target_pos", 2, "m", "Target position [x, z] inside the cup (the bottom of the cup)."),
    V("ball_to_target", 2, "m", "Ball position minus target position [dx, dz]; the default reward is 1 only while both "
                                "|dx| and |dz| are below (target size - ball size)."),
    V("ball_to_target_dist", None, "m", "Euclidean distance between the ball and the target."),
], "dm_control ball_in_cup (catch), control step 20 ms, 2-D action (cup x / z force). Sparse default reward.", _bic_factory)


# ---------------------------------------------------------------------------- finger
def _finger_factory(turn: bool):
    def factory(m):
        import jax.numpy as jnp
        tip_a, _ = _sensor(m, "tip")
        spin_a, _ = _sensor(m, "spinner")
        top_a, _ = _sensor(m, "touchtop")
        bot_a, _ = _sensor(m, "touchbottom")
        tgt_a, _ = _sensor(m, "target")
        tsize = float(m.site_size[obj_id(m, "site", "target")][0])
        xz = jnp.array([0, 2])

        def f(data, prev_data=None, info=None, dt=None):
            sd = data.sensordata
            tip = sd[tip_a:tip_a + 3][xz] - sd[spin_a:spin_a + 3][xz]
            out = {"joint_pos": data.qpos[0:2], "joint_vel": data.qvel[0:2], "hinge_angle": data.qpos[2],
                   "hinge_vel": data.qvel[2], "tip_pos": tip,
                   "touch": jnp.stack([sd[top_a], sd[bot_a]])}
            if turn:
                tgt = sd[tgt_a:tgt_a + 3][xz] - sd[spin_a:spin_a + 3][xz]
                out["target_pos"] = tgt
                out["tip_to_target"] = tgt - tip
                out["target_dist"] = jnp.linalg.norm(tgt - tip) - tsize
            return out
        return f
    return factory


_FINGER_COMMON = [
    V("joint_pos", 2, "rad", "Finger joint angles [proximal, distal]."),
    V("joint_vel", 2, "rad/s", "Finger joint angular velocities [proximal, distal]."),
    V("hinge_angle", None, "rad", "Angle of the free spinner hinge (unwrapped)."),
    V("hinge_vel", None, "rad/s", "Angular velocity of the spinner."),
    V("tip_pos", 2, "m", "Fingertip position [x, z] relative to the spinner hinge."),
    V("touch", 2, "N", "Touch sensor readings [top pad, bottom pad] on the fingertip (0 = no contact)."),
]
define("Playground-FingerSpin", [
    _FINGER_COMMON[0], _FINGER_COMMON[1],
    V("hinge_angle", None, "rad", "Angle of the free spinner hinge (unwrapped)."),
    V("hinge_vel", None, "rad/s", "Angular velocity of the spinner. NOTE the default reward is 1 when hinge_vel <= -15 "
                                  "(spinning in the NEGATIVE direction), 0 otherwise."),
    _FINGER_COMMON[4], _FINGER_COMMON[5],
], "dm_control finger spin, control step 20 ms, 2-D action (proximal / distal torque). Sparse default reward.",
    _finger_factory(False))
_FINGER_TURN = _FINGER_COMMON + [
    V("target_pos", 2, "m", "Target position [x, z] on the spinner relative to the spinner hinge."),
    V("tip_to_target", 2, "m", "Vector [dx, dz] from the fingertip to the target."),
    V("target_dist", None, "m", "Signed distance from the fingertip to the target surface: negative = tip inside the target "
                                "(the default reward is 1 when target_dist <= 0)."),
]
define("Playground-FingerTurnEasy", _FINGER_TURN,
       "dm_control finger turn (easy: larger target), control step 20 ms, 2-D action. Sparse default reward.",
       _finger_factory(True))
define("Playground-FingerTurnHard", _FINGER_TURN,
       "dm_control finger turn (hard: smaller target), control step 20 ms, 2-D action. Sparse default reward.",
       _finger_factory(True))


# ---------------------------------------------------------------------------- fish
def _fish_factory(m):
    import jax.numpy as jnp
    torso = obj_id(m, "body", "torso")
    tgeom, mgeom = obj_id(m, "geom", "target"), obj_id(m, "geom", "mouth")
    vel_a, _ = _sensor(m, "velocimeter")
    gyro_a, _ = _sensor(m, "gyro")

    def f(data, prev_data=None, info=None, dt=None):
        local = (data.geom_xpos[tgeom] - data.geom_xpos[mgeom]) @ data.geom_xmat[mgeom]
        return {"fish_pos": data.xpos[torso], "upright": data.xmat[torso, 2, 2],
                "base_lin_vel": data.sensordata[vel_a:vel_a + 3], "base_ang_vel": data.sensordata[gyro_a:gyro_a + 3],
                "joint_pos": data.qpos[7:14], "joint_vel": data.qvel[6:13],
                "mouth_to_target": local, "mouth_to_target_dist": jnp.linalg.norm(local)}
    return f


define("Playground-FishSwim", [
    V("fish_pos", 3, "m", "World position [x, y, z] of the fish body."),
    V("upright", None, "", "World-up component of the fish body z axis (+1 = dorsal side up); the reward uses (upright + 1) / 2."),
    V("base_lin_vel", 3, "m/s", "Body velocity [forward, left, up] in the fish body frame (velocimeter)."),
    V("base_ang_vel", 3, "rad/s", "Body angular velocity in the fish body frame (gyro)."),
    V("joint_pos", 7, "rad", "Joint angles [tail1, tail_twist, tail2, finright_roll, finright_pitch, finleft_roll, finleft_pitch]."),
    V("joint_vel", 7, "rad/s", "Joint angular velocities, same order as joint_pos."),
    V("mouth_to_target", 3, "m", "Vector from the mouth to the target expressed in the mouth frame."),
    V("mouth_to_target_dist", None, "m", "Distance from the mouth to the target (the reward is 1 when the two touch)."),
], "dm_control fish, control step 40 ms, 5-D action (tail and fins). Default reward = 7/8 * mouth-in-target + 1/8 * upright.",
    _fish_factory)


# ---------------------------------------------------------------------------- hopper
def _hopper_factory(m):
    torso, foot = obj_id(m, "body", "torso"), obj_id(m, "body", "foot")
    sub_a, _ = _sensor(m, "torso_subtreelinvel")
    toe_a, _ = _sensor(m, "touch_toe")
    heel_a, _ = _sensor(m, "touch_heel")

    def f(data, prev_data=None, info=None, dt=None):
        import jax.numpy as jnp
        return {"torso_x": data.qpos[0], "torso_z": data.xpos[torso, 2], "torso_pitch": data.qpos[2],
                "height": data.xipos[torso, 2] - data.xipos[foot, 2],
                "joint_pos": data.qpos[3:7], "forward_vel": data.qvel[0], "vertical_vel": data.qvel[1],
                "pitch_rate": data.qvel[2], "joint_vel": data.qvel[3:7],
                "com_forward_vel": data.sensordata[sub_a], "touch": jnp.stack([data.sensordata[toe_a], data.sensordata[heel_a]])}
    return f


_HOPPER_VARS = [
    V("torso_x", None, "m", "Torso x position."),
    V("torso_z", None, "m", "Torso height above the ground."),
    V("torso_pitch", None, "rad", "Torso pitch angle (0 = upright)."),
    V("height", None, "m", "Torso center of mass height above the foot center of mass; the default reward is 1 above 0.6 m."),
    V("joint_pos", 4, "rad", "Joint angles [waist, hip, knee, ankle]."),
    V("forward_vel", None, "m/s", "Torso x velocity (root slide joint)."),
    V("vertical_vel", None, "m/s", "Torso z velocity (root slide joint)."),
    V("pitch_rate", None, "rad/s", "Torso pitch angular velocity."),
    V("joint_vel", 4, "rad/s", "Joint angular velocities, same order as joint_pos."),
    V("com_forward_vel", None, "m/s", "x velocity of the whole-body center of mass (the hop reward wants >= 2 m/s)."),
    V("touch", 2, "N", "Foot touch sensors [toe, heel] (0 = no contact)."),
]
define("Playground-HopperHop", _HOPPER_VARS,
       "dm_control hopper, control step 20 ms, 4-D action. Hop: reward = standing (height >= 0.6) * hopping (com_forward_vel >= 2).",
       _hopper_factory)
define("Playground-HopperStand", _HOPPER_VARS,
       "dm_control hopper, control step 20 ms, 4-D action. Stand: reward = standing (height >= 0.6) * small control.",
       _hopper_factory)


# ---------------------------------------------------------------------------- pendulum
def _pendulum_factory(m):
    pole = obj_id(m, "body", "pole")

    def f(data, prev_data=None, info=None, dt=None):
        return {"pole_angle": data.qpos[0], "pole_vel": data.qvel[0], "pole_cos": data.xmat[pole, 2, 2],
                "pole_sin": data.xmat[pole, 0, 2]}
    return f


define("Playground-PendulumSwingup", [
    V("pole_angle", None, "rad", "Hinge angle: 0 = pole straight up, positive = tilted toward +x, +-pi = hanging down (unwrapped)."),
    V("pole_vel", None, "rad/s", "Pole angular velocity."),
    V("pole_cos", None, "", "World-up component of the pole axis: +1 upright, -1 hanging down (the reward is 1 when it is >= cos 30 deg)."),
    V("pole_sin", None, "", "World-x component of the pole axis."),
], "dm_control pendulum swing-up, control step 20 ms, 1-D torque action (weak: needs swinging). Starts at a random angle in [0, pi).",
    _pendulum_factory)


# ---------------------------------------------------------------------------- point mass
def _point_mass_factory(m):
    import jax.numpy as jnp
    pm, tg = obj_id(m, "geom", "pointmass"), obj_id(m, "geom", "target")

    def f(data, prev_data=None, info=None, dt=None):
        mass, tgt = data.geom_xpos[pm][0:2], data.geom_xpos[tg][0:2]
        return {"mass_pos": mass, "mass_vel": data.qvel[0:2], "target_pos": tgt, "mass_to_target": tgt - mass,
                "mass_to_target_dist": jnp.linalg.norm(tgt - mass)}
    return f


define("Playground-PointMass", [
    V("mass_pos", 2, "m", "Point mass position [x, y] (planar arena, tendon-actuated)."),
    V("mass_vel", 2, "m/s", "Point mass velocity [x, y]."),
    V("target_pos", 2, "m", "Target position [x, y]."),
    V("mass_to_target", 2, "m", "Vector [dx, dy] from the mass to the target."),
    V("mass_to_target_dist", None, "m", "Distance from the mass to the target (reward ~1 inside the target radius)."),
], "dm_control point_mass, control step 20 ms, 2-D action (x / y force). Reward = near-target * small control.",
    _point_mass_factory)


# ---------------------------------------------------------------------------- reacher
def _reacher_factory(m):
    import jax.numpy as jnp
    fg, tg = obj_id(m, "geom", "finger"), obj_id(m, "geom", "target")

    def f(data, prev_data=None, info=None, dt=None):
        fp, tp = data.geom_xpos[fg][0:2], data.geom_xpos[tg][0:2]
        return {"joint_pos": data.qpos[0:2], "joint_vel": data.qvel[0:2], "finger_pos": fp, "target_pos": tp,
                "finger_to_target": tp - fp, "finger_to_target_dist": jnp.linalg.norm(tp - fp)}
    return f


_REACHER_VARS = [
    V("joint_pos", 2, "rad", "Joint angles [shoulder, wrist] (shoulder unlimited, wrist limited)."),
    V("joint_vel", 2, "rad/s", "Joint angular velocities [shoulder, wrist]."),
    V("finger_pos", 2, "m", "Fingertip position [x, y] in the horizontal plane."),
    V("target_pos", 2, "m", "Target position [x, y]."),
    V("finger_to_target", 2, "m", "Vector [dx, dy] from the fingertip to the target."),
    V("finger_to_target_dist", None, "m", "Distance from the fingertip to the target (the reward is 1 inside the sum of both radii)."),
]
define("Playground-ReacherEasy", _REACHER_VARS,
       "dm_control reacher (easy: large target), control step 20 ms, 2-D torque action. Planar arm in the horizontal plane.",
       _reacher_factory)
define("Playground-ReacherHard", _REACHER_VARS,
       "dm_control reacher (hard: small target), control step 20 ms, 2-D torque action. Planar arm in the horizontal plane.",
       _reacher_factory)


# ---------------------------------------------------------------------------- swimmer
def _swimmer_factory(m):
    import jax.numpy as jnp
    nose, tg, head = obj_id(m, "geom", "nose"), obj_id(m, "geom", "target"), obj_id(m, "body", "head")

    def f(data, prev_data=None, info=None, dt=None):
        local = ((data.geom_xpos[tg] - data.geom_xpos[nose]) @ data.xmat[head])[0:2]
        return {"head_pos": data.qpos[0:2], "head_heading": data.qpos[2], "head_vel": data.qvel[0:2],
                "head_yaw_rate": data.qvel[2], "joint_pos": data.qpos[3:8], "joint_vel": data.qvel[3:8],
                "nose_to_target": local, "nose_to_target_dist": jnp.linalg.norm(local)}
    return f


define("Playground-SwimmerSwimmer6", [
    V("head_pos", 2, "m", "Head position [x, y] in the world (planar swimmer in a viscous fluid)."),
    V("head_heading", None, "rad", "Head heading angle about the vertical axis (counter-clockwise from above)."),
    V("head_vel", 2, "m/s", "Head velocity [x, y] in the world frame."),
    V("head_yaw_rate", None, "rad/s", "Head angular velocity about the vertical axis."),
    V("joint_pos", 5, "rad", "The 5 body joint angles, head to tail."),
    V("joint_vel", 5, "rad/s", "Body joint angular velocities, same order as joint_pos."),
    V("nose_to_target", 2, "m", "Vector from the nose to the target expressed in the head frame [forward, left]."),
    V("nose_to_target_dist", None, "m", "Distance from the nose to the target (reward 1 inside the target radius, long-tail falloff)."),
], "dm_control swimmer with 6 links, control step 30 ms, 5-D action (joint torques).", _swimmer_factory)
