"""MuJoCo Playground ``manipulation`` suite: Panda (pick / cabinet / push), Aloha bimanual, Leap and Aero cube hands.

Variables are world-frame positions and quaternions of the gripper / hand, the manipulated object and the goal,
plus the distances the default rewards are built from. Object and gripper poses come from ``data.xpos`` /
``xquat`` / ``site_xpos``; goals from ``info["target_pos"]`` (Panda, Aloha), the mocap target (Panda push) or the
model's goal sensors (Leap / Aero); contacts from the model's ``*_found`` sensors.
"""
from __future__ import annotations

import re

from ._core import V, define, f32, mocap_id, obj_id, quat_angle, sensor_names, sensor_slice


def _contact_adrs(m, pattern):
    names = sensor_names(m)
    adrs = [int(m.sensor_adr[i]) for i, s in enumerate(names) if re.fullmatch(pattern, s)]
    if not adrs:
        raise KeyError(f"no sensor matches {pattern!r}")
    return adrs


def _any_contact(data, adrs):
    import jax.numpy as jnp
    return (jnp.max(data.sensordata[jnp.array(adrs)]) > 0).astype(jnp.float32)


# ---------------------------------------------------------------------------- Franka Panda
_PANDA_ARM = ("joint1..joint7: 7 arm joint angles from the base to the flange.")


def _panda_common_vars(obj: str, gripper_desc: str):
    return [
        V("joint_pos", 7, "rad", f"Arm joint angles [joint1..joint7], base to flange."),
        V("joint_vel", 7, "rad/s", "Arm joint angular velocities, same order as joint_pos."),
        V("finger_pos", 2, "m", "Finger slide positions [left, right]; each 0 = closed, ~0.04 = fully open."),
        V("gripper_pos", 3, "m", f"World position [x, y, z] of the {gripper_desc}."),
        V("gripper_down", None, "", "World-z component of the gripper approach axis: -1 when the fingers point straight down."),
    ]


def _panda_pick_factory(obj_name, handle_joint=None):
    def factory(m):
        import jax.numpy as jnp
        obj = obj_id(m, "body", obj_name)
        grip = obj_id(m, "site", "gripper")
        mocap = mocap_id(m, "mocap_target")
        floor = _contact_adrs(m, r".*(finger_pad|hand_capsule)_floor_found")
        hand_box = _contact_adrs(m, r"box_hand_found")

        def f(data, prev_data=None, info=None, dt=None):
            box, g = data.xpos[obj], data.site_xpos[grip]
            tgt = f32(info["target_pos"])
            q_t = data.mocap_quat[mocap]
            return {"joint_pos": data.qpos[0:7], "joint_vel": data.qvel[0:7], "finger_pos": data.qpos[7:9],
                    "gripper_pos": g, "gripper_down": data.site_xmat[grip, 2, 2],
                    "box_pos": box, "box_quat": data.xquat[obj], "box_height": box[2],
                    "target_pos": tgt, "target_quat": q_t,
                    "gripper_to_box": box - g, "gripper_to_box_dist": jnp.linalg.norm(box - g),
                    "box_to_target": tgt - box, "box_to_target_dist": jnp.linalg.norm(tgt - box),
                    "box_target_angle": quat_angle(data.xquat[obj], q_t),
                    "reached_box": f32(info["reached_box"]),
                    "hand_floor_contact": _any_contact(data, floor), "hand_box_contact": _any_contact(data, hand_box)}
        return f
    return factory


def _panda_pick_vars(orientation: bool):
    v = _panda_common_vars("box", "gripper site between the finger tips") + [
        V("box_pos", 3, "m", "World position [x, y, z] of the cube center (cube starts on the table at z ~0.03)."),
        V("box_quat", 4, "", "Cube orientation quaternion [w, x, y, z]."),
        V("box_height", None, "m", "Cube center height above the floor (table top ~0.03)."),
        V("target_pos", 3, "m", "World position of the goal the cube must reach (randomized in the air above the table)."),
        V("target_quat", 4, "", "Goal orientation quaternion [w, x, y, z]" +
          (" (randomized: the cube must also be rotated to it)." if orientation else " (fixed, upright: orientation is not part of the task).")),
        V("gripper_to_box", 3, "m", "Vector from the gripper to the cube [dx, dy, dz]."),
        V("gripper_to_box_dist", None, "m", "Distance from the gripper to the cube (the env counts it as reached below 0.012 m)."),
        V("box_to_target", 3, "m", "Vector from the cube to the goal [dx, dy, dz]."),
        V("box_to_target_dist", None, "m", "Distance from the cube to the goal position (decreases as the cube is carried toward it)."),
        V("box_target_angle", None, "rad", "Smallest rotation angle (0..pi) between the cube and the goal orientation."),
        V("reached_box", None, "", "1.0 once the gripper has been within 0.012 m of the cube during this episode (latched), else 0.0; "
                                   "the default reward only pays for moving the cube to the goal after this is 1."),
        V("hand_floor_contact", None, "", "1.0 if a finger pad or the hand touches the floor / table (penalized by the default reward)."),
        V("hand_box_contact", None, "", "1.0 if the cube touches the hand body."),
    ]
    return v


define("Playground-PandaPickCube", _panda_pick_vars(False),
       "Franka Panda arm picks a cube and brings it to a 3-D goal position. Control step 20 ms, 8-D action (7 arm joints + gripper).",
       _panda_pick_factory("box"))
define("Playground-PandaPickCubeOrientation", _panda_pick_vars(True),
       "Franka Panda picks a cube and brings it to a goal position AND orientation (box_target_angle). Control step 20 ms.",
       _panda_pick_factory("box"))
define("Playground-PandaPickCubeCartesian", _panda_pick_vars(False),
       "Franka Panda picks a cube to a fixed goal using a Cartesian end-effector controller (actions are small Cartesian "
       "displacements of the gripper). Control step 50 ms.", _panda_pick_factory("box"))


def _panda_cabinet_factory(m):
    import jax.numpy as jnp
    handle = obj_id(m, "body", "handle")
    grip = obj_id(m, "site", "gripper")
    barrier = _contact_adrs(m, r"barrier_.*_found")
    drawer = int(m.nq) - 1       # the (unnamed) cabinet drawer slide is the last joint: qpos[9]

    def f(data, prev_data=None, info=None, dt=None):
        h, g = data.xpos[handle], data.site_xpos[grip]
        tgt = f32(info["target_pos"])
        return {"joint_pos": data.qpos[0:7], "joint_vel": data.qvel[0:7], "finger_pos": data.qpos[7:9],
                "gripper_pos": g, "gripper_down": data.site_xmat[grip, 2, 2],
                "handle_pos": h, "drawer_pos": data.qpos[drawer], "drawer_vel": data.qvel[drawer],
                "target_pos": tgt, "gripper_to_handle": h - g, "gripper_to_handle_dist": jnp.linalg.norm(h - g),
                "handle_to_target": tgt - h, "handle_to_target_dist": jnp.linalg.norm(tgt - h),
                "reached_handle": f32(info["reached_box"]), "hand_barrier_contact": _any_contact(data, barrier)}
    return f


define("Playground-PandaOpenCabinet",
       _panda_common_vars("handle", "gripper site between the finger tips") + [
           V("handle_pos", 3, "m", "World position [x, y, z] of the drawer handle."),
           V("drawer_pos", None, "m", "Drawer slide joint position: 0 = closed, NEGATIVE = opened (range -0.5..0); opening moves the handle toward -x (toward the robot)."),
           V("drawer_vel", None, "m/s", "Drawer slide velocity (negative while opening)."),
           V("target_pos", 3, "m", "World position the handle must be pulled to (drawer open)."),
           V("gripper_to_handle", 3, "m", "Vector from the gripper to the handle [dx, dy, dz]."),
           V("gripper_to_handle_dist", None, "m", "Distance from the gripper to the handle (reached below 0.012 m)."),
           V("handle_to_target", 3, "m", "Vector from the handle to the target position."),
           V("handle_to_target_dist", None, "m", "Distance from the handle to the target; decreases as the drawer is pulled open."),
           V("reached_handle", None, "", "1.0 once the gripper has been within 0.012 m of the handle (latched), else 0.0."),
           V("hand_barrier_contact", None, "", "1.0 if a finger pad or the hand touches the barrier in front of the cabinet."),
       ],
       "Franka Panda opens a cabinet drawer by pulling its handle. Control step 20 ms, 8-D action.", _panda_cabinet_factory)


def _push_factory(m):
    import jax.numpy as jnp
    box = obj_id(m, "body", "box")
    grip = obj_id(m, "site", "gripper")
    mocap = mocap_id(m, "mocap_target")
    wall = _contact_adrs(m, r"wall_.*_found")
    floor = _contact_adrs(m, r"floor_.*_found")

    def f(data, prev_data=None, info=None, dt=None):
        b, g = data.xpos[box], data.site_xpos[grip]
        tp, tq = data.mocap_pos[mocap], data.mocap_quat[mocap]
        return {"joint_pos": data.qpos[0:7], "joint_vel": data.qvel[0:7], "gripper_pos": g,
                "gripper_down": data.site_xmat[grip, 2, 2],
                "box_pos": b, "box_quat": data.xquat[box], "target_pos": tp, "target_quat": tq,
                "gripper_to_box": b - g, "gripper_to_box_dist": jnp.linalg.norm(b - g),
                "box_to_target": tp - b, "box_to_target_dist": jnp.linalg.norm(tp - b),
                "box_target_angle": quat_angle(data.xquat[box], tq),
                "hand_wall_contact": _any_contact(data, wall), "hand_floor_contact": _any_contact(data, floor)}
    return f


define("Playground-PandaRobotiqPushCube", [
    V("joint_pos", 7, "rad", "Arm joint angles [joint1..joint7], base to flange."),
    V("joint_vel", 7, "rad/s", "Arm joint angular velocities."),
    V("gripper_pos", 3, "m", "World position [x, y, z] of the Robotiq gripper site."),
    V("gripper_down", None, "", "World-z component of the gripper approach axis: -1 when pointing straight down."),
    V("box_pos", 3, "m", "World position [x, y, z] of the cube."),
    V("box_quat", 4, "", "Cube orientation quaternion [w, x, y, z]."),
    V("target_pos", 3, "m", "World position the cube must be pushed to (randomized on the table, a curriculum widens it)."),
    V("target_quat", 4, "", "Goal orientation quaternion [w, x, y, z] (yaw about the vertical axis)."),
    V("gripper_to_box", 3, "m", "Vector from the gripper to the cube."),
    V("gripper_to_box_dist", None, "m", "Distance from the gripper to the cube."),
    V("box_to_target", 3, "m", "Vector from the cube to the goal position."),
    V("box_to_target_dist", None, "m", "Distance from the cube to the goal position (decreases as the cube is pushed toward it)."),
    V("box_target_angle", None, "rad", "Smallest rotation angle (0..pi) between the cube and the goal orientation."),
    V("hand_wall_contact", None, "", "1.0 if a finger pad or the hand touches the wall (episode terminates)."),
    V("hand_floor_contact", None, "", "1.0 if a finger pad or the hand touches the floor (episode terminates)."),
], "Franka Panda with a Robotiq gripper pushes a cube to a goal position and yaw. Control step 5 ms, 8-D action "
   "(7 arm joints + fingers), actions are delayed and history-stacked by the env.", _push_factory)


# ---------------------------------------------------------------------------- Aloha bimanual
_ALOHA_COMMON = [
    V("left_arm_pos", 6, "rad", "Left arm joint angles [waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate]."),
    V("right_arm_pos", 6, "rad", "Right arm joint angles, same order as left_arm_pos."),
    V("arm_vel", 12, "rad/s", "Arm joint angular velocities: left arm 0..5 then right arm 6..11 (same joint order as the _pos variables)."),
    V("left_finger_pos", 2, "m", "Left gripper finger slide positions [left finger, right finger] (larger = more open)."),
    V("right_finger_pos", 2, "m", "Right gripper finger slide positions [left finger, right finger] (larger = more open)."),
    V("left_gripper_pos", 3, "m", "World position of the left gripper site."),
    V("right_gripper_pos", 3, "m", "World position of the right gripper site."),
]


def _aloha_base(m):
    import jax.numpy as jnp
    names = sensor_names(m)
    table = [int(m.sensor_adr[i]) for i, s in enumerate(names) if s.startswith("table_")]
    lg, rg = obj_id(m, "site", "left/gripper"), obj_id(m, "site", "right/gripper")

    def base(data):
        return {"left_arm_pos": data.qpos[0:6], "right_arm_pos": data.qpos[8:14],
                "arm_vel": jnp.concatenate([data.qvel[0:6], data.qvel[8:14]]),
                "left_finger_pos": data.qpos[6:8], "right_finger_pos": data.qpos[14:16],
                "left_gripper_pos": data.site_xpos[lg], "right_gripper_pos": data.site_xpos[rg],
                "table_contact": _any_contact(data, table)}
    return base


def _handover_factory(m):
    import jax.numpy as jnp
    base = _aloha_base(m)
    box = obj_id(m, "body", "box")
    top, bot = obj_id(m, "site", "box_top"), obj_id(m, "site", "box_bottom")
    handover = jnp.array([0.0, 0.0, 0.24])

    def f(data, prev_data=None, info=None, dt=None):
        out = base(data)
        b = data.xpos[box]
        tgt = f32(info["target_pos"])
        out.update({"box_pos": b, "box_quat": data.xquat[box], "box_top_pos": data.site_xpos[top],
                    "box_bottom_pos": data.site_xpos[bot], "target_pos": tgt, "box_to_target": tgt - b,
                    "box_to_target_dist": jnp.linalg.norm(tgt - b),
                    "box_to_handover_dist": jnp.linalg.norm(b - handover),
                    "left_gripper_to_box_top_dist": jnp.linalg.norm(data.site_xpos[top] - out["left_gripper_pos"]),
                    "right_gripper_to_box_bottom_dist": jnp.linalg.norm(data.site_xpos[bot] - out["right_gripper_pos"])})
        return out
    return f


define("Playground-AlohaHandOver", _ALOHA_COMMON + [
    V("table_contact", None, "", "1.0 if a gripper finger touches the table (penalized by the default reward)."),
    V("box_pos", 3, "m", "World position [x, y, z] of the box; the left arm picks it at x < -0.1 and hands it over near x = 0."),
    V("box_quat", 4, "", "Box orientation quaternion [w, x, y, z]."),
    V("box_top_pos", 3, "m", "World position of the box's top grasp site (the left gripper grasps here)."),
    V("box_bottom_pos", 3, "m", "World position of the box's bottom grasp site (the right gripper grasps here)."),
    V("target_pos", 3, "m", "World position the right arm must carry the box to."),
    V("box_to_target", 3, "m", "Vector from the box to the final target position."),
    V("box_to_target_dist", None, "m", "Distance from the box to the final target position."),
    V("box_to_handover_dist", None, "m", "Distance from the box to the handover point [0, 0, 0.24] between the arms."),
    V("left_gripper_to_box_top_dist", None, "m", "Distance from the left gripper to the box top site."),
    V("right_gripper_to_box_bottom_dist", None, "m", "Distance from the right gripper to the box bottom site."),
], "Bimanual ALOHA: the left arm picks up a box, hands it to the right arm which places it at target_pos. "
   "Control step 20 ms, 14-D action (2 x [6 arm joints + gripper]).", _handover_factory)


def _peg_factory(m):
    import jax.numpy as jnp
    base = _aloha_base(m)
    sock, peg = obj_id(m, "body", "socket"), obj_id(m, "body", "peg")
    ent, rear = obj_id(m, "site", "socket_entrance"), obj_id(m, "site", "socket_rear")
    pend1, pend2 = obj_id(m, "site", "peg_end1"), obj_id(m, "site", "peg_end2")
    sock_goal = jnp.array([-0.05, 0.0, 0.15])
    peg_goal = jnp.array([0.05, 0.0, 0.15])

    def f(data, prev_data=None, info=None, dt=None):
        out = base(data)
        s, p = data.xpos[sock], data.xpos[peg]
        out.update({"socket_pos": s, "socket_quat": data.xquat[sock], "peg_pos": p, "peg_quat": data.xquat[peg],
                    "socket_entrance_pos": data.site_xpos[ent], "socket_rear_pos": data.site_xpos[rear],
                    "peg_end1_pos": data.site_xpos[pend1], "peg_end2_pos": data.site_xpos[pend2],
                    "socket_up_z": data.xmat[sock, 2, 2], "peg_up_z": data.xmat[peg, 2, 2],
                    "left_gripper_to_socket_dist": jnp.linalg.norm(s - out["left_gripper_pos"]),
                    "right_gripper_to_peg_dist": jnp.linalg.norm(p - out["right_gripper_pos"]),
                    "socket_to_goal_dist": jnp.linalg.norm(sock_goal - s), "peg_to_goal_dist": jnp.linalg.norm(peg_goal - p),
                    "peg_insertion_dist": jnp.linalg.norm(data.site_xpos[pend2] - data.site_xpos[rear])})
        # Derived insertion geometry: the socket axis runs rear -> entrance; depth > 0 = peg tip past the opening.
        e, r, tip = data.site_xpos[ent], data.site_xpos[rear], data.site_xpos[pend2]
        axis = (e - r) / (jnp.linalg.norm(e - r) + 1e-9)
        along = jnp.dot(tip - r, axis)
        out.update({"peg_insert_depth": jnp.linalg.norm(e - r) - along,
                    "peg_axis_dist": jnp.linalg.norm((tip - r) - along * axis),
                    "socket_lift": s[2] - _SOCKET_REST_Z, "peg_lift": p[2] - _PEG_REST_Z,
                    "socket_speed": jnp.linalg.norm(data.qvel[sock_dof:sock_dof + 3]),
                    "peg_speed": jnp.linalg.norm(data.qvel[peg_dof:peg_dof + 3])})
        return out
    sock_dof = int(m.jnt_dofadr[m.body_jntadr[sock]])
    peg_dof = int(m.jnt_dofadr[m.body_jntadr[peg]])
    return f


# Resting heights of the socket / peg bodies on the table (home keyframe; reset only shifts them in x/y).
_SOCKET_REST_Z, _PEG_REST_Z = 0.023, 0.011


define("Playground-AlohaSinglePegInsertion", _ALOHA_COMMON + [
    V("table_contact", None, "", "1.0 if a gripper finger touches the table (penalized by the default reward)."),
    V("socket_pos", 3, "m", "World position of the socket body (held by the LEFT arm)."),
    V("socket_quat", 4, "", "Socket orientation quaternion [w, x, y, z]."),
    V("peg_pos", 3, "m", "World position of the peg body (held by the RIGHT arm)."),
    V("peg_quat", 4, "", "Peg orientation quaternion [w, x, y, z]."),
    V("socket_entrance_pos", 3, "m", "World position of the socket opening site."),
    V("socket_rear_pos", 3, "m", "World position of the socket's rear (deepest) site."),
    V("peg_end1_pos", 3, "m", "World position of the peg's first end site."),
    V("peg_end2_pos", 3, "m", "World position of the peg's leading end site (the end to insert)."),
    V("socket_up_z", None, "", "World-z component of the socket body z axis (1 = aligned with world up)."),
    V("peg_up_z", None, "", "World-z component of the peg body z axis (1 = aligned with world up)."),
    V("left_gripper_to_socket_dist", None, "m", "Distance from the left gripper to the socket body."),
    V("right_gripper_to_peg_dist", None, "m", "Distance from the right gripper to the peg body."),
    V("socket_to_goal_dist", None, "m", "Distance from the socket body to its lifted goal position [-0.05, 0, 0.15]."),
    V("peg_to_goal_dist", None, "m", "Distance from the peg body to its lifted goal position [0.05, 0, 0.15]."),
    V("peg_insertion_dist", None, "m", "Distance between the peg's leading end and the socket rear; 0 = fully inserted (the "
                                       "insertion reward needs <= 0.001 m)."),
    V("peg_insert_depth", None, "m", "How far the peg's leading end is inside the socket along its axis: < 0 = still "
                                     "outside the opening, 0 = at the opening, 0.048 = at the rear wall."),
    V("peg_axis_dist", None, "m", "Distance from the peg's leading end to the socket's centre axis (the hole is 3.6 cm "
                                  "wide and the peg 2 cm, so < 0.008 means it fits)."),
    V("socket_lift", None, "m", "Height of the socket body above its resting height on the table."),
    V("peg_lift", None, "m", "Height of the peg body above its resting height on the table."),
    V("socket_speed", None, "m/s", "Linear speed of the socket body."),
    V("peg_speed", None, "m/s", "Linear speed of the peg body."),
],"Bimanual ALOHA peg insertion: the left arm lifts a socket, the right arm lifts a peg and inserts it. "
   "Control step 2.5 ms, 14-D action (2 x [6 arm joints + gripper]).", _peg_factory)


# ---------------------------------------------------------------------------- dexterous cube hands (Leap, Aero)
def _hand_factory(tips, n_joints, goal: bool, has_prev: bool):
    def factory(m):
        import jax.numpy as jnp
        sl = {k: sensor_slice(m, k)[0] for k in ("cube_position", "cube_orientation", "cube_linvel", "cube_angvel",
                                                 "cube_upvector", "palm_position")}
        tipadr = [sensor_slice(m, f"{t}_tip_position")[0] for t in tips]
        if goal:
            gq, gu = sensor_slice(m, "cube_goal_orientation")[0], sensor_slice(m, "cube_goal_upvector")[0]

        def f(data, prev_data=None, info=None, dt=None):
            sd = data.sensordata
            cube, palm = sd[sl["cube_position"]:sl["cube_position"] + 3], sd[sl["palm_position"]:sl["palm_position"] + 3]
            tp = jnp.stack([sd[a:a + 3] for a in tipadr])
            cq = sd[sl["cube_orientation"]:sl["cube_orientation"] + 4]
            out = {"joint_pos": data.qpos[0:n_joints], "joint_vel": data.qvel[0:n_joints],
                   "palm_pos": palm, "fingertip_pos": tp.reshape(-1),
                   "fingertip_to_cube_dist": jnp.linalg.norm(tp - cube, axis=-1),
                   "cube_pos": cube, "cube_quat": cq, "cube_lin_vel": sd[sl["cube_linvel"]:sl["cube_linvel"] + 3],
                   "cube_ang_vel": sd[sl["cube_angvel"]:sl["cube_angvel"] + 3],
                   "cube_up": sd[sl["cube_upvector"]:sl["cube_upvector"] + 3],
                   "cube_to_palm": cube - palm, "cube_to_palm_dist": jnp.linalg.norm(cube - palm)}
            if has_prev:
                out["prev_action"] = f32(info["last_last_act"])
            if goal:
                g = sd[gq:gq + 4]
                out["goal_quat"] = g
                out["goal_up"] = sd[gu:gu + 3]
                out["cube_goal_angle"] = quat_angle(cq, g)
            return out
        return f
    return factory


def _hand_vars(n_joints, tips, joint_desc, goal, nact):
    tip_txt = ", ".join(tips)
    v = [
        V("joint_pos", n_joints, "rad", joint_desc),
        V("joint_vel", n_joints, "rad/s", "Hand joint angular velocities, same order as joint_pos."),
        V("palm_pos", 3, "m", "World position of the palm."),
        V("fingertip_pos", 3 * len(tips), "m", f"World position of each fingertip as [x0, y0, z0, x1, y1, z1, ...], order [{tip_txt}]."),
        V("fingertip_to_cube_dist", len(tips), "m", f"Distance from each fingertip to the cube center, order [{tip_txt}]."),
        V("cube_pos", 3, "m", "World position [x, y, z] of the cube center (the cube rests on the palm; it has fallen if z drops far below the palm)."),
        V("cube_quat", 4, "", "Cube orientation quaternion [w, x, y, z]."),
        V("cube_lin_vel", 3, "m/s", "Cube linear velocity in the world frame."),
        V("cube_ang_vel", 3, "rad/s", "Cube angular velocity in the world frame; z > 0 is counter-clockwise seen from above."),
        V("cube_up", 3, "", "World-frame direction of the cube's z axis."),
        V("cube_to_palm", 3, "m", "Cube position minus palm position."),
        V("cube_to_palm_dist", None, "m", "Distance between the cube and the palm (the env keeps the cube within ~2 cm of its start offset)."),
        V("prev_action", nact, "", "Action of the previous control step (the current action is the `action` variable); use for action-rate penalties."),
    ]
    if goal:
        v += [V("goal_quat", 4, "", "Goal orientation quaternion [w, x, y, z] of the cube (changes after each success)."),
              V("goal_up", 3, "", "World-frame direction of the goal cube z axis."),
              V("cube_goal_angle", None, "rad", "Smallest rotation angle (0..pi) between the cube and the goal orientation; "
                                                  "0 = reached (the default reward is 1 below 0.2 rad).")]
    return v


_LEAP_J = ("Joint angles of the Leap hand in model order: index [mcp, rot, pip, dip], middle [mcp, rot, pip, dip], "
           "ring [mcp, rot, pip, dip], thumb [cmc, axl, mcp, ipl].")
define("Playground-LeapCubeReorient", _hand_vars(16, ("th", "if", "mf", "rf"), _LEAP_J, True, 16),
       "Leap hand (4 fingers, 16 joints) re-orients a cube in-hand to a goal orientation. Fingertip order [thumb, index, "
       "middle, ring]. Control step 50 ms, 16-D action (joint targets).",
       _hand_factory(("th", "if", "mf", "rf"), 16, True, True))
define("Playground-LeapCubeRotateZAxis", _hand_vars(16, ("th", "if", "mf", "rf"), _LEAP_J, False, 16),
       "Leap hand rotates a cube about the world z axis as fast as possible: the default reward is cube_ang_vel[2] "
       "(positive = counter-clockwise from above) minus a linear-velocity penalty. Control step 50 ms.",
       _hand_factory(("th", "if", "mf", "rf"), 16, False, True))

_AERO_J = ("Joint angles of the Aero hand in model order: index [mcp_flex, pip, dip], middle [mcp_flex, pip, dip], "
           "ring [mcp_flex, pip, dip], pinky [mcp_flex, pip, dip], thumb [cmc_abd, cmc_flex, mcp, ip].")
define("Playground-AeroCubeRotateZAxis", _hand_vars(16, ("th", "if", "mf", "rf", "pf"), _AERO_J, False, 7),
       "Tendon-driven Aero hand (7 actuators) rotates a cube about the world z axis: the default reward is cube_ang_vel[2] "
       "(positive = counter-clockwise from above). Fingertip order [thumb, index, middle, ring, pinky]. Control step 50 ms.",
       _hand_factory(("th", "if", "mf", "rf", "pf"), 16, False, True))
