"""Legged robots of MuJoCo Playground's ``locomotion`` suite: one config-driven family builder.

Every locomotion env is a free-floating base (``qpos[0:7]`` = x, y, z, quaternion [w, x, y, z];
``qvel[0:6]`` = world-frame linear velocity, then BASE-frame angular velocity) followed by one hinge joint per
actuator (``qpos[7:]``, ``qvel[6:]``). The family builder exposes, for each robot:

* base pose / orientation / velocities (world and base frame) and the heading,
* joint positions / velocities (model order, spelled out in the description),
* per-foot world position, height and floor contact (resolved from the model's ``*_floor_found`` contact sensors),
* the joystick ``command``, per-foot ``feet_air_time``, previous action and gait-clock variables that some envs
  keep in ``state.info`` (declared per env, only where the env actually has them).

Base-frame velocities follow the same convention as Playground's ``local_linvel`` / ``gyro`` sensors
(tests compare them against those sensors).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

from ._core import (V, define, f32, free_joint_adr, joint_names, obj_ids, quat_up_z, quat_yaw, rot, rot_inv,
                    sensor_names, sensor_slice)


@dataclass(frozen=True)
class Legged:
    base_body: str                    # body that owns the free joint
    base_name: str                    # human name for the descriptions ("trunk", "pelvis" ...)
    joints: Tuple[str, ...]           # actuated joint names == model joints after the free joint, in qpos order
    feet: Tuple[str, ...]             # foot labels, in the order of feet_* variables (== info feet order)
    foot_sites: Tuple[str, ...]       # one site per foot (world position)
    foot_contact: Tuple[str, ...]     # one regex per foot matching its ``*floor_found`` contact sensor(s)
    command: bool = False             # info["command"]
    air_time: bool = False            # info["feet_air_time"]
    prev_action: bool = False         # info["last_last_act"] (== action of the previous control step after a step)
    gait: int = 0                     # 0: none; n: info["phase"] (n feet) + gait_freq/gait_foot_height/gait_id when present
    gait_extras: bool = False         # info has gait_freq / foot_height / gait (gait-tracking envs)
    head_site: Optional[str] = None   # extra head_z
    notes: str = ""


def _vars(c: Legged):
    n, nf = len(c.joints), len(c.feet)
    feet = ", ".join(c.feet)
    B = c.base_name[0].upper() + c.base_name[1:]
    v = [
        V("torso_x", None, "m", f"{B} x position in the world."),
        V("torso_y", None, "m", f"{B} y position in the world."),
        V("torso_z", None, "m", f"{B} origin height above the world z = 0 plane (the floor on flat terrain)."),
        V("base_quat", 4, "", f"{B} orientation quaternion [w, x, y, z]."),
        V("up_z", None, "", f"World-up component of the {c.base_name} z axis (1 = upright, 0 = on its side, <0 = upside down)."),
        V("gravity_body", 3, "", f"Unit gravity direction expressed in the {c.base_name} frame; [0, 0, -1] when upright. "
                                 "gravity_body[0:2] is the tilt (0 when level)."),
        V("forward_vec", 3, "", f"World-frame unit vector of the {c.base_name} forward (x) axis; forward_vec[2] > 0 means "
                                "the nose points upward."),
        V("yaw", None, "rad", "Heading: rotation of the forward axis about world z (counter-clockwise from above)."),
        V("world_lin_vel", 3, "m/s", f"{B} linear velocity [x, y, z] in the WORLD frame."),
        V("base_lin_vel", 3, "m/s", f"{B} linear velocity [forward, left, up] in the {c.base_name} frame "
                                    "(forward-positive when moving along the direction it faces)."),
        V("base_ang_vel", 3, "rad/s", f"{B} angular velocity [roll, pitch, yaw rate] in the {c.base_name} frame "
                                      "(yaw rate positive = turning left / counter-clockwise from above)."),
        V("joint_pos", n, "rad", f"Joint angles of the {n} actuated joints, model order: [{', '.join(c.joints)}]. "
                                 "0 is the model's zero pose."),
        V("joint_vel", n, "rad/s", "Joint angular velocities, same order as joint_pos."),
        V("feet_pos", 3 * nf, "m", f"World position of each foot as [x0, y0, z0, x1, y1, z1, ...] in the order [{feet}]."),
        V("feet_height", nf, "m", f"World z of each foot site in the order [{feet}] (0 on a flat floor when the foot is on it)."),
        V("feet_contact", nf, "", f"1.0 if the foot touches the floor else 0.0, order [{feet}]."),
    ]
    if c.head_site:
        v.append(V("head_z", None, "m", "Height of the head site above the ground."))
    if c.command:
        v.append(V("command", 3, "", "Joystick command [forward vel m/s, lateral vel m/s, yaw rate rad/s] in the base frame; "
                                     "the env's default reward tracks it with base_lin_vel[0:2] and base_ang_vel[2]."))
    if c.air_time:
        v.append(V("feet_air_time", nf, "s", f"Time each foot has been in the air since its last touchdown (0 while it is "
                                             f"on the floor), order [{feet}]."))
    if c.prev_action:
        v.append(V("prev_action", n, "", "Action of the previous control step (the current action is the `action` "
                                         "variable of the expression context); use for action-rate penalties."))
    if c.gait:
        v.append(V("gait_phase", c.gait, "rad", f"Per-foot gait clock phase wrapped to [-pi, pi), order [{feet}]; it "
                                                "advances every step. The env's feet-phase reward asks each foot to follow "
                                                "a height bump that rises from phase -pi to a peak at 0 and falls back to 0 at +pi."))
    if c.gait_extras:
        v += [V("gait_freq", None, "Hz", "Gait frequency sampled for this episode."),
              V("gait_foot_height", None, "m", "Target peak swing height of the feet sampled for this episode."),
              V("gait_id", None, "", "Index of the gait sampled for this episode (see notes).")]
    return v


def _factory(c: Legged):
    def factory(m):
        import jax.numpy as jnp
        want = list(c.joints)
        names = joint_names(m)
        qadr, vadr = free_joint_adr(m, c.base_body)
        assert qadr == 0 and vadr == 0, "legged family assumes the free base is the first joint"
        got = [n for n in names[1:]]
        if got != want:
            raise ValueError(f"joint names of the model changed: expected {want}, got {got}")
        n = len(want)
        sites = obj_ids(m, "site", c.foot_sites)
        snames = sensor_names(m)
        contact_adr = []
        for pat in c.foot_contact:
            adrs = [int(m.sensor_adr[i]) for i, s in enumerate(snames) if re.fullmatch(pat, s)]
            if not adrs:
                raise KeyError(f"no contact sensor matches {pat!r}")
            contact_adr.append(adrs)
        head = obj_ids(m, "site", [c.head_site])[0] if c.head_site else None

        def f(data, prev_data=None, info=None, dt=None):
            q = data.qpos[3:7]
            fp = data.site_xpos[jnp.array(sites)]
            out = {
                "torso_x": data.qpos[0], "torso_y": data.qpos[1], "torso_z": data.qpos[2], "base_quat": q,
                "up_z": quat_up_z(q), "gravity_body": rot_inv(q, jnp.array([0.0, 0.0, -1.0])),
                "forward_vec": rot(q, jnp.array([1.0, 0.0, 0.0])), "yaw": quat_yaw(q),
                "world_lin_vel": data.qvel[0:3], "base_lin_vel": rot_inv(q, data.qvel[0:3]),
                "base_ang_vel": data.qvel[3:6],
                "joint_pos": data.qpos[7:7 + n], "joint_vel": data.qvel[6:6 + n],
                "feet_pos": fp.reshape(-1), "feet_height": fp[:, 2],
                "feet_contact": jnp.stack([(jnp.max(data.sensordata[jnp.array(a)]) > 0).astype(jnp.float32)
                                           for a in contact_adr]),
            }
            if head is not None:
                out["head_z"] = data.site_xpos[head, 2]
            if c.command:
                out["command"] = f32(info["command"])
            if c.air_time:
                out["feet_air_time"] = f32(info["feet_air_time"])
            if c.prev_action:
                out["prev_action"] = f32(info["last_last_act"])
            if c.gait:
                out["gait_phase"] = f32(info["phase"])
            if c.gait_extras:
                out["gait_freq"] = f32(info["gait_freq"])
                out["gait_foot_height"] = f32(info["foot_height"])
                out["gait_id"] = f32(info["gait"])
            return out
        return f
    return factory


def register(env_id: str, cfg: Legged, notes: str = "") -> None:
    define(env_id, _vars(cfg), (cfg.notes + " " + notes).strip(), _factory(cfg))


# ---------------------------------------------------------------------------- robots
_GO1_J = tuple(f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf"))
_GO1 = dict(base_body="trunk", base_name="trunk", joints=_GO1_J, feet=("FR", "FL", "RR", "RL"),
            foot_sites=("FR", "FL", "RR", "RL"),
            foot_contact=tuple(f"{f}_floor_found" for f in ("FR", "FL", "RR", "RL")))
_GO1_NOTE = "Unitree Go1 quadruped, legs ordered front-right, front-left, rear-right, rear-left. Control step 20 ms."
_ROUGH = " Rough terrain: torso_z / feet_height are absolute world heights (not relative to the local terrain)."

register("Playground-Go1JoystickFlatTerrain",
         Legged(**_GO1, command=True, air_time=True, prev_action=True, notes=_GO1_NOTE),
         "Default reward tracks `command`; episode 1000 steps.")
register("Playground-Go1JoystickRoughTerrain",
         Legged(**_GO1, command=True, air_time=True, prev_action=True, notes=_GO1_NOTE + _ROUGH),
         "Default reward tracks `command`.")
register("Playground-Go1Getup",
         Legged(**_GO1, prev_action=True, head_site="head", notes=_GO1_NOTE),
         "Recover from a fall and stand: the default reward wants up_z near 1, torso_z near the stand height (~0.37 m) "
         "and joints near the default pose.")
register("Playground-Go1Handstand",
         Legged(**_GO1, head_site="head", notes=_GO1_NOTE),
         "Handstand: the default reward wants forward_vec[2] near -1 (trunk x axis pointing straight down), the trunk "
         "origin ~0.55 m high, the body not lying on the floor and the standing pose.")
register("Playground-Go1Footstand",
         Legged(**_GO1, head_site="head", notes=_GO1_NOTE),
         "Footstand: like the handstand but the default reward wants forward_vec[2] near +1 (trunk x axis pointing "
         "straight up) with the trunk origin ~0.53 m high.")

_SPOT_J = tuple(f"{leg}_{j}" for leg in ("fl", "fr", "hl", "hr") for j in ("hx", "hy", "kn"))
_SPOT = dict(base_body="body", base_name="body", joints=_SPOT_J, feet=("FL", "FR", "HL", "HR"),
             foot_sites=("FL", "FR", "HL", "HR"), foot_contact=tuple(f"{f}_floor_found" for f in ("FL", "FR", "HL", "HR")))
_SPOT_NOTE = ("Boston Dynamics Spot quadruped, legs ordered front-left, front-right, hind-left, hind-right "
              "(hx = hip abduction, hy = hip flexion, kn = knee). Control step 20 ms.")
register("Playground-SpotFlatTerrainJoystick",
         Legged(**_SPOT, command=True, air_time=True, prev_action=True, notes=_SPOT_NOTE),
         "Default reward tracks `command`.")
register("Playground-SpotGetup", Legged(**_SPOT, prev_action=True, notes=_SPOT_NOTE),
         "Recover from a fall and stand upright (default reward: up_z, body height, default pose).")
register("Playground-SpotJoystickGaitTracking",
         Legged(**_SPOT, command=True, prev_action=True, gait=4, gait_extras=True, notes=_SPOT_NOTE),
         "Joystick + gait tracking. gait_id: 0 trot, 1 walk, 2 pace, 3 bound, 4 pronk (per-episode); the feet follow "
         "gait_phase with swing height gait_foot_height at gait_freq.")

_BARK_J = tuple(f"{j}_{leg}" for leg in ("front_left", "hind_left", "front_right", "hind_right")
                for j in ("abduction", "hip", "knee"))
register("Playground-BarkourJoystick",
         Legged(base_body="torso", base_name="torso", joints=_BARK_J,
                feet=("front_left", "hind_left", "front_right", "hind_right"),
                foot_sites=("foot_front_left", "foot_hind_left", "foot_front_right", "foot_hind_right"),
                foot_contact=tuple(f"foot_{f}_floor_found" for f in ("front_left", "hind_left", "front_right", "hind_right")),
                command=True, air_time=True,
                notes="Google Barkour vet quadruped; legs ordered front-left, hind-left, front-right, hind-right "
                      "(joints per leg: abduction, hip, knee). Control step 20 ms."),
         "Default reward tracks `command`.")

# ---------------------------------------------------------------------------- bipeds / humanoids
_G1_J = tuple(f"{s}_{j}_joint" for s in ("left", "right") for j in
              ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")) \
    + ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") \
    + tuple(f"{s}_{j}_joint" for s in ("left", "right") for j in
            ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))
_G1 = dict(base_body="pelvis", base_name="pelvis", joints=_G1_J, feet=("left", "right"),
           foot_sites=("left_foot", "right_foot"), foot_contact=("left_foot_floor_found", "right_foot_floor_found"),
           command=True, air_time=True, prev_action=True, gait=2,
           notes="Unitree G1 humanoid (29 actuated joints: legs, waist, arms), feet ordered [left, right]. Control step 20 ms.")
register("Playground-G1JoystickFlatTerrain", Legged(**_G1),
         "Default reward tracks `command` with a gait clock (gait_phase); episode 1000 steps.")
register("Playground-G1JoystickRoughTerrain", Legged(**{**_G1, "notes": _G1["notes"] + _ROUGH}),
         "Default reward tracks `command` with a gait clock (gait_phase).")

_G1_HS = dict(base_body="pelvis", base_name="pelvis", joints=_G1_J, feet=("left", "right"),
              foot_sites=("left_foot", "right_foot"), foot_contact=("left_foot_floor_found", "right_foot_floor_found"),
              head_site="head",
              notes="Unitree G1 humanoid (29 actuated joints: legs, waist, arms), feet ordered [left, right]; our own env "
                    "(gpu_worker/custom_envs) with hand and shin floor contacts and stronger wrists. Control step 20 ms.")
register("Playground-G1HandstandHold", Legged(**_G1_HS),
         "Starts upside down on straight arms (hands on the floor); episode 500 steps. Default reward: inverted pelvis, "
         "feet high, hands on the floor.")
register("Playground-G1Handstand", Legged(**_G1_HS),
         "Starts standing; must kick up onto its hands; episode 750 steps.")
register("Playground-G1HandstandHoldV2", Legged(**_G1_HS),
         "As G1HandstandHold with box hands fitted to the hand mesh, wrist damping 2.0 and an arm-velocity cost; "
         "episode 500 steps.")
register("Playground-G1HandstandV3", Legged(**_G1_HS),
         "As G1HandstandV2, but elbows near the floor end the episode and bent elbows cost reward; 750 steps.")
register("Playground-G1HandstandV2", Legged(**_G1_HS),
         "As G1Handstand (kick-up from standing) with the V2 hands, wrist damping and arm-velocity cost; 750 steps.")

_H1_J = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
         "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle", "torso",
         "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
         "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow")
_H1 = dict(base_body="pelvis", base_name="pelvis", joints=_H1_J, feet=("left", "right"),
           foot_sites=("left_foot", "right_foot"),
           foot_contact=(r"left_foot\d*_floor_found", r"right_foot\d*_floor_found"), prev_action=True, gait=2,
           gait_extras=True,
           notes="Unitree H1 humanoid (19 actuated joints: legs, torso, arms), feet ordered [left, right]. "
                 "Gait id: 0 walk, 1 jump (both feet in phase). Control step 20 ms.")
register("Playground-H1InplaceGaitTracking", Legged(**_H1),
         "Gait tracking in place (no velocity command): the feet follow gait_phase with swing height gait_foot_height "
         "at gait_freq while the base should stay put.")
register("Playground-H1JoystickGaitTracking", Legged(**{**_H1, "command": True, "air_time": True}),
         "Joystick + gait tracking: track `command` while the feet follow gait_phase.")

_BH_J = tuple(f"{s}_{j}" for s in ("LL", "LR") for j in ("HR", "HAA", "HFE", "KFE", "FFE", "FAA"))
_BH = dict(base_body="torso", base_name="torso", joints=_BH_J, feet=("left", "right"), foot_sites=("l_foot", "r_foot"),
           foot_contact=(r"l_foot\d*_floor_found", r"r_foot\d*_floor_found"), command=True, air_time=True,
           prev_action=True, gait=2,
           notes="Berkeley Humanoid biped (12 leg joints, per leg: HR hip rotation, HAA hip abduction, HFE hip flexion, "
                 "KFE knee, FFE foot flexion, FAA foot abduction), feet ordered [left, right]. Control step 20 ms.")
register("Playground-BerkeleyHumanoidJoystickFlatTerrain", Legged(**_BH), "Default reward tracks `command`.")
register("Playground-BerkeleyHumanoidJoystickRoughTerrain",
         Legged(**{**_BH, "notes": _BH["notes"] + _ROUGH}), "Default reward tracks `command`.")

_OP3_J = ("head_pan", "head_tilt", "l_sho_pitch", "l_sho_roll", "l_el", "r_sho_pitch", "r_sho_roll", "r_el",
          "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ank_pitch", "l_ank_roll",
          "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ank_pitch", "r_ank_roll")
register("Playground-Op3Joystick",
         Legged(base_body="body_link", base_name="body", joints=_OP3_J, feet=("left", "right"),
                foot_sites=("left_foot", "right_foot"),
                foot_contact=(r"l_foot\d*_floor_found", r"r_foot\d*_floor_found"), command=True,
                notes="ROBOTIS OP3 small humanoid (20 joints: head 2, arms 6, legs 12), feet ordered [left, right]. "
                      "Control step 20 ms."),
         "Default reward tracks `command`.")

_T1_J = ("AAHead_yaw", "Head_pitch", "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
         "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw", "Waist",
         "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
         "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll")
_T1 = dict(base_body="Trunk", base_name="trunk", joints=_T1_J, feet=("left", "right"),
           foot_sites=("left_foot", "right_foot"),
           foot_contact=(r"left_foot_\d+_floor_found", r"right_foot_\d+_floor_found"), command=True, air_time=True,
           prev_action=True, gait=2,
           notes="Booster T1 humanoid (23 joints: head 2, arms 8, waist 1, legs 12), feet ordered [left, right]. "
                 "Control step 20 ms.")
register("Playground-T1JoystickFlatTerrain", Legged(**_T1), "Default reward tracks `command` with a gait clock.")
register("Playground-T1JoystickRoughTerrain", Legged(**{**_T1, "notes": _T1["notes"] + _ROUGH}),
         "Default reward tracks `command` with a gait clock.")

_AP_J = ("torso_yaw", "torso_roll", "torso_pitch", "neck_yaw", "neck_roll", "neck_pitch",
         "l_shoulder_aa", "l_shoulder_ie", "l_shoulder_fe", "l_elbow_fe", "l_wrist_roll", "l_wrist_yaw", "l_wrist_pitch",
         "r_shoulder_aa", "r_shoulder_ie", "r_shoulder_fe", "r_elbow_fe", "r_wrist_roll", "r_wrist_yaw", "r_wrist_pitch",
         "l_hip_ie", "l_hip_aa", "l_hip_fe", "l_knee_fe", "l_ankle_ie", "l_ankle_pd",
         "r_hip_ie", "r_hip_aa", "r_hip_fe", "r_knee_fe", "r_ankle_ie", "r_ankle_pd")
register("Playground-ApolloJoystickFlatTerrain",
         Legged(base_body="base_link", base_name="base", joints=_AP_J, feet=("left", "right"),
                foot_sites=("l_foot", "r_foot"),
                foot_contact=("collision_l_sole_floor_found", "collision_r_sole_floor_found"), command=True, gait=2,
                notes="Apptronik Apollo humanoid (32 joints: torso 3, neck 3, arms 14, legs 12), feet ordered "
                      "[left, right]. Control step 20 ms."),
         "Default reward tracks `command` with a gait clock.")
