"""Unitree G1 model for hand-balancing tasks, built from MuJoCo Playground's feet-only G1 XML.

Playground's G1 (g1_mjx_feetonly.xml) lets ONLY the feet touch the floor (every geom has contype=0; the floor pairs are
left/right_foot), so the hands pass through the floor and a handstand is physically impossible there. This module
patches the XML text (never the installed files):

* hand-floor contact pairs (the existing left/right_hand_collision capsules, friction 1.0) + `*_hand_floor_found` sensors
* shin-floor contact pairs + `*_shin_floor_found` sensors (knees on the floor)
* a `head` site on torso_link (top of the head; the torso has no collision geom, so a fall is detected by its height)
* STRONGER WRISTS (disclosed sim change): Playground's wrists have kp=2 and wrist pitch/yaw torque limits of 5 N m; the
  hand collision capsule sits beside the wrist axis, so under body weight the wrists fold flat in ~0.1 s and no policy
  could stay on its hands. Here wrists get kp=WRIST_KP and +-WRIST_TORQUE N m (the elbow/shoulder limit, 25 N m).

Options used by the V2 envs (defaults reproduce the original model exactly):

* ``hand="box"``: the floor contact uses a box fitted to the visual rubber-hand mesh instead of Playground's capsule.
  The capsule (r 5 cm along the forearm axis) ends 2.3 cm short of the fingertips, so in a handstand the rendered
  hand sank 2-4 cm into the floor, and because the capsule is symmetric about the wrist-roll axis, wrist roll had no
  effect on contact and the policy chattered it +-0.8 rad every 20 ms (job 298 video: "hand glitching near the floor").
* ``wrist_damping``: joint damping for the wrists (Playground 0.2; the elbow uses 2.0). Disclosed sim change.
"""
from __future__ import annotations

from typing import Dict

import mujoco

HEAD_SITE_POS = "0.0 0 0.43"
WRIST_KP = 40
BOX_CROSS_SCALE = 0.9
WRIST_TORQUE = 25  # torso_link frame; the head top sits ~0.43 m above the torso_link origin

_PAIRS = """
    <pair name="left_hand_floor" geom1="left_hand_collision" geom2="floor" condim="3" friction="1.0 1.0"/>
    <pair name="right_hand_floor" geom1="right_hand_collision" geom2="floor" condim="3" friction="1.0 1.0"/>
    <pair name="left_shin_floor" geom1="left_shin" geom2="floor" condim="3" friction="0.6 0.6"/>
    <pair name="right_shin_floor" geom1="right_shin" geom2="floor" condim="3" friction="0.6 0.6"/>
"""
_SENSORS = """
    <contact name="left_hand_floor_found" geom1="left_hand_collision" geom2="floor" reduce="mindist" num="1" data="found"/>
    <contact name="right_hand_floor_found" geom1="right_hand_collision" geom2="floor" reduce="mindist" num="1" data="found"/>
    <contact name="left_shin_floor_found" geom1="left_shin" geom2="floor" reduce="mindist" num="1" data="found"/>
    <contact name="right_shin_floor_found" geom1="right_shin" geom2="floor" reduce="mindist" num="1" data="found"/>
"""


def _patch(text: str, anchor: str, insert: str, after: bool = True) -> str:
    if text.count(anchor) != 1:
        raise ValueError(f"G1 XML changed: anchor {anchor!r} found {text.count(anchor)} times")
    return text.replace(anchor, anchor + insert if after else insert + anchor)


def assets_and_scene() -> tuple[Dict[str, bytes], str]:
    from mujoco_playground._src.locomotion.g1 import base as g1_base
    from mujoco_playground._src.locomotion.g1 import g1_constants as consts
    assets = dict(g1_base.get_assets())
    robot = assets["g1_mjx_feetonly.xml"].decode()
    robot = _patch(robot, "</contact>", _PAIRS, after=False)
    import re
    blk = re.search(r'<default class="wrist">.*?<default class="visual">', robot, re.S)
    if not blk or blk.group(0).count('<position kp="2"/>') != 1:
        raise ValueError("G1 XML changed: wrist default block not as expected")
    new = blk.group(0).replace('<position kp="2"/>', f'<position kp="{WRIST_KP}"/>')
    new = new.replace('actuatorfrcrange="-5 5"', f'actuatorfrcrange="-{WRIST_TORQUE} {WRIST_TORQUE}"')
    robot = robot.replace(blk.group(0), new)
    robot = _patch(robot, '<body name="torso_link">', f'\n            <site name="head" pos="{HEAD_SITE_POS}" size="0.02"/>')
    assets["g1_mjx_feetonly.xml"] = robot.encode()
    sensors = assets["sensor.xml"].decode()
    sensors = _patch(sensors, "</sensor>", _SENSORS, after=False)
    assets["sensor.xml"] = sensors.encode()
    scene = consts.FEET_ONLY_FLAT_TERRAIN_XML.read_text()
    return assets, scene


def _hand_mesh_boxes(assets: Dict[str, bytes], scene: str) -> Dict[str, tuple]:
    """(pos, half-size) of each rubber-hand mesh's bounding box in its wrist_yaw_link body frame."""
    import numpy as np
    m = mujoco.MjModel.from_xml_string(scene, assets=assets)
    out = {}
    for side in ("left", "right"):
        mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, f"{side}_rubber_hand")
        g = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[i] == mid][0]
        a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        v = m.mesh_vert[a:a + k] @ R.reshape(3, 3).T + m.geom_pos[g]
        lo, hi = v.min(0), v.max(0)
        # the mesh is rounded, so its full bounding box hovers ~2 cm over the floor in typical hand-down poses;
        # 0.9 on the two cross-axes (not along the fingers) gives median hover 1.7 cm, worst sink 1 mm over 2000
        # random hand-down orientations (scratch fit, 2026-12-05)
        out[side] = ((lo + hi) / 2, (hi - lo) / 2 * np.array([1.0, BOX_CROSS_SCALE, BOX_CROSS_SCALE]))
    return out


def load_mj_model(hand: str = "capsule", wrist_damping: float | None = None) -> mujoco.MjModel:
    assets, scene = assets_and_scene()
    if hand == "capsule" and wrist_damping is None:
        return mujoco.MjModel.from_xml_string(scene, assets=assets)
    robot = assets["g1_mjx_feetonly.xml"].decode()
    sensors = assets["sensor.xml"].decode()
    if hand == "box":
        boxes = _hand_mesh_boxes(assets, scene)
        for side in ("left", "right"):
            pos, half = boxes[side]
            anchor = f'<geom name="{side}_hand_collision"'
            if robot.count(anchor) != 1:
                raise ValueError(f"G1 XML changed: {anchor!r}")
            box = (f'<geom name="{side}_hand_box" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
                   f'size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" contype="0" conaffinity="0" density="0" '
                   f'group="3" rgba="0 0 0 0"/>\n                          ')
            robot = robot.replace(anchor, box + anchor)
            robot = _patch(robot, f'<pair name="{side}_hand_floor" geom1="{side}_hand_collision"',
                           "", after=True).replace(f'<pair name="{side}_hand_floor" geom1="{side}_hand_collision"',
                                                   f'<pair name="{side}_hand_floor" geom1="{side}_hand_box"')
            sensors = _patch(sensors, f'<contact name="{side}_hand_floor_found" geom1="{side}_hand_collision"',
                             "", after=True).replace(f'<contact name="{side}_hand_floor_found" geom1="{side}_hand_collision"',
                                                     f'<contact name="{side}_hand_floor_found" geom1="{side}_hand_box"')
    elif hand != "capsule":
        raise ValueError(f"hand must be 'capsule' or 'box', got {hand!r}")
    if wrist_damping is not None:
        blk = '<default class="wrist">\n        <position kp="%d"/>\n        <joint damping=".2"/>' % WRIST_KP
        if robot.count(blk) != 1:
            raise ValueError("G1 XML changed: wrist damping line not as expected")
        robot = robot.replace(blk, blk.replace('damping=".2"', f'damping="{wrist_damping}"'))
    assets["g1_mjx_feetonly.xml"] = robot.encode()
    assets["sensor.xml"] = sensors.encode()
    return mujoco.MjModel.from_xml_string(scene, assets=assets)
