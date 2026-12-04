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
"""
from __future__ import annotations

from typing import Dict

import mujoco

HEAD_SITE_POS = "0.0 0 0.43"
WRIST_KP = 40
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


def load_mj_model() -> mujoco.MjModel:
    assets, scene = assets_and_scene()
    return mujoco.MjModel.from_xml_string(scene, assets=assets)
