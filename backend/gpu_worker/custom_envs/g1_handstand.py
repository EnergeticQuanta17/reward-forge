"""Unitree G1 handstand tasks (our own env; MuJoCo Playground has no humanoid handstand).

Two registered variants (same reward, different start and termination):

* ``G1HandstandHold``  starts upside down on straight arms (hands on the floor, feet ~1.5 m up) and must stay there.
                       Open loop (PD holding the start pose) it topples in ~0.5 s, so this is a balance task.
* ``G1Handstand``      starts standing (Playground's knees_bent keyframe) and must get onto its hands (kick-up).

Physics model = Playground's feet-only G1 plus hand/shin floor contacts, a head site and stronger wrists
(see g1_model.py; the wrist change is a disclosed sim modification).

Reward (per step, each term times its scale, summed, x ctrl_dt, clipped at 0 like Playground's Go1Handstand):
    orientation   ((1 - up_z) / 2)^2, up_z = world-up component of the pelvis z axis (1 when fully inverted)
    height        exp(-max(feet_z_des - mean feet height, 0) / 0.4)
    hands         fraction of hands touching the floor
    feet_contact  any foot on the floor (cost)
    shin_contact  any shin on the floor (cost; kneeling)
    ang_vel       squared pelvis angular velocity (cost)
    pose          squared leg + waist deviation from the straight-legged handstand pose (cost)
    action_rate, dof_pos_limits (costs)
    arm_vel       squared arm joint velocities (cost; V2 configs only)

V2 variants (``G1HandstandHoldV2``, ``G1HandstandV2``) fix the "glitching hands" of jobs 298/299: box hand contact
fitted to the visual hand mesh (no fingers sinking into the floor; wrist roll now changes the contact), wrist joint
damping 2.0 (as the elbow), and an arm_vel cost against 50 Hz chatter. See g1_model.py.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import base as g1_base
from mujoco_playground._src.locomotion.g1 import g1_constants as consts

from .g1_model import load_mj_model

# Inverted start pose, found by forward kinematics (scratch search 2026-12-04): body rotated pi - 0.12 rad about y,
# shoulders pitched -2.88 rad (arms overhead), roll +-0.25, elbows 1.55 rad (= straight arm; elbow 0 is a ~83 deg bend),
# legs and waist straight; pelvis height chosen so both hand capsules just touch the floor. Hands sit under the COM
# (offset < 1 mm); head 0.32 m, feet 1.54 m above the floor.
INVERTED_QPOS = np.array(
    [0.0, 0.0, 0.7874, 0.0600, 0.0, 0.9982, 0.0]
    + [0.0] * 6 + [0.0] * 6 + [0.0] * 3
    + [-2.88, 0.25, 0.0, 1.55, 0.0, 0.0, 0.0]
    + [-2.88, -0.25, 0.0, 1.55, 0.0, 0.0, 0.0])


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=500,
        action_repeat=1,
        action_scale=0.5,
        init="inverted",          # "inverted" (hold) | "stand" (kick-up)
        terminate_upright=True,   # end when the pelvis turns past horizontal (up_z > 0.3); hold variant only
        terminate_shin=True,      # end when a shin touches the floor; hold variant only
        soft_joint_pos_limit_factor=0.95,
        feet_z_des=1.4,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(joint_pos=0.03, joint_vel=1.5, gravity=0.05, linvel=0.1, gyro=0.2),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                orientation=1.0,
                height=1.0,
                hands=0.5,
                feet_contact=-0.5,
                shin_contact=-0.5,
                ang_vel=-0.02,
                pose=-0.05,
                action_rate=-0.01,
                dof_pos_limits=-0.5,
            ),
        ),
        hand_geom="capsule",      # "capsule" (Playground's) | "box" (fitted to the hand mesh; V2)
        wrist_damping=None,       # None = Playground's 0.2 (V2: 2.0)
        arm_vel_gate=False,       # True: arm_vel cost x orientation term (0 upright, 1 inverted), so kick-up arm swings
                                  # are free while handstand chatter is still penalised (G1HandstandV2)
        elbow_z_min=None,         # V3: end the episode when an elbow gets this close to the floor (forearm stand)
        impl="warp",
        naconmax=24 * 8192,
        njmax=29 * 2 + 24 * 4,
    )


def _v2(cfg: config_dict.ConfigDict) -> config_dict.ConfigDict:
    cfg.hand_geom = "box"
    cfg.wrist_damping = 2.0
    cfg.reward_config.scales.arm_vel = -1e-3
    return cfg


def default_config_v2() -> config_dict.ConfigDict:
    return _v2(default_config())


def kickup_config_v2() -> config_dict.ConfigDict:
    # Job 308 (ungated arm_vel, commit dd80af3) never left the standing phase: arm_vel + feet_contact made every step's
    # reward negative, Playground-style clipping at 0 then gave a flat 0 reward (eval reward 0.0 for 200M steps), and the
    # policy just fell over backwards in ~1 s. Gate the cost by inversion instead.
    cfg = _v2(kickup_config())
    cfg.arm_vel_gate = True
    return cfg


def kickup_config_v3() -> config_dict.ConfigDict:
    # Job 310 turned the kick-up into a forearm stand: forearms have no floor contact, so the elbows sank 3 cm into it.
    # V3 ends the episode when an elbow joint is below 0.20 m (clean hold of job 307: 0.34 m, forearm stand of job 310: 0.15 m) and, once inverted, charges
    # for bent elbows (1.55 rad = straight).
    cfg = kickup_config_v2()
    cfg.elbow_z_min = 0.20
    cfg.reward_config.scales.elbow = -0.3
    return cfg


def kickup_config() -> config_dict.ConfigDict:
    cfg = default_config()
    cfg.init = "stand"
    cfg.terminate_upright = False
    cfg.terminate_shin = False
    cfg.episode_length = 750
    return cfg


class G1Handstand(g1_base.G1Env):
    """G1 handstand (hold or kick-up, see module docstring)."""

    def __init__(self, config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        # Same as G1Env.__init__ but with the patched model (hand/shin floor contacts, head site, wrists).
        mjx_env.MjxEnv.__init__(self, config, config_overrides)
        self._mj_model = load_mj_model(self._config.hand_geom, self._config.wrist_damping)
        self._mj_model.opt.timestep = self.sim_dt
        self._mj_model.vis.global_.offwidth = 3840
        self._mj_model.vis.global_.offheight = 2160
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        self._xml_path = consts.FEET_ONLY_FLAT_TERRAIN_XML.as_posix()
        self._post_init()

    def _post_init(self) -> None:
        m = self._mj_model
        inv = INVERTED_QPOS.copy()
        if self._config.hand_geom == "box":
            inv[2] += self._box_hand_lift(m, inv)
        self._inv_q = jp.array(inv)
        self._stand_q = jp.array(m.keyframe("knees_bent").qpos)
        self._ref_pose = jp.array(INVERTED_QPOS[7:])
        self._lowers, self._uppers = m.jnt_range[1:].T
        c = (self._lowers + self._uppers) / 2
        r = self._uppers - self._lowers
        self._soft_lowers = c - 0.5 * r * self._config.soft_joint_pos_limit_factor
        self._soft_uppers = c + 0.5 * r * self._config.soft_joint_pos_limit_factor
        self._lowers_j, self._uppers_j = jp.array(self._lowers), jp.array(self._uppers)
        self._pelvis_imu = m.site("imu_in_pelvis").id
        self._head_site = m.site("head").id
        self._feet_sites = np.array([m.site(n).id for n in consts.FEET_SITES])
        self._pose_ids = jp.arange(15)  # legs (12) + waist (3)
        self._elbow_bodies = np.array([m.body(f"{s}_elbow_link").id for s in ("left", "right")])
        self._elbow_q = np.array([m.joint(f"{s}_elbow_joint").qposadr[0] for s in ("left", "right")])
        self._arm_dof = jp.arange(6 + 15, 6 + 29)  # qvel indices of the 14 arm joints

        def adr(name):
            return int(m.sensor_adr[m.sensor(name).id])
        self._hand_adr = np.array([adr("left_hand_floor_found"), adr("right_hand_floor_found")])
        self._foot_adr = np.array([adr("left_foot_floor_found"), adr("right_foot_floor_found")])
        self._shin_adr = np.array([adr("left_shin_floor_found"), adr("right_shin_floor_found")])

    @staticmethod
    def _box_hand_lift(m, qpos) -> float:
        """Height change that puts the lowest corner of the box hands exactly on the floor in the inverted pose."""
        import mujoco
        d = mujoco.MjData(m)
        d.qpos[:] = qpos
        mujoco.mj_forward(m, d)
        low = np.inf
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        for side in ("left", "right"):
            g = m.geom(f"{side}_hand_box").id
            corners = d.geom_xpos[g] + (signs * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
            low = min(low, corners[:, 2].min())
        return float(-low)

    # ------------------------------------------------------------------ helpers
    def _contacts(self, data):
        hands = (data.sensordata[self._hand_adr] > 0).astype(jp.float32)
        feet = (data.sensordata[self._foot_adr] > 0).astype(jp.float32)
        shins = (data.sensordata[self._shin_adr] > 0).astype(jp.float32)
        return hands, feet, shins

    def _up_z(self, data):
        return data.site_xmat[self._pelvis_imu][2, 2]

    def _gravity_body(self, data):
        return data.site_xmat[self._pelvis_imu].T @ jp.array([0.0, 0.0, -1.0])

    # ------------------------------------------------------------------ API
    def reset(self, rng: jax.Array) -> mjx_env.State:
        inverted = self._config.init == "inverted"
        qpos = self._inv_q if inverted else self._stand_q
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        qpos = qpos.at[0:2].add(jax.random.uniform(k1, (2,), minval=-0.5, maxval=0.5))
        yaw = jax.random.uniform(k2, (1,), minval=-3.14, maxval=3.14)
        qpos = qpos.at[3:7].set(math.quat_mul(math.axis_angle_to_quat(jp.array([0.0, 0.0, 1.0]), yaw), qpos[3:7]))
        if inverted:
            # small tilt (+-0.05 rad about a random horizontal axis) and joint noise; lift 1 cm so no hand starts
            # inside the floor
            ang = jax.random.uniform(k3, (2,), minval=-0.05, maxval=0.05)
            tilt = math.quat_mul(math.axis_angle_to_quat(jp.array([1.0, 0.0, 0.0]), ang[0]),
                                 math.axis_angle_to_quat(jp.array([0.0, 1.0, 0.0]), ang[1]))
            qpos = qpos.at[3:7].set(math.quat_mul(tilt, qpos[3:7]))
            qpos = qpos.at[2].add(0.01)
        joints = qpos[7:] + jax.random.uniform(k4, (29,), minval=-0.03, maxval=0.03)
        qpos = qpos.at[7:].set(jp.clip(joints, self._lowers_j, self._uppers_j))
        qvel = jp.zeros(self.mjx_model.nv).at[0:6].set(jax.random.uniform(k5, (6,), minval=-0.2, maxval=0.2))

        data = mjx_env.make_data(self.mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:],
                                 impl=self.mjx_model.impl.value, naconmax=self._config.naconmax,
                                 njmax=self._config.njmax)
        data = mjx.forward(self.mjx_model, data)
        info = {"step": 0, "rng": rng, "last_act": jp.zeros(self.mjx_model.nu)}
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        metrics["hold"] = jp.zeros(())
        obs = self._get_obs(data, info)
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        motor_targets = self._ref_pose + action * self._config.action_scale
        data = mjx_env.step(self.mjx_model, state.data, motor_targets, self.n_substeps)
        obs = self._get_obs(data, state.info)
        done = self._get_termination(data)
        terms = self._get_reward(data, action, state.info)
        terms = {k: v * self._config.reward_config.scales[k] for k, v in terms.items()}
        reward = jp.clip(sum(terms.values()) * self.dt, 0.0, 10000.0)

        state.info["step"] += 1
        state.info["last_act"] = action
        for k, v in terms.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics["hold"] = self._hold(data)
        done = done.astype(reward.dtype)
        return state.replace(data=data, obs=obs, reward=reward, done=done)

    def _hold(self, data) -> jax.Array:
        """1.0 while in a handstand: inverted, both feet >= 1.0 m, head off the floor, no foot/shin on the floor."""
        hands, feet, shins = self._contacts(data)
        feet_z = data.site_xpos[self._feet_sites][:, 2]
        ok = ((self._up_z(data) <= -0.8) & jp.all(feet_z >= 1.0) & (data.site_xpos[self._head_site][2] >= 0.1)
              & (jp.sum(feet) == 0) & (jp.sum(shins) == 0) & (jp.sum(hands) >= 1))
        return ok.astype(jp.float32)

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        head_z = data.site_xpos[self._head_site][2]
        pelvis_z = data.qpos[2]
        done = (head_z < 0.05) | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        if self._config.init == "inverted":
            done |= pelvis_z < 0.3
        else:
            done |= pelvis_z < 0.2
        if self._config.elbow_z_min is not None:
            done |= jp.any(data.xpos[self._elbow_bodies, 2] < self._config.elbow_z_min)
        if self._config.terminate_upright:
            done |= self._up_z(data) > 0.3
        if self._config.terminate_shin:
            _, _, shins = self._contacts(data)
            done |= jp.any(shins > 0)
        return done

    def _get_obs(self, data: mjx.Data, info: dict[str, Any]) -> Dict[str, jax.Array]:
        ns = self._config.noise_config

        def noisy(x, scale):
            info["rng"], k = jax.random.split(info["rng"])
            return x + (2 * jax.random.uniform(k, shape=x.shape) - 1) * ns.level * scale

        gyro = self.get_gyro(data, "pelvis")
        gravity = self._gravity_body(data)
        linvel = self.get_local_linvel(data, "pelvis")
        joint_angles = data.qpos[7:]
        joint_vel = data.qvel[6:]
        hands, feet, shins = self._contacts(data)
        state = jp.hstack([
            noisy(linvel, ns.scales.linvel),
            noisy(gyro, ns.scales.gyro),
            noisy(gravity, ns.scales.gravity),
            noisy(joint_angles, ns.scales.joint_pos) - self._ref_pose,
            noisy(joint_vel, ns.scales.joint_vel),
            info["last_act"],
            hands, feet,
        ])
        privileged = jp.hstack([
            state, gyro, gravity, linvel, joint_angles, joint_vel, data.actuator_force,
            data.qpos[2], data.site_xpos[self._head_site][2], data.site_xpos[self._feet_sites][:, 2], shins,
        ])
        return {"state": state, "privileged_state": privileged}

    def _get_reward(self, data: mjx.Data, action: jax.Array, info: dict[str, Any]) -> Dict[str, jax.Array]:
        up_z = self._up_z(data)
        hands, feet, shins = self._contacts(data)
        feet_z = jp.mean(data.site_xpos[self._feet_sites][:, 2])
        q = data.qpos[7:]
        out_of_limits = -jp.clip(q - self._soft_lowers, None, 0.0) + jp.clip(q - self._soft_uppers, 0.0, None)
        terms = {
            "orientation": jp.square(0.5 * (1.0 - up_z)),
            "height": jp.exp(-jp.maximum(self._config.feet_z_des - feet_z, 0.0) / 0.4),
            "hands": jp.mean(hands),
            "feet_contact": jp.max(feet),
            "shin_contact": jp.max(shins),
            "ang_vel": jp.sum(jp.square(self.get_global_angvel(data, "pelvis"))),
            "pose": jp.sum(jp.square(q[self._pose_ids] - self._ref_pose[self._pose_ids])),
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "dof_pos_limits": jp.sum(out_of_limits),
            "elbow": jp.sum(jp.square(data.qpos[self._elbow_q] - 1.55)) * jp.square(0.5 * (1.0 - up_z)),
            "arm_vel": jp.sum(jp.square(data.qvel[self._arm_dof]))
                       * (jp.square(0.5 * (1.0 - up_z)) if self._config.arm_vel_gate else 1.0),
        }
        return {k: v for k, v in terms.items() if k in self._config.reward_config.scales}


class G1HandstandHoldV2(G1Handstand):
    def __init__(self, config: config_dict.ConfigDict = default_config_v2(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config=config, config_overrides=config_overrides)


class G1HandstandKickupV2(G1Handstand):
    def __init__(self, config: config_dict.ConfigDict = kickup_config_v2(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config=config, config_overrides=config_overrides)


class G1HandstandKickupV3(G1Handstand):
    def __init__(self, config: config_dict.ConfigDict = kickup_config_v3(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config=config, config_overrides=config_overrides)


class G1HandstandKickup(G1Handstand):
    def __init__(self, config: config_dict.ConfigDict = kickup_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config=config, config_overrides=config_overrides)
