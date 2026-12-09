"""Goals the coach LLM is trained on / tested on. Each has a sentence for the LLM and a hidden score in [0,1] computed
from physics (never shown to the LLM). Score = mean over t in [2 s, 10 s] and 8 test episodes of a graded per-step match;
every step after a fall counts 0. Velocities / rates are 0.5 s moving averages so shaking in place does not count."""
from __future__ import annotations

import numpy as np

from .vm import OFF

FR, FL, RR, RL = range(4)


def ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def near(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def smooth(x, k=25):
    """trailing moving average over the last (time) axis"""
    c = np.cumsum(np.concatenate([np.zeros(x.shape[:-1] + (1,)), x], -1), -1)
    i = np.arange(1, x.shape[-1] + 1)
    lo = np.maximum(i - k, 0)
    return (c[..., i] - c[..., lo]) / (i - lo)


class S:
    def __init__(self, f):
        g = lambda n, i=0: f[..., OFF[n][0] + i].astype(np.float64)
        self.z, self.up, self.nose = g("torso_z"), g("up_z"), g("forward_vec", 2)
        self.lean_left = g("gravity_body", 1)
        self.vx, self.vy = smooth(g("base_lin_vel", 0)), smooth(g("base_lin_vel", 1))
        self.wz = smooth(g("base_ang_vel", 2))
        self.fh = [g("feet_height", i) for i in range(4)]
        self.fc = [g("feet_contact", i) for i in range(4)]
        self.u = ramp(self.up, 0.5, 0.85)                        # upright
        self.still = np.exp(-(self.vx ** 2 + self.vy ** 2) / 0.15)
        air = (sum(self.fc) == 0).astype(float)
        self.air = smooth(air)

    def paw(self, *idx):
        r = 1.0
        for i in range(4):
            r = r * (ramp(self.fh[i], 0.035, 0.14) * (1 - self.fc[i]) if i in idx else 0.4 + 0.6 * self.fc[i])
        return r * self.u

    low = property(lambda s: ramp(-s.z, -0.25, -0.15))
    tall = property(lambda s: ramp(s.z, 0.27, 0.35))
    fwd = property(lambda s: near(s.vx, 0.8, 0.4) * s.u)
    back = property(lambda s: near(s.vx, -0.8, 0.4) * s.u)
    left = property(lambda s: near(s.vy, 0.6, 0.35) * s.u)
    right = property(lambda s: near(s.vy, -0.6, 0.35) * s.u)
    spinl = property(lambda s: ramp(s.wz, 0.2, 3.0) * s.u)
    spinr = property(lambda s: ramp(-s.wz, 0.2, 3.0) * s.u)


TRAIN = {
    "tall": ("Stand as tall as you can on all four legs.", lambda s: s.tall * s.u * s.still),
    "crouch": ("Crouch down low to the ground and stay there.", lambda s: s.low * s.u * s.still),
    "sit": ("Sit like a dog: rear end low, nose tilted up, front paws on the floor.",
            lambda s: near(s.nose, 0.55, 0.2) * (s.fc[FR] + s.fc[FL]) / 2 * s.still),
    "bow": ("Do a play bow: nose pointing down, front end low, rear end up.",
            lambda s: near(s.nose, -0.45, 0.2) * (s.fc[RR] + s.fc[RL]) / 2 * s.still),
    "beg": ("Stand up on your hind legs like a begging dog.", lambda s: ramp(s.nose, 0.1, 0.95) * ramp(s.z, 0.25, 0.48)),
    "handstand": ("Do a handstand on your front legs.", lambda s: ramp(-s.nose, 0.1, 0.95) * ramp(s.z, 0.25, 0.42)),
    "paw_fr": ("Lift your front right paw and hold it up.", lambda s: s.paw(FR) * s.still),
    "paw_fl": ("Lift your front left paw and hold it up.", lambda s: s.paw(FL) * s.still),
    "paw_rr": ("Lift your rear right leg, like a dog at a fire hydrant.", lambda s: s.paw(RR) * s.still),
    "diag": ("Balance on two diagonal legs: lift the front right and rear left paws.", lambda s: s.paw(FR, RL)),
    "lean_l": ("Lean your body over to the left side.", lambda s: ramp(s.lean_left, 0.05, 0.4) * s.still * ramp(s.up, 0.2, 0.4)),
    "lean_r": ("Lean your body over to the right side.", lambda s: ramp(-s.lean_left, 0.05, 0.4) * s.still * ramp(s.up, 0.2, 0.4)),
    "walk": ("Walk forward at a relaxed pace.", lambda s: s.fwd),
    "run": ("Run forward as fast as possible.", lambda s: ramp(s.vx, 0.3, 2.5) * s.u),
    "back": ("Walk backwards.", lambda s: s.back),
    "left": ("Step sideways to the left.", lambda s: s.left),
    "right": ("Step sideways to the right.", lambda s: s.right),
    "spin_l": ("Spin to the left as fast as you can, staying on the spot.", lambda s: s.spinl * s.still),
    "spin_r": ("Spin to the right as fast as you can, staying on the spot.", lambda s: s.spinr * s.still),
    "hop": ("Hop up and down on the spot with all four feet leaving the ground.", lambda s: ramp(s.air, 0.05, 0.4) * s.still * s.u),
    "sneak": ("Sneak forward while staying crouched low.", lambda s: s.fwd * s.low),
    "walk_noseup": ("Walk forward with your nose pointing up.", lambda s: s.fwd * ramp(s.nose, 0.02, 0.25)),
    "back_nosedown": ("Walk backwards with your nose pointing down.", lambda s: s.back * ramp(-s.nose, 0.02, 0.25)),
    "spin_l_low": ("Spin to the left while crouched low.", lambda s: s.spinl * s.low),
    "limp_fr": ("Limp forward on three legs, keeping the front right paw in the air.", lambda s: s.fwd * ramp(s.fh[FR], .03, .1) * (1 - s.fc[FR])),
    "left_low": ("Step sideways to the left while crouched low, like a crab.", lambda s: s.left * s.low),
    "bound": ("Run forward in big leaps, all four feet off the ground as much as possible.", lambda s: ramp(s.vx, 0.3, 1.5) * s.u * ramp(s.air, 0.05, 0.4)),
    "arc": ("Walk forward in a circle, turning left.", lambda s: near(s.vx, 0.6, 0.35) * ramp(s.wz, 0.2, 1.0) * s.u),
}
HELDOUT = {
    "h_spin_r_low": ("Spin to the right while crouched low.", lambda s: s.spinr * s.low),
    "h_limp_rl": ("Limp forward on three legs, keeping the rear left paw in the air.", lambda s: s.fwd * ramp(s.fh[RL], .03, .1) * (1 - s.fc[RL])),
    "h_diag2": ("Balance on two diagonal legs: lift the front left and rear right paws.", lambda s: s.paw(FL, RR)),
    "h_back_low": ("Sneak backwards while staying crouched low.", lambda s: s.back * s.low),
    "h_right_noseup": ("Step sideways to the right with your nose pointing up.", lambda s: s.right * ramp(s.nose, 0.02, 0.25)),
    "h_walk_lean": ("Walk forward while leaning over to the right.", lambda s: near(s.vx, 0.6, 0.4) * ramp(-s.lean_left, 0.03, 0.25) * ramp(s.up, .3, .6)),
    "h_run_tall": ("Run forward while standing as tall as you can.", lambda s: ramp(s.vx, 0.2, 1.5) * s.u * s.tall),
    "h_hop_spin": ("Hop and spin left at the same time.", lambda s: ramp(s.air, 0.05, 0.4) * ramp(s.wz, 0.2, 2.0) * s.u),
    "h_paw_rl": ("Lift your rear left leg and hold it up.", lambda s: s.paw(RL) * s.still),
    "h_back_arc": ("Walk backwards in a circle.", lambda s: near(s.vx, -0.6, 0.35) * ramp(np.abs(s.wz), 0.2, 1.0) * s.u),
    "h_three_spin": ("Spin to the right with your front left paw in the air.", lambda s: ramp(-s.wz, 0.2, 1.5) * s.u * ramp(s.fh[FL], .03, .1) * (1 - s.fc[FL])),
    "h_low_paw": ("Crouch low and reach one front paw up.", lambda s: s.low * s.u * ramp(np.maximum(s.fh[FR], s.fh[FL]), .04, .14)),
}
ALL = {**TRAIN, **HELDOUT}


def score(gid, feat, alive):
    """feat [E, T, NF], alive [E, T] -> float"""
    v = np.nan_to_num(np.broadcast_to(ALL[gid][1](S(feat)), alive.shape)) * alive
    return float(v[:, 100:].mean())


SYSTEM = """You are a reward designer for a simulated robot dog (Unitree Go1, four legs, 12 motors). Given a goal, write a reward that reinforcement learning will maximise over a 10 second episode. The dog starts standing on all four feet. The episode ends early, losing all future reward, if it flips upside down or anything except its paws touches the floor.

Variables:
torso_z: body height in m (standing 0.28, crouching 0.15, max about 0.38 on four legs, about 0.5 on two)
up_z: 1 = upright, 0 = on its side or standing vertically, -1 = upside down
forward_vec[2]: nose direction, +1 = straight up, 0 = level, -1 = straight down
gravity_body[1]: sideways lean, + = leaning left, - = leaning right, 0 = level
base_lin_vel[0..2]: speed in m/s, [0] forward (negative = backward), [1] left (negative = right), [2] up
base_ang_vel[0..2]: rotation in rad/s, [0] roll, [1] pitch, [2] turning left (negative = turning right)
feet_height[0..3]: height of each paw in m (0.02 on the floor), order front right, front left, rear right, rear left
feet_contact[0..3]: 1 if that paw touches the floor, else 0 (same order)
joint_pos[0..11], joint_vel[0..11], action[0..11]: motors

Allowed: + - * / ** abs min max clip(x, low, high) sqrt exp tanh, comparisons, and/or/not, "a if cond else b".

Answer with 1 to 6 lines and nothing else. Each line is: weight | expression
Example for the unrelated goal "keep the motors quiet":
1.0 | exp(-abs(joint_vel[0]))
-0.1 | action[0]**2"""


def prompt(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Goal: {text}"}]


def parse(text):
    """LLM answer -> list of terms (raises RewardError)"""
    from .vm import RewardError
    terms = []
    for line in text.strip().splitlines():
        line = line.strip().strip("`").strip()
        if not line or line in ("reward", "python", "text"):
            continue
        w, sep, e = line.partition("|")
        if not sep:
            raise RewardError("line without '|'")
        try:
            w = float(w.strip())
        except ValueError:
            raise RewardError("bad weight")
        if not abs(w) <= 100:
            raise RewardError("weight out of range")
        terms.append({"weight": w, "expression": e.strip()})
    if not 1 <= len(terms) <= 8:
        raise RewardError("need 1-8 lines")
    return terms
