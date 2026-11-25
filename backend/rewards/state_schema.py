"""Named state variables for reward expressions.

``obs[i]`` means different things in different environments and simulator backends, and
complex robots have hundreds of observation dimensions an LLM cannot index reliably. A
``StateSchema`` declares the *named* physical quantities an environment exposes
(``torso_z``, ``joint_pos`` ...), with shape, units and a description. Reward expressions
read them as ``state["torso_z"]`` (scalar) or ``state["joint_pos"][2]`` (vector element).

The schema is backend neutral. Each ``StateVar`` carries an opaque ``source`` that one
backend knows how to resolve:

* Gymnasium (this module): ``ObsSource`` (slice of the observation vector) and
  ``InfoSource`` (a key of the step ``info`` dict). ``StateSchema.extract`` resolves them.
* Later backends (Brax/MJX, MuJoCo Playground, ManiSkill ...) register their own schema
  for the same ``env_id`` under their own ``backend`` name, with whatever source type they
  need (e.g. ``qpos`` slices, body positions, sensor names) plus an ``extractor`` callable
  mapping their native state to ``{name: array}``. The expression language, the
  interpreter and ``compile_jax`` only ever see the resulting ``{name: array}`` dict.

Example::

    schema = get_schema("Hopper-v5")
    schema.describe()                      # prompt text
    state = schema.extract(obs, info)      # {"torso_z": 1.25, "joint_pos": array([...]), ...}
    evaluate_expression('state["torso_z"] - 1.0', {"state": state, ...})
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .expression import iter_state_refs


@dataclass(frozen=True)
class ObsSource:
    """``obs[start]`` (scalar, ``stop`` is None) or ``obs[start:stop]`` (vector)."""
    start: int
    stop: Optional[int] = None


@dataclass(frozen=True)
class InfoSource:
    """``info[key]`` of the Gymnasium step info dict."""
    key: str


@dataclass(frozen=True)
class StateVar:
    name: str
    shape: Tuple[int, ...]          # () for a scalar, (n,) for a vector
    units: str
    description: str
    source: Any = None              # backend specific (ObsSource / InfoSource for Gymnasium)

    @property
    def is_vector(self) -> bool:
        return len(self.shape) == 1

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "units": self.units,
                "description": self.description}


@dataclass
class StateSchema:
    env_id: str
    backend: str
    variables: Dict[str, StateVar]
    notes: str = ""
    extractor: Optional[Callable[..., Dict[str, Any]]] = None  # backend override for extract()

    def __post_init__(self):
        if isinstance(self.variables, (list, tuple)):
            self.variables = {v.name: v for v in self.variables}

    def names(self) -> List[str]:
        return list(self.variables)

    def to_dict(self) -> Dict[str, Any]:
        return {"env_id": self.env_id, "backend": self.backend, "notes": self.notes,
                "variables": [v.to_dict() for v in self.variables.values()]}

    # ------------------------------------------------------------------ validation
    def validate_tree(self, tree: ast.AST) -> List[str]:
        """Return human-readable errors for every invalid ``state[...]`` reference in ``tree``."""
        errors: List[str] = []
        for name, index in iter_state_refs(tree):
            var = self.variables.get(name)
            if var is None:
                errors.append(f'state["{name}"] is not a state variable of {self.env_id}. '
                              f"Available: {self.names()}")
            elif var.is_vector and index is None:
                errors.append(f'state["{name}"] is a vector of {var.shape[0]}; index it, e.g. state["{name}"][0]')
            elif not var.is_vector and index is not None:
                errors.append(f'state["{name}"] is a scalar; use state["{name}"] without an index')
            elif index is not None and index >= var.shape[0]:
                errors.append(f'state["{name}"][{index}] is out of bounds (size {var.shape[0]})')
        return errors

    # ------------------------------------------------------------------ extraction
    def extract(self, obs=None, info=None, **kwargs) -> Dict[str, Any]:
        """Resolve all variables for one step (Gymnasium sources by default).

        Variables whose info key is missing are omitted, so an expression that uses them
        fails with "Missing state variable" exactly like a missing ``info["key"]``.
        """
        if self.extractor is not None:
            return self.extractor(obs=obs, info=info, **kwargs)
        flat = None if obs is None else np.asarray(obs).reshape(-1)
        out: Dict[str, Any] = {}
        for var in self.variables.values():
            src = var.source
            if isinstance(src, ObsSource) and flat is not None:
                out[var.name] = float(flat[src.start]) if src.stop is None else np.array(flat[src.start:src.stop], dtype=float)
            elif isinstance(src, InfoSource) and isinstance(info, dict) and src.key in info:
                out[var.name] = float(info[src.key])
        return out

    # ------------------------------------------------------------------ prompt text
    def describe(self) -> str:
        lines = ["Named state variables (PREFER these over raw obs[i]; read as state[\"name\"] for "
                 "scalars and state[\"name\"][i] for vector elements):"]
        for v in self.variables.values():
            if v.is_vector:
                head = f'  - state["{v.name}"][0..{v.shape[0] - 1}]'
            else:
                head = f'  - state["{v.name}"]'
            unit = f" [{v.units}]" if v.units else ""
            lines.append(f"{head}{unit}: {v.description}")
        if self.notes:
            lines.append(self.notes)
        return "\n".join(lines)


# ---------------------------------------------------------------------- registry
_REGISTRY: Dict[Tuple[str, str], StateSchema] = {}
GYMNASIUM = "gymnasium"


def register_schema(schema: StateSchema) -> StateSchema:
    _REGISTRY[(schema.backend, schema.env_id)] = schema
    return schema


def get_schema(env_id: Optional[str], backend: str = GYMNASIUM) -> Optional[StateSchema]:
    """Schema for ``env_id``. GPU catalog ids (``Brax-*``/``Playground-*``) resolve to their ``mjx`` schema."""
    if not env_id:
        return None
    schema = _REGISTRY.get((backend, env_id))
    if schema is None and env_id.startswith(("Brax-", "Playground-")):
        from . import state_schema_mjx  # noqa: F401  (registers the mjx schemas on import)
        schema = _REGISTRY.get(("mjx", env_id)) if backend in (GYMNASIUM, "mjx") else None
    return schema


def registered_envs(backend: str = GYMNASIUM) -> List[str]:
    return sorted(e for (b, e) in _REGISTRY if b == backend)


# ---------------------------------------------------------------------- Gymnasium MuJoCo schemas
# Layouts verified against Gymnasium v5 sources (observation = qpos[2:] / qpos[1:] + qvel + extras)
# and re-checked against live MuJoCo data in tests/test_compile_jax.py.

def _S(name, start, stop, units, desc):
    shape = () if stop is None else (stop - start,)
    return StateVar(name, shape, units, desc, ObsSource(start, stop))


def _I(name, key, units, desc):
    return StateVar(name, (), units, desc, InfoSource(key))


_X_INFO = [
    _I("torso_x", "x_position", "m", "Torso x position in the world (info; the observation omits it)."),
    _I("step_x_velocity", "x_velocity", "m/s",
       "x velocity of the torso averaged over the last control step (finite difference of x position; "
       "this is what the environment's own forward reward uses)."),
]

_CLIP_NOTE = "Velocities in the observation are clipped to [-10, 10]."


def _build_gymnasium_schemas() -> None:
    def reg(env_id, variables, notes=""):
        register_schema(StateSchema(env_id, GYMNASIUM, {v.name: v for v in variables}, notes))

    reg("Hopper-v5", [
        _S("torso_z", 0, None, "m", "Height of the torso above the ground."),
        _S("torso_pitch", 1, None, "rad", "Torso pitch angle (0 = upright, positive = leaning forward toward +x)."),
        _S("joint_pos", 2, 5, "rad", "Joint angles [thigh, leg, foot]."),
        _S("forward_vel", 5, None, "m/s", "Instantaneous x velocity of the torso (clipped to +-10)."),
        _S("vertical_vel", 6, None, "m/s", "Instantaneous z velocity of the torso (clipped to +-10)."),
        _S("pitch_rate", 7, None, "rad/s", "Torso pitch angular velocity (clipped to +-10)."),
        _S("joint_vel", 8, 11, "rad/s", "Joint angular velocities [thigh, leg, foot] (clipped to +-10)."),
    ] + _X_INFO[:], _CLIP_NOTE)

    reg("HalfCheetah-v5", [
        _S("torso_z", 0, None, "m", "Height offset of the torso (rootz slide joint, relative to its start pose)."),
        _S("torso_pitch", 1, None, "rad", "Torso pitch angle (rooty; positive = nose down / leaning toward +x)."),
        _S("joint_pos", 2, 8, "rad", "Joint angles [bthigh, bshin, bfoot, fthigh, fshin, ffoot]."),
        _S("forward_vel", 8, None, "m/s", "Instantaneous x velocity of the torso."),
        _S("vertical_vel", 9, None, "m/s", "Instantaneous z velocity of the torso."),
        _S("pitch_rate", 10, None, "rad/s", "Torso pitch angular velocity."),
        _S("joint_vel", 11, 17, "rad/s", "Joint angular velocities, same order as joint_pos."),
    ] + _X_INFO[:])

    reg("Walker2d-v5", [
        _S("torso_z", 0, None, "m", "Height of the torso above the ground."),
        _S("torso_pitch", 1, None, "rad", "Torso pitch angle (0 = upright, positive = leaning forward toward +x)."),
        _S("joint_pos", 2, 8, "rad", "Joint angles [right thigh, right leg, right foot, left thigh, left leg, left foot]."),
        _S("forward_vel", 8, None, "m/s", "Instantaneous x velocity of the torso (clipped to +-10)."),
        _S("vertical_vel", 9, None, "m/s", "Instantaneous z velocity of the torso (clipped to +-10)."),
        _S("pitch_rate", 10, None, "rad/s", "Torso pitch angular velocity (clipped to +-10)."),
        _S("joint_vel", 11, 17, "rad/s", "Joint angular velocities, same order as joint_pos (clipped to +-10)."),
    ] + _X_INFO[:], _CLIP_NOTE)

    ant_like_quat = "Torso orientation quaternion [w, x, y, z]; the world-up component of the torso z axis is 1 - 2*(x^2 + y^2)."
    reg("Ant-v5", [
        _S("torso_z", 0, None, "m", "Height of the torso above the ground."),
        _S("torso_quat", 1, 5, "", ant_like_quat),
        _S("joint_pos", 5, 13, "rad", "Hip/ankle joint angles [hip1, ankle1, hip2, ankle2, hip3, ankle3, hip4, ankle4]."),
        _S("base_lin_vel", 13, 16, "m/s", "Torso linear velocity [x, y, z] in the world frame."),
        _S("base_ang_vel", 16, 19, "rad/s", "Torso angular velocity [x, y, z]."),
        _S("joint_vel", 19, 27, "rad/s", "Joint angular velocities, same order as joint_pos."),
    ] + _X_INFO[:])

    humanoid_vars = [
        _S("torso_z", 0, None, "m", "Height of the torso above the ground."),
        _S("torso_quat", 1, 5, "", ant_like_quat),
        _S("joint_pos", 5, 22, "rad",
           "Joint angles [abdomen_z, abdomen_y, abdomen_x, right_hip_x, right_hip_z, right_hip_y, right_knee, "
           "left_hip_x, left_hip_z, left_hip_y, left_knee, right_shoulder1, right_shoulder2, right_elbow, "
           "left_shoulder1, left_shoulder2, left_elbow]."),
        _S("base_lin_vel", 22, 25, "m/s", "Torso linear velocity [x, y, z] in the world frame."),
        _S("base_ang_vel", 25, 28, "rad/s", "Torso angular velocity [x, y, z]."),
        _S("joint_vel", 28, 45, "rad/s", "Joint angular velocities, same order as joint_pos."),
    ]
    reg("Humanoid-v5", humanoid_vars + _X_INFO[:])
    # HumanoidStandup info has no x_velocity/x_position; the goal is torso height.
    reg("HumanoidStandup-v5", humanoid_vars)

    reg("Swimmer-v5", [
        _S("tip_angle", 0, None, "rad", "Angle of the front tip."),
        _S("joint_pos", 1, 3, "rad", "Angles of the two rotors."),
        _S("forward_vel", 3, None, "m/s", "x velocity of the front tip."),
        _S("lateral_vel", 4, None, "m/s", "y velocity of the front tip."),
        _S("tip_ang_vel", 5, None, "rad/s", "Angular velocity of the front tip."),
        _S("joint_vel", 6, 8, "rad/s", "Angular velocities of the two rotors."),
    ] + [_X_INFO[0], _X_INFO[1]])

    reg("InvertedPendulum-v5", [
        _S("cart_x", 0, None, "m", "Cart position on the rail."),
        _S("pole_angle", 1, None, "rad", "Pole angle from vertical (0 = upright)."),
        _S("cart_vel", 2, None, "m/s", "Cart velocity."),
        _S("pole_ang_vel", 3, None, "rad/s", "Pole angular velocity."),
    ])

    reg("InvertedDoublePendulum-v5", [
        _S("cart_x", 0, None, "m", "Cart position on the rail."),
        _S("sin_pole_angles", 1, 3, "", "sin of the angles of [first pole, second pole]."),
        _S("cos_pole_angles", 3, 5, "", "cos of the angles of [first pole, second pole]."),
        _S("cart_vel", 5, None, "m/s", "Cart velocity (clipped to +-10)."),
        _S("pole_ang_vel", 6, 8, "rad/s", "Angular velocities of [first pole, second pole] (clipped to +-10)."),
        _S("constraint_force", 8, None, "N", "Constraint force on the cart (clipped to +-10)."),
    ])

    reg("Reacher-v5", [
        _S("cos_joint_pos", 0, 2, "", "cos of the two arm joint angles."),
        _S("sin_joint_pos", 2, 4, "", "sin of the two arm joint angles."),
        _S("target_pos", 4, 6, "m", "Target [x, y] position."),
        _S("joint_vel", 6, 8, "rad/s", "Angular velocities of the two arm joints."),
        _S("fingertip_to_target", 8, 10, "m", "fingertip position minus target position, [x, y]."),
    ])

    reg("Pusher-v5", [
        _S("joint_pos", 0, 7, "rad", "Arm joint angles (7 joints)."),
        _S("joint_vel", 7, 14, "rad/s", "Arm joint angular velocities (7 joints)."),
        _S("tips_arm_pos", 14, 17, "m", "Position of the arm tip [x, y, z]."),
        _S("object_pos", 17, 20, "m", "Position of the object [x, y, z]."),
        _S("goal_pos", 20, 23, "m", "Position of the goal [x, y, z]."),
    ])


_build_gymnasium_schemas()
