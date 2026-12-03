"""Baseline arms for forge validation.

Arms (all trained with the treatment's timesteps, seeds, PPO config and scored with the same fitness spec):

* ``fitness_direct``   - PPO on the contract's per-step fitness expression itself (replace mode). Answers: does the
                         designed reward add anything over just optimising the metric?
* ``default_targeted`` - the env's native reward with the joystick command fixed to the goal (Playground joystick
                         envs only; the command comes from the contract's ``native_command``).
* ``default``          - the untargeted native reward. REFERENCE ONLY: it optimises a different objective -- except on
                         envs whose native reward IS the task's expert reward (config TASK_EXPERT_ENVS, e.g.
                         Playground Go1Handstand), where it is the fair "expert" arm.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .models import RewardCandidateDraft, RewardTerm

FAIR_ARMS = ("fitness_direct", "default_targeted")
REFERENCE_ARMS = ("default",)
ALL_ARMS = FAIR_ARMS + REFERENCE_ARMS

ARM_LABELS: Dict[str, str] = {
    "fitness_direct": "Fitness-direct (PPO on the fitness expression)",
    "default_targeted": "Default reward, command fixed to the goal",
    "default": "Default reward (reference only: optimises a different objective)",
}
EXPERT_DEFAULT_LABEL = "Expert reward (the environment's hand-tuned reward for this task)"

# Playground joystick command sampling ranges [vx, vy, wz], from the installed Playground configs
# (Go1 samples |cmd| <= command_config.a = [1.5, 0.8, 1.2]). Envs not listed here get no targeted arm.
_JOYSTICK_RANGES: List[Tuple[str, Tuple[Tuple[float, float], ...]]] = [
    ("Go1Joystick", ((-1.5, 1.5), (-0.8, 0.8), (-1.2, 1.2))),
    ("BerkeleyHumanoidJoystick", ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))),
    ("BarkourJoystick", ((-0.6, 1.5), (-0.8, 0.8), (-0.7, 0.7))),
    ("H1JoystickGaitTracking", ((-0.6, 1.5), (-0.8, 0.8), (-0.7, 0.7))),
    ("Op3Joystick", ((-0.6, 1.5), (-0.8, 0.8), (-0.7, 0.7))),
    ("SpotFlatTerrainJoystick", ((-1.0, 1.0), (-0.8, 0.8), (-1.0, 1.0))),
    ("SpotJoystickGaitTracking", ((-1.0, 1.0), (-0.8, 0.8), (-1.0, 1.0))),
    ("G1Joystick", ((-1.0, 1.0), (-0.5, 0.5), (-1.0, 1.0))),
    ("T1Joystick", ((-1.0, 1.0), (-0.8, 0.8), (-1.0, 1.0))),
]


def joystick_command_ranges(environment_id: str) -> Optional[Tuple[Tuple[float, float], ...]]:
    if not environment_id.startswith("Playground-"):
        return None
    for key, rng in _JOYSTICK_RANGES:
        if key in environment_id:
            return rng
    return None


def is_joystick_env(environment_id: str) -> bool:
    return joystick_command_ranges(environment_id) is not None


def validate_native_command(environment_id: str, command: Optional[List[float]]) -> Tuple[Optional[List[float]], Optional[str]]:
    """(command, None) when usable; (None, reason) when the arm must be skipped."""
    rng = joystick_command_ranges(environment_id)
    if rng is None:
        return None, f"{environment_id} is not a Playground joystick env with a known command range"
    if command is None:
        return None, "the contract proposes no native_command for this goal"
    if len(command) != 3:
        return None, f"native_command must be [vx, vy, wz], got {command}"
    for name, v, (lo, hi) in zip(("vx", "vy", "wz"), command, rng):
        if not (lo - 1e-9 <= float(v) <= hi + 1e-9):
            return None, f"native_command {name}={v} is outside the env command range [{lo}, {hi}]"
    return [float(v) for v in command], None


def native_command_prompt(environment_id: str) -> str:
    """Contract-prompt block asking the designer for a native_command (empty for non-joystick envs)."""
    rng = joystick_command_ranges(environment_id)
    if rng is None:
        return ""
    r = ", ".join(f"{n} in [{lo}, {hi}]" for n, (lo, hi) in zip(("vx m/s", "vy m/s", "wz rad/s"), rng))
    return (
        "6. `native_command` (+ `native_command_rationale`): this env's native reward tracks a joystick command "
        "[vx, vy, wz] that is sampled at random during training. Propose the FIXED command that best matches the goal "
        f"(e.g. walking backwards = a negative vx). Allowed: {r}. It is used for a fair baseline arm that trains the "
        "native reward under that command. Use [0, 0, 0] only if the goal is to stand still; omit it if no command "
        "expresses the goal."
    )


def fitness_direct_draft(fitness: Any) -> RewardCandidateDraft:
    """A replace-mode candidate whose single term is the contract's per-step fitness expression."""
    sign = -1.0 if getattr(fitness, "direction", "maximize") == "minimize" else 1.0
    # model_construct: the fitness expression may exceed the 400-char LLM-term limit.
    term = RewardTerm.model_construct(name="fitness_direct", expression=fitness.per_step_expression, weight=sign,
                                      intent="The ground-truth fitness itself, used as the reward.")
    return RewardCandidateDraft.model_construct(
        label="Fitness-direct", strategy="Baseline: optimise the fitness expression directly (no shaping).",
        base_reward_mode="replace", terms=[term], parent_candidate_id=None)


def plan_baseline_arms(forge: Any) -> List[Dict[str, Any]]:
    """Arms to run for this forge: [{arm, label, fair, skipped, reason, extra_hp, draft}].

    Skipped arms stay in the plan (with ``skipped=True`` and a reason) so the report can say why they are absent.
    """
    contract = forge.contract
    env = forge.environment_id
    arms: List[Dict[str, Any]] = []
    if contract and contract.fitness and contract.fitness.per_step_expression:
        arms.append({"arm": "fitness_direct", "label": ARM_LABELS["fitness_direct"], "fair": True, "skipped": False,
                     "reason": None, "extra_hp": {}, "draft": fitness_direct_draft(contract.fitness)})
    else:
        arms.append({"arm": "fitness_direct", "label": ARM_LABELS["fitness_direct"], "fair": True, "skipped": True,
                     "reason": "no per-step fitness expression", "extra_hp": {}, "draft": None})
    if is_joystick_env(env):
        cmd, why = validate_native_command(env, getattr(contract, "native_command", None))
        arms.append({"arm": "default_targeted", "label": ARM_LABELS["default_targeted"], "fair": True,
                     "skipped": cmd is None, "reason": why,
                     "extra_hp": {"command_override": cmd} if cmd else {}, "draft": None,
                     "native_command": cmd, "rationale": getattr(contract, "native_command_rationale", "")})
    else:
        arms.append({"arm": "default_targeted", "label": ARM_LABELS["default_targeted"], "fair": True, "skipped": True,
                     "reason": "not a Playground joystick env (the native reward has no goal-command knob)",
                     "extra_hp": {}, "draft": None})
    from .config import TASK_EXPERT_ENVS
    expert = env in TASK_EXPERT_ENVS
    arms.append({"arm": "default", "label": EXPERT_DEFAULT_LABEL if expert else ARM_LABELS["default"], "fair": expert,
                 "skipped": False, "reason": None, "extra_hp": {}, "draft": None})
    return arms
