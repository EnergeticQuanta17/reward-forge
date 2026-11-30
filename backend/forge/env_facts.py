"""Facts the reward designer needs about how episodes end and how rewards are scaled.

No termination metadata is exposed by the env catalog (gpu_worker/introspect.py records dt, episode_length and
PPO budget only), so the termination notes below are a hand-maintained table checked against the Playground /
Brax / Gymnasium sources. Unknown envs get an explicit "unknown" note instead of a guess.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# (substring of env id, note). First match wins; most specific first.
ENV_TERMINATION_NOTES: List[Tuple[str, str]] = [
    ("Go1Handstand", "Episodes end when the trunk is upside down (up_z < -0.25) or any non-foot body touches the ground."),
    ("Go1Getup", "No fall termination (the robot starts on its back); episodes run the full 300 control steps."),
    ("Go1Footstand", "Episodes end on a fall (trunk up_z < -0.25) or non-foot ground contact."),
    ("Go1Joystick", "Episodes end when the trunk tips over (up_z < 0). The native reward tracks a RANDOM velocity "
                    "command, not your goal."),
    ("LeapCubeRotateZAxis", "Episodes end when the cube drops below the hand (cube z < -0.05); max 500 steps."),
    ("LeapCube", "Episodes end when the cube drops out of the hand; time-limited otherwise."),
    ("Joystick", "Locomotion joystick env: episodes end when the torso falls over (up vector z < 0 or low torso)."),
    ("Brax-Hopper", "Episodes end when the hopper is unhealthy (torso height out of range or too tilted)."),
    ("Brax-Walker2d", "Episodes end when the walker is unhealthy (torso height/angle out of range)."),
    ("Brax-Humanoid", "Episodes end when the torso height leaves the healthy range (fall)."),
    ("Brax-Ant", "Episodes end when the torso height leaves the healthy range or it flips."),
    ("Brax-HalfCheetah", "No termination; always runs the full horizon."),
    ("Hopper-v5", "Episodes end when the hopper is unhealthy (height, angle or state out of range)."),
    ("Walker2d-v5", "Episodes end when the walker is unhealthy (height or angle out of range)."),
    ("HalfCheetah-v5", "No termination; always runs the full horizon."),
    ("CartPole-v1", "Episodes end when the pole angle exceeds ~12 degrees or the cart leaves the track."),
    ("LunarLander-v3", "Episodes end on crash, leaving the viewport, or coming to rest (landed)."),
    ("Humanoid", "Episodes end when the torso height leaves the healthy range (fall)."),
]

GENERIC_TERMINATION_NOTE = ("Termination rules for this env are not documented here; assume episodes can end early on "
                            "a fall or unhealthy state, and do not rely on running the full horizon.")


def termination_note(environment_id: str) -> str:
    for key, note in ENV_TERMINATION_NOTES:
        if key in environment_id:
            return note
    return GENERIC_TERMINATION_NOTE


@lru_cache(maxsize=None)
def _control_dt(environment_id: str) -> Optional[float]:
    p = Path(__file__).resolve().parents[1] / "configs" / "environments" / f"{environment_id}.json"
    try:
        gb = json.loads(p.read_text()).get("gpu_backend") or {}
    except (OSError, ValueError):
        return None
    dt = gb.get("control_dt")
    return float(dt) if isinstance(dt, (int, float)) else None


def is_gpu_env_id(environment_id: str) -> bool:
    return environment_id.startswith(("Brax-", "Playground-"))


def episode_facts(environment_id: str) -> str:
    """Prompt block: how episodes end, what `replace` mode drops, and how the reward is scaled."""
    lines = [
        "# How Episodes End and How Rewards Are Used (read before writing terms)",
        f"- Termination: {termination_note(environment_id)}",
        "- Evaluation scores fitness over the FULL horizon: steps after an early termination are filled with a "
        "penalty value (the fitness spec's `termination_value`, else min(worst value seen, 0)). Falling early "
        "therefore lowers fitness; it is not a free way to stop accumulating bad steps.",
        "- `base_reward_mode: replace` DROPS the env's own reward, including its alive/healthy bonus and "
        "termination penalties. If the env terminates on a fall, a reward whose per-step sum is negative makes "
        "falling attractive: keep the per-step total positive while the behaviour is good, or add an explicit "
        "survival term. `add` keeps the native reward and adds your terms on top.",
    ]
    if is_gpu_env_id(environment_id):
        dt = _control_dt(environment_id)
        dt_txt = f" (control dt = {dt:g} s)" if dt else ""
        lines.append(
            f"- GPU envs: your summed reward is multiplied by the control timestep dt{dt_txt} before PPO sees it, "
            "like the native rewards. Write terms at natural per-second magnitudes (weights around 0.1-10, terms "
            "mostly within [-1, 1]); do not pre-multiply by dt and do not add huge constants.")
    return "\n".join(lines)
