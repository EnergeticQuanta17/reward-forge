"""Our own MuJoCo Playground-style envs, registered into Playground's locomotion registry on first use.

``ensure_registered()`` is called by gpu_worker.envs before any registry lookup, so ``Playground-<Name>`` ids work
everywhere a stock Playground env does (training, eval, rendering, fitness).
"""
from __future__ import annotations

from typing import Any, Dict

_DONE = False

# Brax PPO settings per custom env (applied on top of Playground's generic locomotion defaults).
PPO: Dict[str, Dict[str, Any]] = {}
# "base" = the stock Playground env whose tuned Brax PPO config is the starting point.
_G1_PPO = dict(base="G1JoystickFlatTerrain", num_timesteps=200_000_000, num_evals=20, clipping_epsilon=0.2, num_resets_per_eval=1,
               entropy_cost=0.005,
               network_factory=dict(policy_hidden_layer_sizes=(512, 256, 128),
                                    value_hidden_layer_sizes=(512, 256, 128),
                                    policy_obs_key="state", value_obs_key="privileged_state"))
PPO["G1HandstandHold"] = dict(_G1_PPO, num_timesteps=100_000_000)
PPO["G1Handstand"] = dict(_G1_PPO)
PPO["G1HandstandHoldV2"] = dict(_G1_PPO, num_timesteps=100_000_000)
PPO["G1HandstandV2"] = dict(_G1_PPO)
PPO["G1HandstandV3"] = dict(_G1_PPO)


def ensure_registered() -> None:
    global _DONE
    if _DONE:
        return
    from mujoco_playground._src import locomotion
    from . import g1_handstand as h
    locomotion.register_environment("G1HandstandHold", h.G1Handstand, h.default_config)
    locomotion.register_environment("G1Handstand", h.G1HandstandKickup, h.kickup_config)
    locomotion.register_environment("G1HandstandHoldV2", h.G1HandstandHoldV2, h.default_config_v2)
    locomotion.register_environment("G1HandstandV2", h.G1HandstandKickupV2, h.kickup_config_v2)
    locomotion.register_environment("G1HandstandV3", h.G1HandstandKickupV3, h.kickup_config_v3)
    _DONE = True
