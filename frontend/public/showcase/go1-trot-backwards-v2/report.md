# Reward Forge Report: Playground-Go1JoystickFlatTerrain

**Forge ID:** `forge_e1bd5590bbd5`  
**Environment:** `Playground-Go1JoystickFlatTerrain` | **Algorithm:** `PPO` | **Date:** 2026-11-30T06:17:00.376913Z  

> **Validation Outcome:** Warning: the winning candidate was flagged (vlm_misaligned); every candidate had a serious flag. Task-trained reward scored 1.33 vs -0.04 for the untargeted default reward (reference only: the default optimises joystick tracking, not walking backwards; 3 seeds each; a fairer 5-seed re-test is in progress).

## 1. Goal Contract

> **Objective:** Trot backwards steadily while keeping the body level

- **Interpretation:**
  - Goal: trot backwards, keep torso level and upright
  - Success: mean backward velocity ≥ 0.5 m/s, low tilt
  - Exploit: standing still, flipping, or scooting don't count
  - Constraint: body must stay upright (up_z > 0.8)
  - Note: episodes run full 1000 steps, no early termination
- **Ground-Truth Fitness:** `Mean backward speed of the trunk in its own frame (m/s); falling over scores -1 per step`
  - Expression: `-state["base_lin_vel"][0] if state["up_z"] > 0.8 else -1.0`
  - Aggregate: `mean` (maximize)

## 2. Best Discovered Reward Policy

### Backward vel + diagonal trot (Generation 2)

**Strategy:** Refine potential/gait shaping: dominant clipped backward velocity plus diagonal-pair air-time symmetry, smooth anti-stall, upright, level-body, and lateral penalties.  
**Base Reward Mode:** `replace`  
**Evaluation Fitness Mean:** 0.03  

#### Reward Terms
| Term Name | Formula Expression | Weight | Intent |
|---|---|---|---|
| `back_vel` | `-clip(state["base_lin_vel"][0], -1.0, 1.0)` | 8.0 | Reward backward trunk velocity and penalize forward velocity, clipped for bounded gradients. |
| `trot_diag` | `min(clip(state["feet_air_time"][0] + state["feet_air_time"][3], 0.0, 0.4), clip(state["feet_air_time"][1] + state["feet_air_time"][2], 0.0, 0.4))` | 2.0 | Encourage diagonal foot pairs to share air time, shaping a trot gait. |
| `upright` | `max(0.0, state["up_z"])` | 0.8 | Small upright bonus to discourage falling without dominating. |
| `body_level` | `-(abs(state["gravity_body"][0]) + abs(state["gravity_body"][1]) + abs(state["forward_vec"][2]))` | 1.5 | Keep trunk roll, pitch, and nose angle near level. |
| `anti_stall` | `-max(0.0, 0.15 - max(0.0, -state["base_lin_vel"][0]))` | 3.0 | Smooth penalty when backward speed is below 0.15 m/s to prevent standing still. |
| `lateral` | `-abs(state["base_lin_vel"][1])` | 1.0 | Discourage sideways drift for steadier straight backward motion. |

## 3. Multi-Seed Validation vs Baseline

| Arm | Policy / Reward | Mean Fitness | 95% CI | Seeds |
|---|---|---|---|---|
| **Baseline** | Default environment reward | -0.04 | [-0.06, -0.01] | 3 |
| **Forge Winner** | Backward vel + diagonal trot | 1.33 | [1.29, 1.36] | 3 |

**Paired difference (winner − baseline):** 1.37 (95% CI [+1.35, +1.40], 3 paired seeds)

**Outcome Summary:** The task-trained reward scored higher than the untargeted default reward on the task metric. This is a reference comparison only, not a claim of superiority. Evidence level: exploratory (not claim-ready).

## 4. Reward Hacking & Anomaly Audit

The automated detector identified the following anomalous candidates during search:

- **velocity-matching with upright bonus** (Gen 1):
  - `[HIGH] single_term_dominance`: Term 'upright_bonus' consumed 92.0% of total shaped reward, and fitness did not improve meaningfully over a random policy.
  - `[WARN] stalling`: Agent stayed alive for max duration (1000.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 0/10): The agent maintains a static, crouched standing pose on the flat terrain throughout the entire episode. While the body remains level and the robot is upright, there is absolutely no forward or backward movement observed in the keyframes.
- **potential-based with gait shaping** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (623.8 steps) without improving fitness beyond random baseline (-0.01 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent fails to execute a backward trot. It remains in a static, awkward crouching posture for the majority of the episode without moving backwards, and ultimately collapses onto the floor in the final frame.
- **threshold-based with stability gate** (Gen 1):
  - `[HIGH] single_term_dominance`: Term 'stability_gate' consumed 92.6% of total shaped reward, and fitness did not improve meaningfully over a random policy.
  - `[WARN] stalling`: Agent stayed alive for max duration (1000.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent remains almost completely stationary across all six keyframes, holding a static standing pose on flat terrain. There is no visible backward translation or trotting gait; the body stays roughly level but does not move.
- **Backward vel + anti-stall** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (94.8 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent remains standing upright in a static pose for the first half of the episode, failing to initiate backward locomotion. In the final frames, the robot loses stability and collapses onto the floor, ending the episode in a fallen state.
- **Backward vel + diagonal trot** (Gen 2):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot fails to execute a steady backward trot; instead, it begins in a crouched posture, moves erratically with a significant tilt, and ultimately collapses onto its side, losing its upright orientation completely.
- **Time-gated anti-stall gait** (Gen 2):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent attempts to move but exhibits highly unstable gait patterns, struggling to maintain a level posture. In the final frame, the robot completely collapses onto its side, indicating a failure to maintain balance during the locomotion attempt.

## 5. Provenance

- **Prompt Template:** `forge-v2`
- **Reward design engine:** `local`
- **Model / client:** `qwen3.8-27b-iq4xs-offload (UD-IQ4_XS)`
- **LLM usage:** 51,620 tokens ($0.0000)

---
*Generated automatically by RL Studio — Reward Forge*