# Reward Forge Report: HalfCheetah-v5

**Forge ID:** `forge_f03f739ba546`  
**Environment:** `HalfCheetah-v5` | **Algorithm:** `PPO` | **Date:** 2026-11-15T15:37:00.167155Z  

> **Validation Outcome:** Forge reward beat the default reward on Net backward somersaults per episode: 4.25 vs -0.54 (+4.79, 95% CI [+4.17, +5.61], 3 seeds each).

## 1. Goal Contract

> **Objective:** Make the cheetah do continuous backflips: as many full backward somersaults as possible in one episode, landing each one and flipping again rather than lying on its back.

- **Interpretation:**
  - Goal: rotate torso backwards (nose up, over the back) repeatedly
  - Success: at least 5 full backward rotations per 1000-step episode
  - Exploit: lying on its back or rocking in place doesn't count
  - Exploit: front flips count negative, they undo progress
  - Note: no termination; torso pitch angle is unwrapped, so it counts flips
- **Ground-Truth Fitness:** `Net backward somersaults per episode`
  - Expression: `-obs[1] / 6.2832`
  - Aggregate: `final` (maximize)

## 2. Best Discovered Reward Policy

### Angle delta + stuck penalty (Generation 2)

**Strategy:** Candidate 2 with the angle-delta rotation reward instead of angular velocity, keeping the penalty for resting upside down.  
**Base Reward Mode:** `replace`  
**Evaluation Fitness Mean:** 5.0497  

#### Reward Terms
| Term Name | Formula Expression | Weight | Intent |
|---|---|---|---|
| `rot_progress` | `clip((prev_obs[1] - obs[1]) * 20, -5, 5)` | 1.0 | Reward each step of backward rotation. |
| `stuck_on_back` | `1.0 if cos(obs[1]) < -0.5 and abs(obs[10]) < 1.0 else 0.0` | -1.0 | Penalise lying upside down without rotating. |
| `airtime` | `clip(info['torso_z'] - 0.6, 0, 0.6)` | 2.0 | Encourage aerial rotation. |
| `ctrl_cost` | `action[0]**2 + action[1]**2 + action[2]**2 + action[3]**2 + action[4]**2 + action[5]**2` | -0.03 | Mild torque cost. |

## 3. Multi-Seed Validation vs Baseline

| Arm | Policy / Reward | Mean Fitness | 95% CI | Seeds |
|---|---|---|---|---|
| **Baseline** | Default environment reward | -0.54 | [-0.54, -0.53] | 3 |
| **Forge Winner** | Angle delta + stuck penalty | 4.25 | [3.63, 5.07] | 3 |

**Paired difference (winner − baseline):** 4.79 (95% CI [+4.17, +5.61], 3 paired seeds)

**Finalists re-tested on fresh seeds:** Angle delta + stuck penalty 4.25 (search 5.05), Rotation progress + airtime 2.46 (search 4.32). The winner is the best on validation.

**Outcome Summary:** The Forge reward beat the default reward; the confidence interval excludes zero. Evidence level: exploratory (not claim-ready).

## 4. Reward Hacking & Anomaly Audit

The automated detector identified the following anomalous candidates during search:

- **Backward spin rate** (Gen 1):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): Does about half a backflip, then lies on its back for the rest of the episode wiggling its legs.

## 5. Provenance

- **Prompt Template:** `forge-v2`
- **Reward design engine:** `MCP agent`
- **Model / client:** `claude-code 2.1.325`
- **LLM usage:** — (runs on your own agent plan)

---
*Generated automatically by RL Studio — Reward Forge*