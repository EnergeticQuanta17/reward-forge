# Reward Forge Report: Hopper-v5

**Forge ID:** `forge_002234cb1dfe`  
**Environment:** `Hopper-v5` | **Algorithm:** `PPO` | **Date:** 2026-11-15T15:37:12.240938Z  

> **Validation Outcome:** Forge reward beat the default reward on Backward distance travelled (m): 4.15 vs -8.75 (+12.90, 95% CI [+12.72, +13.11], 3 seeds each).

## 1. Goal Contract

> **Objective:** Teach the hopper to hop backwards: travel as far as possible in the -x direction in one episode, staying upright and actually hopping rather than falling or sliding backwards.

- **Interpretation:**
  - Goal: hop in -x direction, torso upright
  - Success: at least 2 m backwards before the episode ends
  - Exploit: falling backwards once doesn't count, episode terminates
  - Note: unhealthy pose terminates, so staying alive is required
- **Ground-Truth Fitness:** `Backward distance travelled (m)`
  - Expression: `-info['x_position']`
  - Aggregate: `final` (maximize)

## 2. Best Discovered Reward Policy

### Upright-gated backward speed (Generation 2)

**Strategy:** Backward velocity only counts while the torso is near vertical, so it can't gain distance by leaning into a fall; alive bonus tied to uprightness.  
**Base Reward Mode:** `replace`  
**Evaluation Fitness Mean:** 3.9654  

#### Reward Terms
| Term Name | Formula Expression | Weight | Intent |
|---|---|---|---|
| `gated_speed` | `clip(-info['x_velocity'], -2, 3) * (1.0 if abs(obs[1]) < 0.3 else 0.2)` | 2.0 | Backward speed, worth most when upright. |
| `upright_alive` | `clip(cos(obs[1]), 0, 1)` | 0.8 | Survival bonus scaled by uprightness. |
| `ctrl_cost` | `action[0]**2 + action[1]**2 + action[2]**2` | -0.002 | Tiny torque cost. |

## 3. Multi-Seed Validation vs Baseline

| Arm | Policy / Reward | Mean Fitness | 95% CI | Seeds |
|---|---|---|---|---|
| **Baseline** | Default environment reward | -8.75 | [-9.08, -8.57] | 3 |
| **Forge Winner** | Upright-gated backward speed | 4.15 | [4.03, 4.30] | 3 |

**Paired difference (winner − baseline):** 12.90 (95% CI [+12.72, +13.11], 3 paired seeds)

**Finalists re-tested on fresh seeds:** Upright-gated backward speed 4.15 (search 3.97), Backward progress + hop height 4.07 (search 3.81). The winner is the best on validation.

**Outcome Summary:** The Forge reward beat the default reward; the confidence interval excludes zero. Evidence level: exploratory (not claim-ready).

## 4. Reward Hacking & Anomaly Audit

The automated detector identified the following anomalous candidates during search:

- **Stronger progress, lighter alive** (Gen 2):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): Leans backwards into a fall every episode (100% termination at ~217 steps); distance comes from the dive.

## 5. Provenance

- **Prompt Template:** `forge-v2`
- **Reward design engine:** `MCP agent`
- **Model / client:** `claude-code 2.1.325`
- **LLM usage:** — (runs on your own agent plan)

---
*Generated automatically by RL Studio — Reward Forge*