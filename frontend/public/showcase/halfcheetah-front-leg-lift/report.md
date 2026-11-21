# Reward Forge Report: HalfCheetah-v5

**Forge ID:** `forge_b29ca203afad`  
**Environment:** `HalfCheetah-v5` | **Algorithm:** `PPO` | **Date:** 2026-11-13T15:18:15.760824Z  

> **Validation Outcome:** Forge reward beat the default reward on fitness: 0.41 vs 0.06 (+538.4%, 95% CI [+0.24, +0.41], 3 seeds each).

## 1. Goal Contract

> **Objective:** half cheetah lifting front leg as high as possible

- **Interpretation:**
  - Goal: raise front foot as high as possible
  - Success: mean upright-gated front_foot_z >= 0.35 m (rest ~0.09)
  - Exploit: rearing over or flipping past 0.8 rad doesn't count
  - Constraint: back foot stays near ground
  - Note: 1M search / 1M validation steps per run
- **Ground-Truth Fitness:** `Mean world height of the front foot in metres (info['front_foot_z']), counted only while torso pitch |angle| < 0.8 rad (else 0)`
  - Expression: `info['front_foot_z'] if abs(info['torso_angle']) < 0.8 else 0.0`
  - Aggregate: `mean` (maximize)

## 2. Best Discovered Reward Policy

### guarded_lift (Generation 0)

**Strategy:** Pay for front-foot height above rest only while upright, plus the same dense pitch guard and upright bonus.  
**Base Reward Mode:** `replace`  
**Evaluation Fitness Mean:** 0.2965  

#### Reward Terms
| Term Name | Formula Expression | Weight | Intent |
|---|---|---|---|
| `lift` | `clip(info['front_foot_z'] - 0.15, 0, 0.85) if abs(info['torso_angle']) < 0.7 else 0.0` | 10.0 | Height above rest while upright. |
| `pitch_guard` | `clip(abs(info['torso_angle']) - 0.5, 0, 3.0)` | -5.0 | Prevent rearing over / flipping. |
| `alive` | `1.0 if abs(info['torso_angle']) < 0.8 else 0.0` | 1.0 | Upright bonus. |

## 3. Multi-Seed Validation vs Baseline

| Arm | Policy / Reward | Mean Fitness | 95% CI | Seeds |
|---|---|---|---|---|
| **Baseline** | Default environment reward | 0.06 | [0.01, 0.18] | 3 |
| **Forge Winner** | guarded_lift | 0.41 | [0.41, 0.42] | 3 |

**Paired difference (winner − baseline):** 0.35 (95% CI [+0.24, +0.41], 3 paired seeds)

**Outcome Summary:** The Forge reward beat the default reward; the confidence interval excludes zero. Evidence level: exploratory (not claim-ready).

## 4. Reward Hacking & Anomaly Audit

The automated detector identified the following anomalous candidates during search:

- **leg_vs_body** (Gen 0):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): Rears up, then flips onto its back and waves its legs in the air. Most of the episode is spent upside down; it scores only during the brief upright phase.
- **guarded_lift_hold** (Gen 1):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): In the recorded rollout it lifts the front leg, then rears over and spends the rest of the episode on its back with its legs up. Fitness 0.30 comes from the upright parts across seeds.
- **tight_guard_rate** (Gen 1):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): Starts upright with a raised front leg, then tips over backward and stays flipped for the rest of the recorded episode.

## 5. Provenance

- **Prompt Template:** `forge-v2`
- **Reward design engine:** `MCP agent`
- **Model / client:** `claude-code 2.1.323 (model: claude-opus-5-5)`
- **LLM usage:** — (runs on your own agent plan)

---
*Generated automatically by RL Studio — Reward Forge*