# Reward Forge Report: Playground-Go1Footstand

**Forge ID:** `forge_959add87c7fb`  
**Environment:** `Playground-Go1Footstand` | **Algorithm:** `PPO` | **Date:** 2026-12-08T18:04:41.530787Z  

> **Validation Outcome:** Forge reward scored 0.97 on fitness; no significant advantage over the fair baselines: fitness-direct baseline 0.98 (-1.6%, 95% CI [-0.05, +0.02], Holm-adjusted p=0.291); untargeted default reward 0.00 (+0.97, 95% CI [+0.93, +1.01], Holm-adjusted p=0.000) (4 training seeds per arm). Reference only (the untargeted default reward optimises a different objective): 0.00. Exploratory, not claim-ready.

## 1. Goal Contract

> **Objective:** Stand up tall on the hind legs like a meerkat: trunk vertical with the nose up and the front legs off the ground

- **Interpretation:**
  - Goal: meerkat stand, trunk vertical, nose up
  - Success: forward axis up, front feet clear, stable
  - Exploit: lying flat or flipping upside down
  - Constraint: front legs off ground, no falling
  - Note: env ends on fall; trunk height ~0.53m
- **Ground-Truth Fitness:** `Fraction of the episode spent standing up on the hind FEET: trunk nose pointing up (forward_vec z >= 0.8) AND trunk at least 0.45 m high. Playground's footstand keyframe has the trunk at 0.54 m; walking on the hind knees with the trunk upright sits at 0.34-0.40 m (fitness_direct, jobs 249) and must not count, nor lying on the back with the nose up.`
  - Expression: `1.0 if (state["forward_vec"][2] >= 0.8 and state["torso_z"] >= 0.45) else 0.0`
  - Aggregate: `mean` (maximize)

## 2. Best Discovered Reward Policy

### threshold-reward (Generation 3)

**Strategy:** New strategy using a threshold-based reward that only gives credit when the agent is close to the target height and pose.  
**Base Reward Mode:** `replace`  
**Evaluation Fitness Mean:** 0.982  

#### Reward Terms
| Term Name | Formula Expression | Weight | Intent |
|---|---|---|---|
| `threshold_reward` | `clip((state["torso_z"] - 0.45) / 0.08, 0.0, 1.0) * clip(state["forward_vec"][2], 0.0, 1.0)` | 3.0 |  |
| `front_feet_off` | `clip(min(state["feet_height"][0], state["feet_height"][1]), 0.0, 0.2) / 0.2` | 1.0 |  |
| `alive_bonus` | `1.0` | 0.1 |  |

## 3. Multi-Seed Validation vs Baselines

Unit of analysis: one trained policy per training seed. Welch t-test with a t-based 95% CI of the difference (Forge minus baseline), Mann-Whitney U as a rank-based check, Holm correction across baseline arms.

| Arm | Mean fitness | 95% CI | Seeds | Forge - arm (95% CI) | Holm-adj. p (Welch / MWU) | Forge beats it |
|---|---|---|---|---|---|---|
| **Forge winner** (threshold-reward) | 0.97 | [0.93, 1.01] | 4 | — | — | — |
| Fitness-direct (PPO on the fitness expression) | 0.98 | [0.98, 0.98] | 4 | -0.02 [-0.05, +0.02] | 0.291 / 0.057 | no |
| Expert reward (the environment's hand-tuned reward for this task) | 0.00 | [0.00, 0.00] | 4 | 0.97 [+0.93, +1.01] | 0.000 / 0.057 | yes |
| default_targeted | skipped | — | — | — | — | not a Playground joystick env (the native reward has no goal-command knob) |

**Finalists re-tested on fresh seeds:** threshold-reward 0.97 (search 0.98), progressive-height 0.90 (search 0.75). The winner is the best on validation.

**Outcome Summary:** No significant difference from at least one fair baseline arm after Holm correction. Evidence level: exploratory (not claim-ready).

Not claim-ready because: some treatment training seeds failed, are missing or incomplete; only 4 treatment training seeds (need >= 5); some 'default' training seeds failed, are missing or incomplete; only 4 'default' training seeds (need >= 5); some 'fitness_direct' training seeds failed, are missing or incomplete; only 4 'fitness_direct' training seeds (need >= 5).

**Visual judge on the validated policy** (training seed 11, 100000000 steps): alignment 9/10, matches goal: True. The robot starts on all fours, then transitions into a vertical standing pose on its hind legs with the front legs raised off the ground and the trunk upright, maintaining the meerkat-like stance for the remainder of the episode.

**Search protocol:** Candidates were scored on ONE training seed (42) at partial budgets and cut by successive halving; early rungs are noisy and may drop a late bloomer. Only the multi-seed validation numbers are evidence; search scores are for selection.

> ⚠ **Caveat:** Both arms reached the same score (likely the episode ceiling); this fitness cannot distinguish them. Use a fitness that measures the goal behaviour directly.

## 4. Reward Hacking & Anomaly Audit

The automated detector identified the following anomalous candidates during search:

- **nose-up-pose** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 0/10): The agent remains in a standard four-legged standing pose on all four legs throughout the entire episode. It does not attempt to stand on its hind legs or lift its front paws off the ground.
- **survival-pose** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **velocity-matching** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **hierarchical-pose** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **progress-threshold-refined** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent starts in a normal quadruped stance on all four legs and never transitions to a footstand; it remains in a low walking/standing posture across all keyframes.
- **joint-imitation-refined** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **hierarchical-pose-refined** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **potential-shaping-refined** (Gen 2):
  - `[HIGH] single_term_dominance`: Term 'pose_potential' consumed 90.0% of total shaped reward, and fitness did not improve meaningfully over a random policy.
  - `[HIGH] early_termination_exploit`: Average episode length (53.9 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent starts in a standard quadruped walking pose, then transitions into an upright stance on its hind legs with the trunk roughly vertical and the nose pointing upward. However, the posture is unstable and the robot begins to topple forward onto its front legs/chest by the final frame.
- **survival-pose-refined** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent remains in a standard quadruped walking or standing posture on all four legs throughout the episode, showing no attempt to stand on hind legs or raise its front legs off the ground.
- **velocity-matching-refined** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent starts in a standing pose on all four legs and then collapses into a prone, sprawled position on the ground, remaining flat on the floor for the rest of the episode.
- **strict-verticality** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **dynamic-balance** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **height-gated-nose** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (91.9 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The agent begins in a standard quadruped stance, then transitions into a vertical upright posture on its hind legs with the front legs raised. However, the trunk is not vertical with the nose up; instead, it pitches backward so the rear faces upward, and the front legs are splayed out horizontally rather than held close. The posture becomes increasingly unstable and the agent topples over onto its side by the end of the episode.
- **joint-imitation-height** (Gen 3):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **dynamic-balance-height** (Gen 3):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **foot-lift-focus** (Gen 3):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **joint-height-hybrid** (Gen 3):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **stability-height** (Gen 3):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 0/10): The robot starts in a standard quadruped standing pose on all four legs, then transitions to a low, collapsed posture on the ground. It never attempts to stand on its hind legs or raise its front legs.

## Successive Halving

sequential successive halving (eta=2): rung i trains alive candidates to the cumulative budget, the worse half by evaluated fitness is eliminated, survivors resume from params (optimizer state and LR schedule restart; observation normalizer is restored)

Rung schedule (cumulative env steps): rung 0: 12,500,000, rung 1: 25,000,000, rung 2: 50,000,000

- Generation 1 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g0_0=0.00, g0_1=0.00, g0_2=0.00, g0_3=0.04, g0_4=0.00, g0_5=0.00, g0_6=0.00, g0_7=0.00]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g0_1=0.00, g0_3=0.03, g0_6=0.00, g0_7=0.00]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 2 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g1_0=0.00, g1_1=0.00, g1_2=0.00, g1_3=0.00, g1_4=0.00, g1_5=0.00, g1_6=0.00, g1_7=0.00]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g1_0=0.00, g1_1=0.00, g1_3=0.00, g1_7=0.00]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 3 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g2_0=0.06, g2_1=0.00, g2_2=0.00, g2_3=0.00, g2_4=0.00, g2_5=0.02, g2_6=0.00, g2_7=0.12]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g2_0=0.13, g2_3=0.43, g2_5=0.00, g2_7=0.14]; kept 2, eliminated 2
  - survivors at full budget: 2

## 5. Provenance

- **Prompt Template:** `forge-v2`
- **Reward design engine:** `local`
- **Model / client:** `qwen3.8-27b-iq4xs-offload (UD-IQ4_XS)`
- **LLM usage:** 141,857 tokens ($0.0000)

---
*Generated automatically by RL Studio — Reward Forge*