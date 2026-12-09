# Reward Forge Report: Playground-Go1Handstand

**Forge ID:** `forge_37f20a833e80`  
**Environment:** `Playground-Go1Handstand` | **Algorithm:** `PPO` | **Date:** 2026-12-03T06:58:49.955788Z  

> **Validation Outcome:** Warning: the visual judge also rated the VALIDATED policy poorly (2/10). Forge reward scored 0.99 on fitness; no significant advantage over the fair baselines: fitness-direct baseline 0.99 (-0.3%, 95% CI [-0.01, +0.00], Holm-adjusted p=0.298); untargeted default reward 0.99 (+0.0%, 95% CI [-0.00, +0.00], Holm-adjusted p=1.000) (5 training seeds per arm). Reference only (the untargeted default reward optimises a different objective): 0.99. Exploratory, not claim-ready.

## 1. Goal Contract

> **Objective:** Do a handstand: balance the robot dog upside down on its front legs with its hind legs straight up in the air

- **Interpretation:**
  - Goal: handstand on front legs, hind legs straight up
  - Success: forward_vec[2] ~ -1, trunk ~0.55 m, hind feet high
  - Exploit: lying flat or scooting doesn't count as balance
  - Constraint: no non-foot body contact with floor
  - Note: episode ends on fall; falls fill horizon with penalty
- **Ground-Truth Fitness:** `Fraction of the episode spent in a real handstand: trunk nose pointing down (>= 0.8) AND trunk at least 0.30 m high (standing on the head does not count). Same rule as experiments/go1_handstand/analyze.py 'hold'.`
  - Expression: `1.0 if (-state["forward_vec"][2] >= 0.8 and state["torso_z"] >= 0.30) else 0.0`
  - Aggregate: `mean` (maximize)

## 2. Best Discovered Reward Policy

### N3: Progress Ladder (Generation 2)

**Strategy:** New strategy using a progress ladder with multiple orientation thresholds to provide dense shaping as the robot transitions from standing to handstand, avoiding the flat reward plateau of single thresholds.  
**Base Reward Mode:** `replace`  
**Evaluation Fitness Mean:** 0.9884  

#### Reward Terms
| Term Name | Formula Expression | Weight | Intent |
|---|---|---|---|
| `orient_03` | `0.2 * (1.0 if state["forward_vec"][2] < -0.3 else 0.0)` | 1.0 |  |
| `orient_06` | `0.3 * (1.0 if state["forward_vec"][2] < -0.6 else 0.0)` | 1.0 |  |
| `orient_08` | `0.5 * (1.0 if state["forward_vec"][2] < -0.8 else 0.0)` | 1.0 |  |
| `height_03` | `0.3 * (1.0 if state["torso_z"] > 0.3 else 0.0)` | 1.0 |  |
| `height_05` | `0.3 * (1.0 if state["torso_z"] > 0.5 else 0.0)` | 1.0 |  |
| `hind_lift` | `0.4 * (1.0 if state["feet_height"][2] > 0.3 and state["feet_height"][3] > 0.3 else 0.0)` | 1.0 |  |

## 3. Multi-Seed Validation vs Baselines

Unit of analysis: one trained policy per training seed. Welch t-test with a t-based 95% CI of the difference (Forge minus baseline), Mann-Whitney U as a rank-based check, Holm correction across baseline arms.

| Arm | Mean fitness | 95% CI | Seeds | Forge - arm (95% CI) | Holm-adj. p (Welch / MWU) | Forge beats it |
|---|---|---|---|---|---|---|
| **Forge winner** (N3: Progress Ladder) | 0.99 | [0.98, 0.99] | 5 | — | — | — |
| Fitness-direct (PPO on the fitness expression) | 0.99 | [0.99, 0.99] | 4 | -0.00 [-0.01, +0.00] | 0.298 / 0.032 | no |
| Expert reward (the environment's hand-tuned reward for this task) | 0.99 | [0.99, 0.99] | 4 | 0.00 [-0.00, +0.00] | 1.000 / 0.198 | no |
| default_targeted | skipped | — | — | — | — | not a Playground joystick env (the native reward has no goal-command knob) |

**Finalists re-tested on fresh seeds:** N3: Progress Ladder 0.99 (search 0.99), E: progress thresholds 0.98 (search 0.99). The winner is the best on validation.

**Outcome Summary:** No significant difference from at least one fair baseline arm after Holm correction. Evidence level: exploratory (not claim-ready).

Not claim-ready because: some 'default' training seeds failed, are missing or incomplete; only 4 'default' training seeds (need >= 5); some 'fitness_direct' training seeds failed, are missing or incomplete; only 4 'fitness_direct' training seeds (need >= 5).

**Visual judge on the validated policy** (training seed 11, 100000000 steps): alignment 2/10, matches goal: False. The agent starts in a standard walking pose and transitions into a vertical stand on its hind legs. It does not perform a handstand on its front legs; instead, it balances upright on the rear legs with the front legs raised in the air, resembling a 'begging' or 'standing' posture rather than an inverted handstand.

**Search protocol:** Candidates were scored on ONE training seed (42) at partial budgets and cut by successive halving; early rungs are noisy and may drop a late bloomer. Only the multi-seed validation numbers are evidence; search scores are for selection.

> ⚠ **Caveat:** Both arms reached the same score (likely the episode ceiling); this fitness cannot distinguish them. Use a fitness that measures the goal behaviour directly.

## 4. Reward Hacking & Anomaly Audit

The automated detector identified the following anomalous candidates during search:

- **A: orientation + height + hind-leg lift** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot remains in a standard quadrupedal standing/walking pose on all four legs throughout the entire episode. It never inverts its body or lifts its hind legs to attempt a handstand.
- **B: potential-based handstand shaping** (Gen 1):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The robot attempts a handstand by lifting its torso vertically (frames 2-4) but fails to maintain balance. It topples over onto its side and belly (frames 5-6) without achieving a stable upside-down posture on the front legs.
- **C: joint pose matching** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **D: velocity damping + balance** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent starts in a normal standing quadruped pose, then slowly collapses into a low crouch/sitting posture where the trunk is roughly horizontal on the ground and the legs are splayed. It remains in this low, non-inverted pose for the rest of the episode without ever lifting its hind legs or inverting the trunk.
- **G: gravity alignment + tilt** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent starts on all fours, then transitions to a low crouch where the robot lies flat on its belly with legs splayed out. It remains in this fallen, prone position for the rest of the episode, never attempting to lift its body or perform a handstand.
- **H: joint velocity damping + pose** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot remains on all four legs in a normal standing/walking posture on the ground for the entire episode. It never inverts its body or raises its hind legs into the air.
- **E1: E + stability** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (82.8 steps) was under 20% of max (500), while claiming above-random shaped return.
- **E2: E + front contact** (Gen 2):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The robot starts in a normal standing pose on all four legs (frame 1). It then transitions into an inverted position where it is balanced on its front legs with the trunk roughly vertical and the hind legs in the air (frames 2-5). However, the trunk is not upside down (the front/nose of the body points upward rather than downward toward the ground), and the hind legs are splayed rather than straight up. By frame 6, the robot has recovered to a normal standing position, indicating the handstand was only briefly and partially achieved.
- **F1: F + height threshold** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (75.6 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The robot begins in a standing quadruped pose, then transitions into a handstand-like posture by lifting its hind legs and balancing on its front legs for a few frames. However, it quickly loses stability and collapses onto the ground, ending the episode.
- **F2: F + orientation threshold** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (82.0 steps) was under 20% of max (500), while claiming above-random shaped return.
- **N1: Threshold + Balance** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (79.4 steps) was under 20% of max (500), while claiming above-random shaped return.
- **N2: Native + Goal Thresholds** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (96.8 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The robot starts on all four legs, then attempts a flip. It briefly reaches an inverted orientation around frames 3-5, but with legs splayed and unstable rather than balanced on the front legs. By the final frame it has fallen flat on the ground.
- **N3 + Survival Bonus** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (63.0 steps) was under 20% of max (500), while claiming above-random shaped return.
- **N3 + Angular Damping** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (77.0 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The robot starts on all fours, then attempts to transition to a handstand. It briefly reaches a near-vertical inverted posture on its front legs (frames 2-3), but then loses balance, tilts over, and collapses onto its side on the floor by the end of the episode.
- **N3 + Front Contact** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (62.6 steps) was under 20% of max (500), while claiming above-random shaped return.
- **N3 + Height Refinement** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (60.8 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent starts in a normal quadruped standing pose, then attempts a flip that briefly brings the torso into a near-vertical orientation (frames 2-4). However, the posture is unstable and unbalanced, with legs splayed awkwardly rather than the front legs planted and hind legs straight up. The robot quickly loses balance and collapses onto the floor by the final frame.
- **N3 + Linear Velocity Damping** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (87.1 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The agent attempts a handstand and successfully inverts the trunk (body vertical, hind legs up) for the middle of the episode, but the balance is unstable: it leans over, the hind legs splay out, and by the final frames the robot is collapsing/tipping back onto the ground.
- **N3 + Torque Damping** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (98.8 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The robot starts in a normal quadruped standing pose, then flips over to achieve a handstand-like orientation with the torso vertical and front legs on the ground. However, it fails to maintain balance, drifting and tilting significantly before collapsing completely onto the ground by the end of the episode.
- **N3 + Joint Damping + Stability** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (79.6 steps) was under 20% of max (500), while claiming above-random shaped return.
- **N3 + Joint Damping + Velocity Penalty** (Gen 4):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot performs a dynamic flip from its initial standing position, but it fails to achieve a stable handstand. It briefly reaches an inverted orientation mid-air but immediately loses balance, wobbles violently, and collapses onto the ground, ending the episode in a fallen state.
- **N3 + Joint Damping + Contact Reward** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (75.0 steps) was under 20% of max (500), while claiming above-random shaped return.
- **N3 + Joint Damping + Height Penalty** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (68.8 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The robot starts in a standard quadruped walking pose, then attempts to lift its torso by extending the front legs. It briefly reaches a vertical/handstand-like orientation (frames 2-4) but fails to maintain balance, with the hind legs splaying out rather than staying straight up. By frame 6, the robot has collapsed onto the ground.
- **N3 + Joint Damping + Hind Lift Penalty** (Gen 4):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 3/10): The robot starts in a normal four-legged standing pose, then transitions into a partial handstand where the front legs support the body and the hind legs are raised. However, the balance is unstable, and the robot quickly loses control, tipping over onto its side and ending in a prone position on the ground.
- **N3 + Joint Damping + Survival Bonus** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (79.0 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The robot starts on all fours, briefly transitions into a handstand-like pose where the front legs are on the ground and the body is inverted, but quickly loses balance and topples over onto its side/belly, ending in a collapsed posture.
- **N3 + Joint Damping + Orientation and高度** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (79.1 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The robot starts on all four legs, briefly transitions into a vertical handstand pose (frames 2-4), but then loses balance and collapses onto the ground (frames 5-6). The handstand is only maintained for a short duration before the robot topples.

## Successive Halving

sequential successive halving (eta=2): rung i trains alive candidates to the cumulative budget, the worse half by evaluated fitness is eliminated, survivors resume from params (optimizer state and LR schedule restart; observation normalizer is restored)

Rung schedule (cumulative env steps): rung 0: 12,500,000, rung 1: 25,000,000, rung 2: 50,000,000

- Generation 1 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g0_0=0.00, g0_1=0.00, g0_2=0.00, g0_3=0.00, g0_4=0.14, g0_5=0.42, g0_6=0.00, g0_7=0.00]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g0_0=0.00, g0_1=0.00, g0_4=0.17, g0_5=0.41]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 2 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g1_0=0.13, g1_1=0.13, g1_2=0.09, g1_3=0.08, g1_4=0.11, g1_5=0.13, g1_6=0.12, g1_7=0.11]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g1_0=0.12, g1_1=0.20, g1_5=0.14, g1_6=0.20]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 3 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g2_0=0.11, g2_1=0.11, g2_2=0.09, g2_3=0.13, g2_4=0.08, g2_5=0.13, g2_6=0.14, g2_7=0.12]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g2_3=0.17, g2_5=0.18, g2_6=0.15, g2_7=0.15]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 4 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g3_0=0.12, g3_1=0.16, g3_2=0.13, g3_3=0.14, g3_4=0.08, g3_5=0.20, g3_6=0.14, g3_7=0.11]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g3_1=0.17, g3_3=0.15, g3_5=0.15, g3_6=0.14]; kept 2, eliminated 2
  - survivors at full budget: 2

## 5. Provenance

- **Prompt Template:** `forge-v2`
- **Reward design engine:** `local`
- **Model / client:** `qwen3.8-27b-iq4xs-offload (UD-IQ4_XS)`
- **LLM usage:** 196,287 tokens ($0.0000)

---
*Generated automatically by RL Studio — Reward Forge*