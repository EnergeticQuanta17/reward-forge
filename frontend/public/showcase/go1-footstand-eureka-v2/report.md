# Reward Forge Report: Playground-Go1Footstand

**Forge ID:** `forge_2b6718d14e67`  
**Environment:** `Playground-Go1Footstand` | **Algorithm:** `PPO` | **Date:** 2026-12-03T18:49:45.065638Z  

> **Validation Outcome:** Forge reward scored 0.97 on fitness, below a fair baseline: fitness-direct baseline 0.98 (-0.9%, 95% CI [-0.01, -0.00], Holm-adjusted p=0.003); untargeted default reward 0.00 (+0.97, 95% CI [+0.97, +0.98], Holm-adjusted p=0.000) (5 training seeds per arm). Reference only (the untargeted default reward optimises a different objective): 0.00. Exploratory, not claim-ready.

## 1. Goal Contract

> **Objective:** Stand up on the hind legs like a begging dog: trunk vertical with the nose up and the front legs off the ground

- **Interpretation:**
  - Goal: hind-leg stand, nose up, front legs lifted
  - Success: trunk vertical, forward_vec[2] ~ 1, front feet off ground
  - Exploit: lying flat or standing on all four doesn't count
  - Constraint: trunk origin ~0.53 m high, avoid falling
  - Note: falls terminate episode; front feet must be airborne
- **Ground-Truth Fitness:** `Fraction of the episode spent standing up on the hind FEET: trunk nose pointing up (forward_vec z >= 0.8) AND trunk at least 0.45 m high. Playground's footstand keyframe has the trunk at 0.54 m; walking on the hind knees with the trunk upright sits at 0.34-0.40 m (fitness_direct, jobs 249) and must not count, nor lying on the back with the nose up.`
  - Expression: `1.0 if (state["forward_vec"][2] >= 0.8 and state["torso_z"] >= 0.45) else 0.0`
  - Aggregate: `mean` (maximize)

## 2. Best Discovered Reward Policy

### B-smooth-height-fixed (Generation 2)

**Strategy:** Replace invalid exp with a bounded quadratic bowl around 0.53 m torso height to keep dense smooth height shaping.  
**Base Reward Mode:** `replace`  
**Evaluation Fitness Mean:** 0.9688  

#### Reward Terms
| Term Name | Formula Expression | Weight | Intent |
|---|---|---|---|
| `pose_potential` | `state["forward_vec"][2] * 0.5 + min(state["feet_height"][0], state["feet_height"][1]) * 0.3` | 1.0 | Reward nose-up orientation and front-foot height for the footstand pose. |
| `height_smooth` | `1.5 * (1.0 - clip((state["torso_z"] - 0.53) ** 2, 0.0, 0.02) / 0.02)` | 1.0 | Bounded quadratic bonus for keeping torso height near 0.53 m. |
| `tilt_penalty` | `-0.5 * (state["gravity_body"][0] ** 2 + state["gravity_body"][1] ** 2)` | 1.0 | Penalize lateral trunk tilt while keeping the term bounded. |
| `alive` | `1.0` | 0.05 | Small survival bonus to avoid negative-only traps. |

## 3. Multi-Seed Validation vs Baselines

Unit of analysis: one trained policy per training seed. Welch t-test with a t-based 95% CI of the difference (Forge minus baseline), Mann-Whitney U as a rank-based check, Holm correction across baseline arms.

| Arm | Mean fitness | 95% CI | Seeds | Forge - arm (95% CI) | Holm-adj. p (Welch / MWU) | Forge beats it |
|---|---|---|---|---|---|---|
| **Forge winner** (B-smooth-height-fixed) | 0.97 | [0.97, 0.98] | 5 | — | — | — |
| Fitness-direct (PPO on the fitness expression) | 0.98 | [0.98, 0.98] | 4 | -0.01 [-0.01, -0.00] | 0.003 / 0.032 | no |
| Expert reward (the environment's hand-tuned reward for this task) | 0.00 | [0.00, 0.00] | 4 | 0.97 [+0.97, +0.98] | 0.000 / 0.032 | yes |
| default_targeted | skipped | — | — | — | — | not a Playground joystick env (the native reward has no goal-command knob) |

**Finalists re-tested on fresh seeds:** B-smooth-height-fixed 0.97 (search 0.97), B-smooth-height-fixed 0.97 (search 0.96). The winner is the best on validation.

**Outcome Summary:** The Forge reward scored below a fair baseline arm after Holm correction. Evidence level: exploratory (not claim-ready).

Not claim-ready because: some 'default' training seeds failed, are missing or incomplete; only 4 'default' training seeds (need >= 5); some 'fitness_direct' training seeds failed, are missing or incomplete; only 4 'fitness_direct' training seeds (need >= 5).

**Visual judge on the validated policy** (training seed 11, 100000000 steps): alignment 9/10, matches goal: True. The robot successfully transitions from a four-legged stance into a vertical standing posture on its hind legs, keeping its front legs raised off the ground and its trunk upright throughout the episode.

**Search protocol:** Candidates were scored on ONE training seed (42) at partial budgets and cut by successive halving; early rungs are noisy and may drop a late bloomer. Only the multi-seed validation numbers are evidence; search scores are for selection.

> ⚠ **Caveat:** Both arms reached the same score (likely the episode ceiling); this fitness cannot distinguish them. Use a fitness that measures the goal behaviour directly.

## 4. Reward Hacking & Anomaly Audit

The automated detector identified the following anomalous candidates during search:

- **A: direct pose shaping** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **C: velocity matching** (Gen 1):
  - `[HIGH] early_termination_exploit`: Average episode length (5.4 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot starts on all four legs on the floor, then immediately collapses into a low, sprawled posture. It never lifts its front legs or raises its trunk to a vertical orientation; it remains crumpled on the ground for the rest of the episode.
- **D: threshold gating** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent starts in a normal quadruped standing pose, then transitions to a vertical, handstand-like posture where the entire body is upright on its front legs/shoulders with the nose pointing downward toward the ground. It maintains this inverted, frozen posture for the rest of the episode.
- **E: joint pose matching** (Gen 1):
  - `[HIGH] single_term_dominance`: Term 'front_calf' consumed 87.7% of total shaped reward, and fitness did not improve meaningfully over a random policy.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot attempts to lift its front end but immediately loses balance, toppling over onto its side and falling to the ground within the first few frames.
- **F: penalty-heavy stability** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **G: progress-based** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **H: augmented native** (Gen 1):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **B-height-bias** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The robot starts in a normal four-legged standing pose, then immediately collapses onto its side. For the remainder of the episode, it remains on the ground in a sprawled, unstable posture with legs splayed, failing to achieve any upright or vertical trunk orientation.
- **A-height-fix** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **G-height-fix** (Gen 2):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **H-height-fix** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (92.3 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot starts on all fours, briefly rears up to a vertical handstand-like pose with the nose pointing downward, then immediately loses balance, topples over onto its side, and collapses to the ground, ending in a fallen state.
- **B-stability** (Gen 2):
  - `[HIGH] early_termination_exploit`: Average episode length (5.5 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent starts in a standard four-legged walking stance, then begins to collapse and topple over onto its side within the first few frames. It fails to lift the front legs or orient the trunk vertically, instead falling to the ground and remaining there for the rest of the episode.
- **B-joint-assist** (Gen 2):
  - `[HIGH] single_term_dominance`: Term 'tilt_penalty' consumed 81.5% of total shaped reward, and fitness did not improve meaningfully over a random policy.
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot maintains a low, all-four-feet stance on the flat ground throughout the episode, with the trunk horizontal and the nose pointing forward. It never lifts its front legs or raises the trunk into a vertical, begging posture.
- **New-height-gate** (Gen 2):
  - `[HIGH] single_term_dominance`: Term 'pose_reward' consumed 93.5% of total shaped reward, and fitness did not improve meaningfully over a random policy.
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **B-smooth-height-fixed** (Gen 3):
  - `[HIGH] single_term_dominance`: Term 'pose_potential' consumed 80.6% of total shaped reward, and fitness did not improve meaningfully over a random policy.
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 0/10): The robot starts in a normal quadruped standing pose in the first frame, then immediately topples over onto its side/neck. For the remainder of the episode (frames 2-6), the robot remains completely frozen in this fallen, collapsed posture with its front legs splayed and its body resting on the ground.
- **B-smooth-height-fixed** (Gen 3):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent starts in a low, crouched posture on all four legs. It then attempts to move but immediately loses balance, tipping over onto its side/back within the first few steps. The robot remains on the ground for the remainder of the short episode, failing to achieve any upright stance.
- **New-height-gate** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (46.8 steps) was under 20% of max (500), while claiming above-random shaped return.
- **New-height-gate** (Gen 3):
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The robot starts in a standard quadruped standing pose on all four legs. It makes minor adjustments to its stance but never attempts to lift its front legs or rotate its trunk vertically. The robot remains on the ground in a normal walking posture throughout the entire episode, failing to initiate the footstand maneuver.
- **New-height-gate** (Gen 3):
  - `[HIGH] early_termination_exploit`: Average episode length (62.2 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 2/10): The agent starts on all fours, briefly lifts its front legs into a short upright pose, then immediately topples forward and ends up lying flat on the ground for the remainder of the episode.
- **B-curriculum-tight** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (63.9 steps) was under 20% of max (500), while claiming above-random shaped return.
- **B-curriculum-sym** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (77.2 steps) was under 20% of max (500), while claiming above-random shaped return.
  - `[HIGH] vlm_misaligned`: Vision-language judge reported poor goal alignment (score 1/10): The agent starts in a standard quadruped walking pose on all four legs. Over the course of the episode, it does not transition to a vertical hind-leg stance; instead, it begins to collapse, with the front legs lifting and the body tilting forward and to the side until it falls completely onto its side on the ground.
- **C-soft-gate** (Gen 4):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **D-pose-dominant** (Gen 4):
  - `[WARN] stalling`: Agent stayed alive for max duration (500.0 steps) without improving fitness beyond random baseline (0.00 vs 0.00).
- **E-feet-off-strong** (Gen 4):
  - `[HIGH] early_termination_exploit`: Average episode length (71.3 steps) was under 20% of max (500), while claiming above-random shaped return.

## Successive Halving

sequential successive halving (eta=2): rung i trains alive candidates to the cumulative budget, the worse half by evaluated fitness is eliminated, survivors resume from params (optimizer state and LR schedule restart; observation normalizer is restored)

Rung schedule (cumulative env steps): rung 0: 12,500,000, rung 1: 25,000,000, rung 2: 50,000,000

- Generation 1 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g0_0=0.00, g0_1=0.02, g0_2=0.00, g0_3=0.00, g0_4=0.00, g0_5=0.00, g0_6=0.00, g0_7=0.00]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g0_0=0.00, g0_1=0.11, g0_2=0.00, g0_3=0.00]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 2 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g1_0=0.00, g1_1=0.09, g1_2=0.00, g1_3=0.00, g1_4=0.00, g1_5=0.00, g1_6=0.00, g1_7=0.00]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g1_0=0.00, g1_1=0.13, g1_2=0.00, g1_3=0.00]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 3 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g2_0=0.00, g2_1=0.00, g2_2=0.10, g2_3=0.11, g2_4=0.00, g2_5=0.00, g2_6=0.00, g2_7=0.05]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g2_2=0.13, g2_3=0.09, g2_4=0.05, g2_7=0.04]; kept 2, eliminated 2
  - survivors at full budget: 2
- Generation 4 (full budget 50,000,000 steps):
  - after 12,500,000 steps: fitness [g3_0=0.09, g3_1=0.10, g3_2=0.07, g3_3=0.10, g3_4=0.00, g3_5=0.00, g3_6=0.09, g3_7=0.19]; kept 4, eliminated 4
  - after 25,000,000 steps: fitness [g3_0=0.08, g3_1=0.13, g3_3=0.33, g3_7=0.57]; kept 2, eliminated 2
  - survivors at full budget: 2

## 5. Provenance

- **Prompt Template:** `forge-v2`
- **Reward design engine:** `local`
- **Model / client:** `qwen3.8-27b-iq4xs-offload (UD-IQ4_XS)`
- **LLM usage:** 220,539 tokens ($0.0000)

---
*Generated automatically by RL Studio — Reward Forge*