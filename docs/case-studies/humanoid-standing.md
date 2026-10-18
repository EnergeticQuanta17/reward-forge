# Learning robust humanoid standing under disturbances

The research question is whether observation normalization, reward normalization and bounded domain randomization improve standing survival and disturbance recovery at a fixed training budget. This is simulation-only work, using Gymnasium Humanoid-v5 and PPO. Healthy height is a survival proxy; it does not certify a gait, physical robot readiness, or return to the original position.

The saved one-training-seed observations of approximately 369.6 without normalization and 1,572.5 with normalization motivated the study. Five evaluation seeds from one policy cannot establish training variability. Those historical observations are hypothesis generation, not the result of this new study.

The preregistered full study is in `output/humanoid-standing-full/plan.json`. It allocates 1,048,576 steps to each of four conditions and five independently trained policies per condition (seeds 7, 17, 29, 43, 61). All runs use four environments, rollout length 1,024, batch size 256, five PPO epochs, learning rate 0.0003, discount 0.99 and [64, 64] policy/value networks. Budget is aligned to complete rollouts. The standing task sets forward reward weight to zero and fixes the reduced observation contract for every condition.

The one-factor treatment sequence is baseline → observation normalization → observation plus reward normalization → the same normalization plus domain randomization. Every checkpoint starts from fresh initialization. A lineage edge records configuration ancestry, not continued training from the previous checkpoint. Domain randomization samples mass 0.9–1.1, sliding friction 0.8–1.2, Gaussian observation-noise standard deviation 0–0.01, and a lateral torso force between -20 and 20 N for 10 control steps beginning at step 100. Mass and inertia scale together; rolling/torsional friction remain fixed.

Validation uses seeds 101, 103, 107, 109 and 113. Separately reserved test seeds are 211, 223, 227, 229 and 233. Each split includes nominal, friction, mass, disturbance and noise scenarios, one controlled factor per scenario. Validation friction is 0.8, mass 1.1, force 20 N and noise 0.01. Test friction is 0.6, mass 1.2, force 40 N and noise 0.02, outside the training randomization ranges. Both protocols cap evaluation at 500 control steps. Selection uses validation mean native return; `selection.json` freezes that choice before accessing test scenarios. These fixed conditions receive one final held-out report; further tuning requires a separately registered study and untouched test scenarios.

Every trajectory records observed and normalized inputs, proposed actions, applied actuator controls, native reward, physical state, external forces and termination. Standing duration is healthy control steps times `env.dt`. A fall is termination while unhealthy. Task completion means healthy survival through the declared horizon. Recovery requires 20 consecutive healthy steps after the force ends, torso tilt no more than 0.3 radians, and lateral velocity within 0.25 m/s of its 20-step pre-push mean. Episodes that never reach the push and those that never recover remain visible. Control effort is squared actuator commands integrated over time, not energy consumption.

Each policy's evaluation episodes are averaged first. Uncertainty then resamples entire independent training seeds, with 10,000 fixed-RNG percentile bootstrap draws. Matched-seed condition differences use paired seed blocks. Five policies are an initial allocation, and these intervals can understate small-sample uncertainty. Failures and incomplete runs prevent a complete-study claim. Reward, standing duration, falls, completion and control effort must be interpreted together; reward alone is not a robotics success verdict.

The full study completed all 20 independently trained policies, each at exactly 1,048,576 steps (20,971,520 total). No training runs failed. The validation-selected condition was domain randomization; selection was frozen before held-out evaluation. There are 500 validation and 500 held-out episodes, with full recorded trajectories. This is a completed experiment with a partially improved but still unreliable policy.

| Condition | Validation return (95% CI) | Held-out return (95% CI) | Held-out standing (s) | Falls | Task completion |
|---|---:|---:|---:|---:|---:|
| baseline | 451.6 [404.4, 494.5] | 459.0 [422.8, 490.6] | 1.49 | 100.0% | 0.0% |
| observation normalization | 497.0 [458.9, 531.0] | 500.6 [469.4, 531.8] | 1.60 | 100.0% | 0.0% |
| observation reward normalization | 788.8 [612.3, 940.5] | 828.1 [660.8, 991.6] | 2.68 | 100.0% | 0.0% |
| domain randomization | 1037.5 [701.8, 1601.8] | 1031.9 [725.1, 1539.3] | 3.33 | 88.8% | 11.2% |

Observation normalization alone had a paired validation return difference of +45.5 with 95% interval [-0.8, 84.8], which leaves its benefit unresolved. Observation plus reward normalization had +337.3 [171.3, 499.8], and domain randomization had +585.9 [250.3, 1146.2], each compared with baseline. The domain-randomized condition has wide uncertainty and an especially influential successful seed. These five-seed intervals support a measured return gain within this protocol; they do not establish broadly reliable robotics behavior. A future preregistered study should expand seeds and select on survival/recovery, using fresh untouched test scenarios.

On held-out pushes, baseline, observation normalization, observation-plus-reward normalization and domain randomization reached the disturbance in 9, 15, 23 and 25 of 25 episodes respectively. They met the recovery criterion in 0, 0, 1 and 3 episodes. Successful episodes already satisfied stability immediately after the force ended (recorded recovery delay 0 seconds, confirmed over the following 20 steps). This measures survival through the push under the declared criterion, not a demonstrated fall-and-stand recovery maneuver. Unrecovered episodes remain in the denominator.

Held-out mean squared-control integrals were 2.72, 2.40, 4.87 and 6.16 respectively. The higher-return treatments used more total control, partly because they survived longer; this quantity is not energy efficiency. Every condition still has substantial failure. The historical 1,572.5 normalized-return observation did not transfer into a uniformly robust multi-seed result.

![Independent training-seed validation outcomes](../../output/humanoid-standing-full/figures/standing-validation.png)

The authoritative report is `output/humanoid-standing-full/report.json`, exposed in Lineage and Compare at `http://127.0.0.1:4175`. `output/humanoid-standing-protocol-smoke` contains eight real 4,096-step pipeline checks and is excluded from research claims.

Execution records retain source revision plus tracked changes and untracked source, runtime versions, effective learner parameters, actual steps, normalization statistics and checkpoint digests. A changed checkpoint or trajectory is rejected during export. `python -m scripts.rl_studio reevaluate --bundle POLICY.zip` re-evaluates a saved checkpoint; it does not reproduce training. Native SB3 checkpoints retain optimizer state, and normalized study checkpoints include observation/reward normalization statistics. Interrupted seeds restart as fresh complete runs, with incident records retained under `attempts`; mid-rollout bitwise continuation is not claimed.

Operational evidence is retained under `output/humanoid-standing-full/operational-evidence`. Fresh-process retraining of baseline seed 7 and observation-plus-reward-normalization seed 7 restored the captured revision, tracked patch and untracked source into isolated temporary checkouts. Both matched actual steps, all policy tensors, full observation/reward normalization statistics, and all 25 validation trajectories. Both exited with code zero. Checkpoint ZIP digests differ because archive metadata differs; policy parameters and transitions match. This verifies these two conditions/seeds on this CPU runtime, not every study seed or other hardware.

A real WebSocket CartPole PPO run preserved seed 17, effective defaults and actual 256 steps in its automatic save. After terminating and restarting the isolated backend, the checkpoint digest remained unchanged and the learner reloaded from disk for a fresh export. The server shutdown exited zero. Rendering on macOS now runs on a subprocess main thread; the prior post-test signal-5 shutdown was removed. Tests cover paused learners and deferred cleanup until final persistence.

Five paired 8,192-step measurements of the production monitoring callback recorded median elapsed-time overhead of 18.7%, with pairs ranging from -5.0% to 32.7%. Unmonitored throughput ranged from 5,109 to 6,137 steps/s; monitored throughput ranged from 4,515 to 5,377. Every enabled/disabled pair matched policy parameters. All 13 subprocesses exited zero, and fresh CartPole training and reload matched parameters and evaluation trajectories. Background preview/export activity and timing noise limit these measurements. Full humanoid training throughput was approximately 2,168–3,830 steps/s. These are measurements on this CPU workstation, not GPU, network or concurrent-worker scalability evidence.

Verification passed 131 backend tests with clean exit, 44 focused browser checks (42 in the combined run, two load-related timeouts passing individually), the production frontend build, targeted ESLint and studio foundation checks. The application TypeScript check still reports 29 existing diagnostics outside the changed evidence components. No repo-wide type-clean claim is made.

From the backend directory:

```sh
venv/bin/python -m scripts.humanoid_study train --root ../output/humanoid-standing-full
venv/bin/python -m scripts.humanoid_study finalize --root ../output/humanoid-standing-full
venv/bin/python -m scripts.study_lineage --root ../output/humanoid-standing-full
venv/bin/python -m scripts.plot_standing_study --report ../output/humanoid-standing-full/report.json --output ../output/humanoid-standing-full/figures
```

The study bundle download retains every checkpoint, plan, normalization state, source evidence, validation/test trajectory, failure record and selection protocol. Policy Library exports individual policy evidence. Use the full study report for comparison across training seeds.

Methodological motivation: [Agarwal et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice (NeurIPS 2021)](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html).
