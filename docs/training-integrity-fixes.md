# Training and evidence integrity fixes — 2026-10-03

| Finding | Result |
| --- | --- |
| Supplied training seeds disappeared in validation | The main validator preserves integer seeds, seed zero, numeric strings, and explicit `None`. Invalid, fractional, boolean, negative, and out-of-range seeds raise an error. Real DQN/PPO creation checks confirm the learner receives seed 17 and produces matching initial weights and seeded resets. |
| IPPO never updated policies | Joint environment transitions now populate each agent's PPO rollout buffer with observations, raw sampled actions, rewards, episode boundaries, values, and log probabilities. GAE and PPO optimizer updates run on full rollouts and the final short rollout. Time-limit transitions bootstrap terminal values; true terminations do not. Saved policies can resume training. |
| Search fabricated trials | Mock launch, progress, rewards, trial IDs, estimates, and importance charts were removed. Search is absent from navigation. Its retained URL explicitly says execution is unavailable and links to actual training and run comparison. No automated study runner is claimed. |
| Explainability fabricated measured-looking outputs | The sinusoidal observation heatmap was removed. The display is now one cell per measured action score: softmax Q scores for DQN, policy probabilities for categorical PPO/A2C. Neither is calibrated confidence. DQN reports the selected action's score rather than the highest-ranked action's score. Unsupported policies expose unavailable scores instead of invented confidence and entropy. |
| Microduck training provenance was easy to overread | Registry cards and detail pages distinguish imported Pollen Robotics weights from local integration/evaluation. Residual artifacts show their recorded PPO budget and explicitly state there is no demonstrated improvement over the frozen base. Documentation specifies the paired baseline needed for an improvement claim. Existing results are not rewritten as new measurements. |

## Scope and remaining boundaries

IPPO currently supports Box observations and synchronized agent episode endings.
Asynchronous endings fail explicitly. MAPPO remains unimplemented. The regression
uses a real two-agent joint environment and real SB3 networks/optimizers; it
demonstrates parameter updates, not performance on a PettingZoo benchmark.
Updates use `n_steps` rollouts; the old unused `train_freq` placeholder is no
longer a training control. A single-transition tail is included in the preceding
rollout so advantage normalization has at least two samples.

Explainability's attribution method is magnitude-weighted finite differences
with epsilon 0.01, not SHAP or causal attribution. Failed attribution extraction
returns no attributions; zero sensitivities remain zero. Pivotal labels describe
heuristics about sensitivity/score concentration, not proven recovery or optimal
execution. Native SB3 NumPy actions are normalized before discrete explanations.

The page no longer replaces disconnected learner data with synthetic episodes.
Counterfactual evaluation requires a live model; neither the HTTP route nor the
handler falls back to a hand-written decision rule. Legacy demonstration episode
endpoints remain available with explicit `synthetic_demo` provenance. They are
not used as a fallback in the featured workflow.

Historical runs affected by dropped seeds need rerunning to establish seeded
evidence. This fix cannot recover an unrecorded learner seed or guarantee exact
cross-device reproducibility. The Microduck residual experiment remains an early
simulation experiment; this change does not establish improvement or hardware
performance.

## Verification

- 21 focused backend unittest checks passed, including 15 training-integrity
  checks plus XRL and Microduck API/bundle checks.
- Full backend unittest discovery reported **105 tests, OK**, then exited with
  signal 5 during shutdown. This is not a clean suite exit. Redis connections were
  also denied in the sandbox. Log: `/tmp/rl-studio-integrity-suite.log`.
- 26 Chromium browser checks passed: training-integrity, Microduck library/detail,
  and studio smoke routes, navigation, and theme.
- Production Vite build and studio foundation acceptance checks passed.
- Targeted ESLint passed for search, navigation, and both policy pages.
  ExplainableRL retains two pre-existing explicit-`any` errors in WebSocket/frame
  callbacks and one pre-existing effect-dependency warning.
- `git diff --check` passed. Existing unrelated workspace changes were retained.

Commands from the repository root:

```bash
PYTHONPATH=backend MPLCONFIGDIR=/tmp/rl-studio-mpl backend/venv/bin/python -m unittest \
  backend.tests.test_training_integrity backend.tests.test_xrl_explainability \
  backend.tests.test_microduck_policies
PYTHONPATH=backend MPLCONFIGDIR=/tmp/rl-studio-mpl backend/venv/bin/python -m unittest \
  discover -s backend/tests -p 'test_*.py'
cd frontend
npm run build
npm run verify:studio
npx playwright test e2e/training-integrity.spec.ts e2e/microduck-library.spec.ts e2e/studio-smoke.spec.ts
```
