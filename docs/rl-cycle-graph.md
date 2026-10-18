# Visual RL experiment setup

Open Training Studio (`/dashboard`) and choose **RL Loop** in the top bar. **Classic** opens the existing setup. The view selection is remembered; `?setup=graph` and `?setup=classic` provide direct links and preserve session/job query parameters.

The graph represents the standard agent–environment cycle: a policy chooses an action, the environment returns an observation and reward, and a learning algorithm updates the policy from experience. Hyperparameters configure learning. Color-coded connections illustrate these relationships.

## Interactions

- The graph starts with five compact cards. Click a card to expand the loop and open its contextual inspector, or use **Expand all** without opening a panel. **Close inspector** keeps the expanded diagram; **Collapse all** restores the compact state. Drag card headers, pan, zoom, **Fit view**, or reset positions with **Arrange**. Mobile component buttons provide larger settings targets.
- **Environment:** search and filter the existing catalog, select a world, preview it, inspect its observation/action contract, and read its documentation. **Create custom environment** opens the existing Paste & Play editor directly from the graph; edit Python dynamics, reward, and episode limits, validate, and load the result into Training Studio.
- **Policy / Learn:** choose from the existing DQN, PPO, A2C, and SAC configurations. Incompatible choices are disabled; selecting an environment uses the existing compatible-algorithm selection logic. New runs train a new policy; the Policy Library remains available for evaluated checkpoints.
- **Hyperparameters:** edit the selected learner's configured numeric settings, view descriptions and bounds, and reset its defaults. Bounds, finite values, and integer constraints are validated before starting.
- **Observation:** inspect the feedback contract and named environment signals. **Reward:** edit shaping-rule weights, signals, conditions, and thresholds, add/remove components, and apply the draft through the existing backend validator. Successful acknowledgement selects the saved reward for the next training request. Rejected rules remain drafts. Drafts are retained per environment for the browser session. The full reward library remains accessible.
- **Explore cycle:** follow one interaction through decision, environment step, observation, reward, and learning. Connections can be dimmed; the diagram is an illustration of the flow, not live telemetry.

Both views use Dashboard's existing selections, budget, target, hyperparameters, start handler, and training state. Graph settings lock during training and rollout playback. The bottom **Preview rollout** strip opens the existing policy player and scrolls it into view. An untrained policy shows an empty state. Recorded videos remain playable offline; live rollouts require a connected backend. Progress, results, persistence, and the player remain below the setup. Changing the setup view does not reload the saved session.

The graph implementation is loaded on demand. Main files are `frontend/src/pages/training-studio/RLCycleGraph.tsx`, `rl-cycle-graph.css`, and `setup-mode.ts`; browser coverage is in `frontend/e2e/rl-cycle-graph.spec.ts`.

Design references: [OpenAI Spinning Up's RL interaction loop](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [React Flow custom nodes](https://reactflow.dev/learn/customization/custom-nodes).

## Initial graph verification — 2026-10-01

- 22 browser checks passed across graph setup, environment plugins, Classic training setup, and saved-run persistence, including 390px, 768px, and 1440px layouts.
- Graph dragging, zoom, layout reset, compatibility, validation, custom-environment metadata, saved-session switching, and the outgoing training request were exercised.
- Production build, changed graph/setup/navigation lint checks, targeted graph TypeScript compilation, and the studio foundation check passed.
- The broader browser run passed 91 of 96 checks; its five failures were in Policy Library tests. The full app TypeScript check also reported unrelated message-type, environment-catalog, and language-library errors. These broader checks are not represented as clean.
- Visual previews: `output/rl-cycle-1440.png`, `output/rl-cycle-768.png`, and `output/rl-cycle-390.png`.

## Mock redesign — 2026-10-01

Source references: `Loop Studio learning loop builder.png` and `RL Studio compact learning loop.png` supplied in Downloads. The redesign uses a full-width dark workspace, violet policy/learner cards, teal environment, cyan observation, gold reward, clean rounded connections, contextual reward inspector, generated policy/walker illustrations, and a bottom preview strip. Classic keeps the working original shell and shared configuration. Switching views keeps Dashboard mounted.

Generated illustration assets are stored in `frontend/public/loop-assets/` and explicitly labeled as illustrations. Learn charts use recorded episode rewards; empty states do not invent training curves. Observation cards show real named metadata instead of fabricated live waveforms. The reward wrapper supports observation-based rules, so the mock's action-based energy cost is represented by an honest angular-motion rule. The observation-name catalog is a static snapshot of backend environment metadata; connected inspectors refresh available names through `get_environment_details`.

Verification: full cross-route browser suite passed 102/102; after final refinements, graph/redesign regression passed 15/15, including the added trained-rollout handoff check. Production build, targeted ESLint and TypeScript compilation, studio foundation acceptance, and backend validator checks for CartPole and BipedalWalker passed. A further focused training/persistence run passed 26/26 before the final visual-only refinements. Full-app TypeScript still has pre-existing message-type, environment-union, and ES library errors; no new graph/editor TypeScript errors were reported. WebSocket success/failure and outgoing training/rollout requests were exercised using browser mocks, separately from backend rule validation; no training job was started as part of verification.

Visual evidence: `output/loop-compact.png`, `output/loop-expanded.png`, their `-comparison.png` counterparts, `output/loop-inspector-comparison.png`, and responsive `output/rl-cycle-{390,768,1440}.png`. Design review is recorded in the appended learning-loop section of `design-qa.md`.

## Integrated light redesign — 2026-10-02

The latest user direction supersedes exact replication of the mock. Graph now uses the standard Studio sidebar, top bar, Training Studio header, page gutters and shared theme tokens. Light is the default; theme switching and stored preferences remain supported. The Classic / RL Loop switch lives only in the existing top bar.

Wheel scrolling scrolls the page. Wheel, pinch and double-click graph zoom are disabled; toolbar buttons provide Zoom in, Zoom out and Fit view. A readable minimum scale, smaller canvas-aware layout, and post-measurement fitting keep cards useful. Narrow layouts show compact cards and omit overlapping edge labels. Help/status has its own footer, and the preview strip remains integrated below the diagram.

Final verification: 20/20 targeted graph/integration checks; production build, scoped TypeScript, targeted lint and studio foundation passed. Full regression was 107/108 with a Lineage drag failure; that passed on rerun, which exposed a separate mobile Lineage dialog-close failure. Full-suite status remains explicitly mixed. Screenshot evidence is under `output/loop-light-*`; comparisons with Classic and Runs and the iteration log are in the latest `design-qa.md` section.

### User-defined reward formulas

Add component opens an inline editor below existing terms, replacing the triggering button in place. Choose **Custom formula**, give the term a name, write an expression, and set its scale. The result times the scale is added to the environment's original reward at each step. Existing signal conditions can be mixed with formula terms.

Example for Pendulum: `obs[0] - 0.05 * obs[2] ** 2 - 0.01 * action[0] ** 2` rewards upright orientation and penalizes velocity and control effort. Raw observation indices are environment-specific; the inspector's observation reference uses configured indices and ranges. Current observations use `obs[i]`, previous observations use `prev_obs[i]`, actions use `action[i]` (including index 0 for scalar actions), and `original_reward` is the environment's unmodified reward.

The numeric language supports +, -, *, /, powers with constant exponents from -8 to 8, comparisons, `and`/`or`/`not`, conditional expressions such as `1 if obs[0] > 0 else -1`, and abs/min/max/clip/sqrt/sin/cos. Formulas are structurally validated by the backend when applying the policy, including known observation/action bounds. They are interpreted using a restricted AST visitor, with no Python eval/exec, imports, attribute access or arbitrary functions. Invalid runtime arithmetic skips that term and logs its name and reason.

Formula terms serialize with `condition: "Expression"`, `name`, `expression`, and `reward` as the scale. Older signal rules remain compatible. The Reward Library preserves and displays formula terms; formula editing is available in the RL Loop inspector. Browser acknowledgments are mocked in e2e tests; backend tests separately exercise actual policy save validation/persistence and a seeded Gymnasium Pendulum step with the formula wrapper.

## Edge data inspector (2026-10-02)

Hover an arrow or its label to preview data; click/tap or keyboard-focus its label to pin the inspector. Move into the pop-up to browse, use Escape or Close to dismiss, and choose a source run and sampled training step. The selected run/step stays consistent when switching arrows. Narrow canvases use small information buttons. Source environment, full session/run identity and live/recorded status are explicit, including a warning when the source environment differs from the loop configuration.

Supported SB3 runs record the first 64 transitions and then every 100th global training step, capped at 512 samples per execution, for vector-environment index 0. Tensors retain dtype and shape; large inputs store only their first 64 flattened values, marked as a preview. Samples contain policy input, applied action, next observation, step reward and terminated/truncated flags. Terminal observations come from VecEnv's terminal_observation, not its automatically reset state. Wrappers may transform observations/rewards. Non-finite values become null.

Policy input is the observation used to select the sampled action; Next observation is the outcome of that transition. Experience shows the complete transition. Update shows the most recently logged numeric train/ statistics with an explicit note that they need not correspond to an update at this step. Parameter tensors and gradients are not recorded.

The callback is available during training. GET /loop-traces lists active supported runs and persisted executions; GET /sessions/{session_id}/runs/{run_id}/trace retrieves a run-scoped snapshot. Live sources refresh every 2.5 seconds while open. Terminal persistence saves trace.json alongside the run artifacts. Historical runs without traces and unsupported trainers show unavailable states. Existing recordings are not regenerated automatically.

Browser checks use controlled API responses for interaction and responsive layout. Backend checks execute a real seeded PPO/Pendulum run through AlgorithmManager, verify continuity and terminal semantics, and persist/recover its trace through RLManager/RunArtifacts. Full-app TypeScript errors outside the loop files remain. The broad backend unittest process reported 89 tests OK but terminated abnormally during native shutdown; it is not counted as a clean full-suite pass.

## Explained formula inputs and reusable environment references

The custom formula composer keeps the formula near the top and shows readable labels for every referenced input underneath. Its input guide has Observations, Actions and Base reward tabs, meanings, units, declared bounds, current/previous timing and insertion at the formula cursor. Larger environments support search; grouped image/body features require an individual index within the documented group. Explained examples are available for Pendulum and CartPole. The guide remains below existing reward components and preserves per-environment drafts.

The shared tracked [environment catalog contract](environment-reference/README.md) covers all 23 built-in choices. Detailed pages include pinned upstream documentation and implementation methods; metadata exposes source version/hash, observation/action layouts, reward, reset, termination/truncation, defaults and compatibility guidance. Frontend features consume the catalog; backend callers use `get_environment_reference`, also returned by `get_environment_details` as `reference`. Legacy named signals remain separate for existing saved policies.
