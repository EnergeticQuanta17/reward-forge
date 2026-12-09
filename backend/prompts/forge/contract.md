The user wants an RL policy trained to achieve the following goal:

<user_goal>
{{GOAL}}
</user_goal>

Target Environment: {{ENVIRONMENT_ID}}
Number of diverse candidate strategies requested: {{CANDIDATE_COUNT}}

# Your Task
Draft a `GoalContractDraft` containing:
1. `interpretation`: 3-5 terse bullet phrases, one per line, each starting with `- ` and a short label.
   - At most ~12 words per bullet. No prose paragraphs, no full-sentence explanations.
   - Labels to use: `Goal:`, `Success:`, `Exploit:` (behaviour that must not count), `Constraint:`, `Note:`.
   - Example:
     ```
     - Goal: run in -x direction, torso upright
     - Success: mean backward velocity >= 1.0 m/s
     - Exploit: flipping onto back and scooting doesn't count
     - Note: episode ends on a fall; falls score the penalty value
     ```
2. `fitness`: The ground-truth metric measuring *goal achievement* (NOT a reward proxy).
   - Prefer physical quantities from `info[...]` or `obs[...]`.
   - Evaluation episodes are capped at {{EVAL_STEPS}} steps (GPU envs: the env's full horizon); size `success_threshold` for that horizon.
   - If the env can terminate early, steps after termination are filled with `termination_value` (optional field; default min(worst value seen, 0)). Choose the fitness so falling early is clearly worse than staying up, and set `termination_value` to the worst sensible per-step value when the default would not do that.
   - The fitness is also trained on directly as a baseline arm, so write it as a per-step quantity that a policy can actually increase.
   - Specify `per_step_expression`, `aggregate` ("mean", "max", "min", "sum", "final"), `direction` ("maximize", "minimize"), and optional `success_threshold`.
   - For multi-step tasks where a random or early policy would score 0 on the final test, you may also give `milestones` (2-8 ordered steps, each a 0/1 per-step expression `{name, description, expression}`, e.g. reached -> lifted -> aligned -> done) and `exploit_checks` (`{name, description, expression, max_rate}` for shortcuts that must not count). They only measure how far a policy got and flag shortcuts; they never change the fitness.
3. `ambiguities`: 1-3 edge cases or potential ambiguities in the user's brief.
4. `candidates`: {{CANDIDATE_COUNT}} diverse reward candidate strategies:
   - Vary structural strategies (e.g. potential-based shaping vs progress thresholds vs velocity matching), not trivial weight nudges.
   - Set `base_reward_mode` to "replace" (or "add" if augmenting default task reward).
   - Each term must specify `name`, `expression`, `weight`, and `intent`.
   - When the environment context lists named state variables, write reward terms with `state["torso_z"]` / `state["joint_pos"][2]` instead of guessing `obs[i]` indices.
5. `training_timesteps` (optional): PPO steps per search candidate, {{DEFAULT_TIMESTEPS}} by default for this env.
   - Lower it for behaviours default PPO picks up quickly (e.g. flips, spinning, standing still); raise it for hard locomotion.
   - Range 20000-2000000. Omit to use the default.
{{NATIVE_COMMAND_SECTION}}
