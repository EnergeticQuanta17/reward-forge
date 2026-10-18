The user wants an RL policy trained to achieve the following goal:

<user_goal>
{{GOAL}}
</user_goal>

Target Environment: {{ENVIRONMENT_ID}}
Number of diverse candidate strategies requested: {{CANDIDATE_COUNT}}

# Your Task
Draft a `GoalContractDraft` containing:
1. `interpretation`: Restate the goal clearly, noting physical dynamics and assumptions.
2. `fitness`: The ground-truth metric measuring *goal achievement* (NOT a reward proxy).
   - Prefer physical quantities from `info[...]` or `obs[...]`.
   - Specify `per_step_expression`, `aggregate` ("mean", "max", "min", "sum", "final"), `direction` ("maximize", "minimize"), and optional `success_threshold`.
3. `ambiguities`: 1-3 edge cases or potential ambiguities in the user's brief.
4. `candidates`: {{CANDIDATE_COUNT}} diverse reward candidate strategies:
   - Vary structural strategies (e.g. potential-based shaping vs progress thresholds vs velocity matching), not trivial weight nudges.
   - Set `base_reward_mode` to "replace" (or "add" if augmenting default task reward).
   - Each term must specify `name`, `expression`, `weight`, and `intent`.
