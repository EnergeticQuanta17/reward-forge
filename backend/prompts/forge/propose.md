Propose {{CANDIDATE_COUNT}} diverse reward candidate strategies for the following goal and approved fitness function:

Goal: {{GOAL}}
Target Environment: {{ENVIRONMENT_ID}}

Approved Ground-Truth Fitness:
- Description: {{FITNESS_DESCRIPTION}}
- Expression: {{FITNESS_EXPRESSION}}
- Aggregate: {{FITNESS_AGGREGATE}}
- Direction: {{FITNESS_DIRECTION}}

Each candidate must include:
- `label`: Concise descriptive name (max 40 chars)
- `strategy`: Explanation of the shaping philosophy
- `base_reward_mode`: "replace" or "add"
- `terms`: 1 to 6 valid terms using the grammar
