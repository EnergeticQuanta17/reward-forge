Review the empirical results of generation {{GENERATION}} training and evaluation runs for goal:
"{{GOAL}}"
Target Environment: {{ENVIRONMENT_ID}}

Approved Ground-Truth Fitness (FIXED — DO NOT EDIT):
- {{FITNESS_DESCRIPTION}} ({{FITNESS_EXPRESSION}}, aggregate: {{FITNESS_AGGREGATE}})

# Evaluated Candidates
{{CANDIDATES_SUMMARY}}

# Your Task
Draft a `ReflectionDraft` containing:
1. `analysis`: Concise retrospective narrative in Markdown (<= 250 words) evaluating what worked, what failed, and diagnosing any reward hacking flags.
2. `per_candidate`: Verdicts for each evaluated candidate ("promising", "hacking", "weak", or "broken") with concrete rationale.
3. `next_candidates`: {{CANDIDATE_COUNT}} new candidates for generation {{NEXT_GENERATION}}:
   - ~Half refinements mutating the most promising candidates (set `parent_candidate_id` accordingly).
   - ~Half new strategies specifically designed to overcome observed failure modes or flags.
