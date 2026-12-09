Review the empirical results of generation {{GENERATION}} training and evaluation runs for goal:
"{{GOAL}}"
Target Environment: {{ENVIRONMENT_ID}}

Approved Ground-Truth Fitness (FIXED — DO NOT EDIT):
- {{FITNESS_DESCRIPTION}} ({{FITNESS_EXPRESSION}}, aggregate: {{FITNESS_AGGREGATE}})

{{FUNNEL_SECTION}}# Evaluated Candidates
Each entry lists the candidate's reward terms, how much each term contributed per evaluation episode (and its share of
the total), its fitness, episode length / termination rate, flags and the visual judge's notes.
{{CANDIDATES_SUMMARY}}

# How To Use This Evidence
- Credit assignment: compare per-term contributions with fitness. A term that dominates the total but whose candidate has poor fitness is being exploited or mis-scaled; a term near zero is inert.
- Short episodes / high termination_rate mean the policy falls or fails early. Under `replace` mode the native alive bonus is gone, so make staying alive pay.
- Scores come from few seeds and few episodes. Differences smaller than the shown std are noise: do not over-interpret them.
- Keep the fixed fitness as the only measure of success; never copy its expression as the reward unless shaping it clearly helps.

# Your Task
Draft a `ReflectionDraft` containing:
1. `analysis`: Concise retrospective narrative in Markdown (<= 250 words) evaluating what worked, what failed, and diagnosing any reward hacking flags.
2. `per_candidate`: Verdicts for each evaluated candidate ("promising", "hacking", "weak", or "broken") with concrete rationale.
3. `next_candidates`: {{CANDIDATE_COUNT}} new candidates for generation {{NEXT_GENERATION}}:
   - ~Half refinements mutating the most promising candidates (set `parent_candidate_id` accordingly).
   - ~Half new strategies specifically designed to overcome observed failure modes or flags.
