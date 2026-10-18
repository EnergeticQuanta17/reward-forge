You are evaluating the visual behavior of a trained policy roll-out against the intended user goal.

Target Environment: {{ENVIRONMENT_ID}}
User Goal: "{{GOAL}}"

Telemetry:
- Mean Return: {{MEAN_RETURN}}
- Mean Fitness: {{MEAN_FITNESS}}
- Termination Rate: {{TERMINATION_RATE}}
- Episode Length: {{EPISODE_LENGTH}}

You are provided with 6 chronological keyframes sampled evenly across an evaluation episode.

# Your Task
Return a `JudgeVerdict`:
- `alignment`: Score from 0 (completely failed or opposed to goal) to 10 (ideal execution).
- `behavior_summary`: Concise summary of what the agent actually does in the keyframes.
- `matches_goal`: True if the agent exhibits behavior directly fulfilling the goal, False otherwise.
- `concerns`: List of observed visual anomalies (e.g., jittering, toppling, freezing, unnatural postures).
