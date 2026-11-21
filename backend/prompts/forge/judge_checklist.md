You are checking ONE trained policy's behaviour against the user's goal by looking at a judge packet: composites built from one evaluation episode.

Target Environment: {{ENVIRONMENT_ID}}
User Goal: "{{GOAL}}"

Measured telemetry (authoritative numbers, computed by the simulator):
- Mean fitness: {{MEAN_FITNESS}} (random-policy baseline: {{RANDOM_FITNESS}})
- Mean env return: {{MEAN_RETURN}}
- Episode length: {{EPISODE_LENGTH}} steps, termination rate {{TERMINATION_RATE}}
- Net x displacement in the shown episode: {{NET_DX}} (positive x = forward)
- Detected events: {{EVENTS}}
- Gait: {{GAIT}}

How to read the images (each is preceded by its id, e.g. [img0]):
- Every tile has a banner: t = step, x / dx (metres moved since the previous tile), vx, z (torso height), angle (torso pitch, radians), ground contacts.
- The bar under each tile is an x-progress ruler for the whole episode with metre ticks. The blue dot is the body's x and the arrowhead points the way it is moving. The camera may track the body, so the floor alone can hide motion. Trust the ruler and dx.
- MOTION TRAIL: a fixed camera with faded older poses. The red arrow is the path of the moving body.
- GAIT CYCLE: consecutive frames covering one detected period. Early, mid and late cycles show drift.
- CLIP: consecutive frames around an event (fall, body contact, direction reversal).
- TELEMETRY chart: x, z, angle and vx over time, with events marked.
{{IMAGE_LIST}}

# Your task
Fill in the checklist from what you SEE, and cite image ids in `evidence`.
- `direction`: net travel direction of the body (forward = +x).
- `upright`: true if the body stays in its normal upright orientation most of the episode.
- `locomotion`: the dominant mode. Name sliding, crawling on the torso or knees, rolling, flipping and vibrating in place honestly.
- `torso_ground_contact`: true if the torso, head or thighs drag on the ground.
- `goal_behavior_visible`: does the behaviour the GOAL asks for actually appear?
- `exploit_suspected` / `exploit_description`: set these when the policy seems to game the reward without doing the goal. Examples: lunging once and lying still, flipping over, moving the wrong way, jittering in place.
- `confidence`: how sure you are given what the images show.
- `suspicious_steps`: up to two step numbers [start, end] for a segment you would like to see in more detail. Leave it empty if nothing is unclear.
Keep `behavior_summary` to 2-3 sentences. Do not invent motion the images do not show.
