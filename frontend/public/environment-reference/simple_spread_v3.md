# simple_spread_v3

[Official MPE2 reference](https://mpe2.farama.org/environments/simple_spread/), accessed 2026-10-02.

Default N=3 per-agent layout only. MPE2 / PettingZoo dependency is not installed here; this source-backed reference is not runtime verified. Agent dictionaries require per-agent handling; the single-agent Gym reward wrapper must not be assumed compatible. N, neighborhood options or API migration may change the layout.

## Task and reward

Global reward is negative summed nearest-agent distances to landmarks; local collision penalty is −1 per collision. local_ratio weights local reward; 1 − local_ratio weights global reward.

## Default per-agent inputs

- `obs[0]`: Own x velocity. Agent horizontal velocity.
- `obs[1]`: Own y velocity. Agent vertical velocity.
- `obs[2]`: Own x position. Agent absolute horizontal position.
- `obs[3]`: Own y position. Agent absolute vertical position.
- `obs[4]`: Landmark 1 relative x. Landmark position minus this agent position.
- `obs[5]`: Landmark 1 relative y. Landmark position minus this agent position.
- `obs[6]`: Landmark 2 relative x. Landmark position minus this agent position.
- `obs[7]`: Landmark 2 relative y. Landmark position minus this agent position.
- `obs[8]`: Landmark 3 relative x. Landmark position minus this agent position.
- `obs[9]`: Landmark 3 relative y. Landmark position minus this agent position.
- `obs[10]`: Other agent 1 relative x. Other agent position minus this agent position.
- `obs[11]`: Other agent 1 relative y. Other agent position minus this agent position.
- `obs[12]`: Other agent 2 relative x. Other agent position minus this agent position.
- `obs[13]`: Other agent 2 relative y. Other agent position minus this agent position.
- `obs[14]`: Other agent 1 communication channel 0. Communication channel value; default agents are silent.
- `obs[15]`: Other agent 1 communication channel 1. Communication channel value; default agents are silent.
- `obs[16]`: Other agent 2 communication channel 0. Communication channel value; default agents are silent.
- `obs[17]`: Other agent 2 communication channel 1. Communication channel value; default agents are silent.

## Actions and lifecycle

0 no action; 1 left; 2 right; 3 down; 4 up. Continuous mode instead uses five values in [0,1]. Episodes default to 25 cycles, each containing one step per agent. Default N=3, local_ratio=0.5, continuous_actions=False. Central state is 54 values. The current upstream package is MPE2; the Studio identifier retains the legacy PettingZoo name. Check installed version before using newer curriculum, rescaling, success termination or neighborhood options.

## Source version and API boundary

The default layout is grounded in the [PettingZoo 1.24.3 scenario source](https://github.com/Farama-Foundation/PettingZoo/blob/1.24.3/pettingzoo/mpe/simple_spread/simple_spread.py). It is a source inspection, not a local runtime check. The linked MPE2 site describes the current successor; newer options are not part of the pinned legacy constructor.

## Observation packing and configuration

For general N, each agent observes 2 own velocity values, 2 own position values, 2N landmark offsets, 2(N−1) other-agent offsets and 2(N−1) communication values. Total per-agent size is 6N, and concatenating all agent observations gives 6N² central-state values. Relative positions are in this agent's frame; they are not absolute world coordinates. Other agents retain world-list order, skipping the observing agent; a slot is not a globally fixed agent ID. Default agents are silent, so their communication features are zero. A different N requires rebuilding the layout.

## Parameter reference

- N (default 3): agent and landmark count; changes observation and central-state sizes.
- local_ratio (default 0.5): valid in [0,1]; sets collision versus global distance weighting. It does not change the observation layout.
- max_cycles (default 25): count complete world cycles, not single AEC turns. Each agent acts once per cycle.
- continuous_actions (default False): switches from a movement ID to five nonnegative action channels. This changes action[0]'s meaning and the action shape.
- render_mode (default None): presentation setting, not a reward signal.

## Reset, reward and collision details

Seed reset for repeatability; agent and landmark positions start independently in [−1,1] in each axis. Initial velocities and communication are zero. Agents collide, landmarks do not move. Default agent radius is 0.15; two agents collide when center distance is below the sum of radii. Self-collisions are excluded from task reward. Global coverage is based on each landmark's nearest agent; it is not based on one fixed agent-landmark assignment. local_ratio changes the balance of these terms.

## Reusable integration contract

AEC integrations must respect agent selection, accumulated rewards and dead-agent steps. Parallel integrations use dictionaries keyed by agent ID. Store the API type, agent order, N, constructor parameters and effective space alongside each run. An agent's observation is not the central state. The single-agent formula language currently accepts numeric arrays and scalars; per-agent shaping needs an explicit adapter before this reference can be used to apply formulas to a multi-agent run.

Constructor options added by MPE2, including curriculum, neighbor filtering or success termination, need their own version-specific layout and lifecycle verification. Do not silently apply the legacy reference to those variants.
