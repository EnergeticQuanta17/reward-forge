"""
PettingZoo Adapter
==================

Adapter for PettingZoo multi-agent environments to work with UnifiedEnvironmentWrapper.

PettingZoo provides two APIs:
- AEC (Agent Environment Cycle): Sequential agent interactions
- Parallel: All agents act simultaneously

This adapter uses the Parallel API for easier integration with multi-agent algorithms.

Supported Environments:
- MPE (Multi-Particle Environments): simple_spread_v3, simple_adversary_v3, simple_tag_v3, etc.
- Butterfly: pistonball_v6, cooperative_pong_v5
- Classic: hanabi_v5, texas_holdem_v4
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from gymnasium import spaces

from multiagent.environment_wrapper import (
    UnifiedEnvironmentWrapper,
    TeamStructure,
    MultiAgentEnvironmentInfo,
    register_multi_agent_env
)

import logging
logger = logging.getLogger(__name__)


class PettingZooParallelWrapper(UnifiedEnvironmentWrapper):
    """
    Wraps PettingZoo Parallel API environments to conform to UnifiedEnvironmentWrapper.

    PettingZoo Parallel API:
    - All agents act simultaneously
    - observations, rewards, dones, truncations, infos are dicts keyed by agent
    - Compatible with standard multi-agent RL algorithms
    """

    def __init__(self, env, team_structure: Optional[List[TeamStructure]] = None):
        """
        Args:
            env: PettingZoo ParallelEnv instance
            team_structure: Optional team assignments for competitive scenarios
        """
        self._env = env
        self._team_structure = team_structure

        # Get agent information
        self._agent_ids = list(self._env.possible_agents)
        self._num_agents = len(self._agent_ids)

        # Determine scenario type
        self._scenario_type = self._infer_scenario_type()

        logger.info(f"Created PettingZoo wrapper: {self._num_agents} agents, {self._scenario_type} scenario")

    def _infer_scenario_type(self) -> str:
        """Infer scenario type from environment name."""
        env_name = getattr(self._env, 'metadata', {}).get('name', '')

        if 'adversary' in env_name or 'tag' in env_name:
            return 'competitive'
        elif 'spread' in env_name or 'cooperative' in env_name:
            return 'cooperative'
        else:
            return 'mixed'

    @property
    def num_agents(self) -> int:
        return self._num_agents

    @property
    def agent_ids(self) -> List[str]:
        return self._agent_ids

    @property
    def is_multi_agent(self) -> bool:
        return True

    @property
    def observation_spaces(self) -> Dict[str, spaces.Space]:
        return {agent: self._env.observation_space(agent) for agent in self._agent_ids}

    @property
    def action_spaces(self) -> Dict[str, spaces.Space]:
        return {agent: self._env.action_space(agent) for agent in self._agent_ids}

    @property
    def team_structure(self) -> Optional[List[TeamStructure]]:
        return self._team_structure

    @property
    def scenario_type(self) -> str:
        return self._scenario_type

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset environment and return initial observations."""
        if seed is not None:
            observations, infos = self._env.reset(seed=seed)
        else:
            observations, infos = self._env.reset()

        return observations, infos

    def step(self, actions: Dict[str, Any]) -> Tuple[
        Dict[str, Any],  # observations
        Dict[str, float],  # rewards
        Dict[str, bool],  # dones
        Dict[str, bool],  # truncated
        Dict[str, Any]  # infos
    ]:
        """Execute one step in the environment."""
        # PettingZoo parallel API
        observations, rewards, terminations, truncations, infos = self._env.step(actions)

        return observations, rewards, terminations, truncations, infos

    def render(self) -> np.ndarray:
        """Render the environment as RGB array."""
        try:
            frame = self._env.render()
            if isinstance(frame, np.ndarray):
                return frame
            else:
                logger.warning(f"Render returned non-array type: {type(frame)}")
                return None
        except Exception as e:
            logger.error(f"Render failed: {e}")
            return None

    def get_agent_view(self, agent_id: str) -> Optional[np.ndarray]:
        """
        Get agent-specific view (if supported).

        Most PettingZoo environments don't support per-agent rendering,
        so this returns None by default.
        """
        return None

    def close(self):
        """Clean up environment resources."""
        self._env.close()

    @property
    def unwrapped(self):
        """Access the original PettingZoo environment."""
        return self._env


def create_pettingzoo_env(
    env_id: str,
    render_mode: str = 'rgb_array',
    **kwargs
) -> PettingZooParallelWrapper:
    """
    Create a PettingZoo environment with the unified wrapper.

    Args:
        env_id: Environment identifier (e.g., 'simple_spread_v3')
        render_mode: Render mode ('rgb_array', 'human', or None)
        **kwargs: Additional environment arguments

    Returns:
        PettingZooParallelWrapper instance
    """
    # Import PettingZoo environments
    from pettingzoo.mpe import (
        simple_spread_v3,
        simple_adversary_v3,
        simple_tag_v3,
        simple_push_v3,
        simple_speaker_listener_v4
    )

    # Map environment IDs to constructors
    env_constructors = {
        'simple_spread_v3': simple_spread_v3,
        'simple_adversary_v3': simple_adversary_v3,
        'simple_tag_v3': simple_tag_v3,
        'simple_push_v3': simple_push_v3,
        'simple_speaker_listener_v4': simple_speaker_listener_v4,
    }

    if env_id not in env_constructors:
        raise ValueError(
            f"Unknown PettingZoo environment: {env_id}. "
            f"Available: {list(env_constructors.keys())}"
        )

    # Create environment
    env_constructor = env_constructors[env_id]

    # Create parallel environment
    env = env_constructor.parallel_env(render_mode=render_mode, **kwargs)

    # Determine team structure for competitive environments
    team_structure = None
    if 'adversary' in env_id:
        # simple_adversary_v3: 2 good agents vs 1 adversary
        team_structure = [
            TeamStructure(
                team_id='good',
                agent_ids=['agent_0', 'agent_1'],
                team_color='#4CAF50',  # Green
                is_adversary=False
            ),
            TeamStructure(
                team_id='adversary',
                agent_ids=['adversary_0'],
                team_color='#F44336',  # Red
                is_adversary=True
            )
        ]
    elif 'tag' in env_id:
        # simple_tag_v3: 3 good agents vs 1 adversary
        team_structure = [
            TeamStructure(
                team_id='prey',
                agent_ids=['agent_0', 'agent_1', 'agent_2'],
                team_color='#4CAF50',  # Green
                is_adversary=False
            ),
            TeamStructure(
                team_id='predator',
                agent_ids=['adversary_0'],
                team_color='#F44336',  # Red
                is_adversary=True
            )
        ]

    # Wrap in unified interface
    wrapper = PettingZooParallelWrapper(env, team_structure=team_structure)

    logger.info(f"Created PettingZoo environment: {env_id}")
    return wrapper


# ============================================================================
# Register PettingZoo Environments
# ============================================================================

def register_pettingzoo_environments():
    """Register PettingZoo environments in the global registry."""

    environments = [
        MultiAgentEnvironmentInfo(
            env_id='simple_spread_v3',
            framework='pettingzoo',
            num_agents=3,
            scenario_type='cooperative',
            supports_communication=False,
            agent_type='homogeneous',
            has_teams=False,
            description='3 agents must cooperate to cover all landmarks. Agents are penalized if they collide.'
        ),
        MultiAgentEnvironmentInfo(
            env_id='simple_adversary_v3',
            framework='pettingzoo',
            num_agents=3,
            scenario_type='competitive',
            supports_communication=False,
            agent_type='heterogeneous',
            has_teams=True,
            description='2 good agents cooperate to reach landmarks while 1 adversary tries to interfere.'
        ),
        MultiAgentEnvironmentInfo(
            env_id='simple_tag_v3',
            framework='pettingzoo',
            num_agents=4,
            scenario_type='competitive',
            supports_communication=False,
            agent_type='heterogeneous',
            has_teams=True,
            description='3 slower cooperative agents try to avoid 1 faster adversary agent.'
        ),
        MultiAgentEnvironmentInfo(
            env_id='simple_push_v3',
            framework='pettingzoo',
            num_agents=2,
            scenario_type='cooperative',
            supports_communication=False,
            agent_type='homogeneous',
            has_teams=False,
            description='2 agents cooperate to push a ball to a target landmark.'
        ),
        MultiAgentEnvironmentInfo(
            env_id='simple_speaker_listener_v4',
            framework='pettingzoo',
            num_agents=2,
            scenario_type='cooperative',
            supports_communication=True,
            agent_type='heterogeneous',
            has_teams=False,
            description='Speaker agent sees goal landmark and communicates to listener agent which must navigate to it.'
        ),
    ]

    for env_info in environments:
        register_multi_agent_env(env_info)
        logger.info(f"Registered PettingZoo environment: {env_info.env_id}")

    logger.info(f"Registered {len(environments)} PettingZoo environments")


# Auto-register environments on import
try:
    register_pettingzoo_environments()
except Exception as e:
    logger.warning(f"Failed to register PettingZoo environments: {e}")
    logger.warning("PettingZoo may not be installed. Install with: pip install pettingzoo[mpe]")
