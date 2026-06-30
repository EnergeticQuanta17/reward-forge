"""
Unified Environment Wrapper
==========================

Provides a unified interface for both single-agent and multi-agent RL environments.
This abstraction allows the system to handle Gymnasium (single-agent) and
PettingZoo/VMAS/SMAC (multi-agent) environments transparently.

Key Design Principles:
- Single-agent environments appear as multi-agent with num_agents=1
- All observations/actions are dictionaries keyed by agent_id
- Backward compatible with existing single-agent code
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces


@dataclass
class TeamStructure:
    """Defines a team in multi-agent environments"""
    team_id: str
    agent_ids: List[str]
    team_color: str  # For visualization (hex color)
    is_adversary: bool  # Whether this team opposes others


class UnifiedEnvironmentWrapper(ABC):
    """
    Abstract base class for unified environment interface.

    All environments (single-agent or multi-agent) must implement this interface.
    """

    @property
    @abstractmethod
    def num_agents(self) -> int:
        """Number of agents in the environment (1 for single-agent)"""
        pass

    @property
    @abstractmethod
    def agent_ids(self) -> List[str]:
        """List of agent identifiers (e.g., ['agent_0'] or ['agent_0', 'agent_1', ...])"""
        pass

    @property
    @abstractmethod
    def is_multi_agent(self) -> bool:
        """True if this is a multi-agent environment"""
        pass

    @property
    @abstractmethod
    def observation_spaces(self) -> Dict[str, spaces.Space]:
        """Observation space for each agent {agent_id: space}"""
        pass

    @property
    @abstractmethod
    def action_spaces(self) -> Dict[str, spaces.Space]:
        """Action space for each agent {agent_id: space}"""
        pass

    @property
    @abstractmethod
    def team_structure(self) -> Optional[List[TeamStructure]]:
        """Team assignments (None for fully cooperative or fully independent)"""
        pass

    @property
    @abstractmethod
    def scenario_type(self) -> str:
        """Type of scenario: 'cooperative', 'competitive', 'mixed'"""
        pass

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Reset environment and return initial observations.

        Returns:
            observations: Dict[agent_id, observation]
            infos: Dict[agent_id, info]
        """
        pass

    @abstractmethod
    def step(self, actions: Dict[str, Any]) -> Tuple[
        Dict[str, Any],  # observations
        Dict[str, float],  # rewards
        Dict[str, bool],  # dones
        Dict[str, bool],  # truncated
        Dict[str, Any]  # infos
    ]:
        """
        Execute one step in the environment.

        Args:
            actions: Dict[agent_id, action]

        Returns:
            observations: Dict[agent_id, observation]
            rewards: Dict[agent_id, reward]
            dones: Dict[agent_id, done]
            truncated: Dict[agent_id, truncated]
            infos: Dict[agent_id, info]
        """
        pass

    @abstractmethod
    def render(self) -> np.ndarray:
        """
        Render the environment as RGB array.

        Returns:
            frame: np.ndarray of shape (height, width, 3)
        """
        pass

    @abstractmethod
    def get_agent_view(self, agent_id: str) -> Optional[np.ndarray]:
        """
        Render from a specific agent's perspective (if supported).

        Args:
            agent_id: ID of the agent

        Returns:
            frame: np.ndarray or None if not supported
        """
        pass

    @abstractmethod
    def close(self):
        """Clean up environment resources"""
        pass

    # Helper properties

    @property
    def has_communication(self) -> bool:
        """Whether agents can communicate"""
        return False

    @property
    def communication_channels(self) -> int:
        """Number of communication channels (0 if no communication)"""
        return 0


class SingleAgentWrapper(UnifiedEnvironmentWrapper):
    """
    Wraps Gymnasium single-agent environments to conform to UnifiedEnvironmentWrapper interface.

    Makes single-agent environments look like multi-agent with num_agents=1.
    """

    def __init__(self, env: gym.Env):
        """
        Args:
            env: Gymnasium environment instance
        """
        self._env = env
        self._agent_id = "agent_0"

    @property
    def num_agents(self) -> int:
        return 1

    @property
    def agent_ids(self) -> List[str]:
        return [self._agent_id]

    @property
    def is_multi_agent(self) -> bool:
        return False

    @property
    def observation_spaces(self) -> Dict[str, spaces.Space]:
        return {self._agent_id: self._env.observation_space}

    @property
    def action_spaces(self) -> Dict[str, spaces.Space]:
        return {self._agent_id: self._env.action_space}

    @property
    def team_structure(self) -> Optional[List[TeamStructure]]:
        return None

    @property
    def scenario_type(self) -> str:
        return "single-agent"

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset the environment"""
        if seed is not None:
            obs, info = self._env.reset(seed=seed)
        else:
            obs, info = self._env.reset()

        return {self._agent_id: obs}, {self._agent_id: info}

    def step(self, actions: Dict[str, Any]) -> Tuple[
        Dict[str, Any],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any]
    ]:
        """Execute one step"""
        action = actions[self._agent_id]
        obs, reward, terminated, truncated, info = self._env.step(action)

        return (
            {self._agent_id: obs},
            {self._agent_id: reward},
            {self._agent_id: terminated},
            {self._agent_id: truncated},
            {self._agent_id: info}
        )

    def render(self) -> np.ndarray:
        """Render the environment"""
        return self._env.render()

    def get_agent_view(self, agent_id: str) -> Optional[np.ndarray]:
        """For single-agent, agent view is same as global view"""
        if agent_id == self._agent_id:
            return self.render()
        return None

    def close(self):
        """Close the environment"""
        self._env.close()

    # Expose original environment for compatibility
    @property
    def unwrapped(self):
        """Access the original Gymnasium environment"""
        return self._env


class MultiAgentEnvironmentInfo:
    """
    Stores metadata about multi-agent environment.
    Used for configuration and UI display.
    """

    def __init__(
        self,
        env_id: str,
        framework: str,  # 'pettingzoo', 'vmas', 'smac', etc.
        num_agents: Union[int, Tuple[int, int]],  # Fixed number or (min, max) range
        scenario_type: str,  # 'cooperative', 'competitive', 'mixed'
        supports_communication: bool = False,
        agent_type: str = "homogeneous",  # 'homogeneous' or 'heterogeneous'
        has_teams: bool = False,
        description: str = ""
    ):
        self.env_id = env_id
        self.framework = framework
        self.num_agents = num_agents
        self.scenario_type = scenario_type
        self.supports_communication = supports_communication
        self.agent_type = agent_type
        self.has_teams = has_teams
        self.description = description

    @property
    def num_agents_display(self) -> str:
        """Human-readable agent count"""
        if isinstance(self.num_agents, int):
            return str(self.num_agents)
        else:
            return f"{self.num_agents[0]}-{self.num_agents[1]}"

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            "env_id": self.env_id,
            "framework": self.framework,
            "num_agents": self.num_agents,
            "num_agents_display": self.num_agents_display,
            "scenario_type": self.scenario_type,
            "supports_communication": self.supports_communication,
            "agent_type": self.agent_type,
            "has_teams": self.has_teams,
            "description": self.description
        }


# Registry for multi-agent environment creators
# Will be populated as we add PettingZoo, VMAS, etc.
MULTI_AGENT_ENV_REGISTRY: Dict[str, MultiAgentEnvironmentInfo] = {}


def register_multi_agent_env(info: MultiAgentEnvironmentInfo):
    """Register a multi-agent environment in the global registry"""
    MULTI_AGENT_ENV_REGISTRY[info.env_id] = info


def is_multi_agent_env(env_id: str) -> bool:
    """Check if environment ID corresponds to a multi-agent environment"""
    return env_id in MULTI_AGENT_ENV_REGISTRY


def get_multi_agent_env_info(env_id: str) -> Optional[MultiAgentEnvironmentInfo]:
    """Get metadata for a multi-agent environment"""
    return MULTI_AGENT_ENV_REGISTRY.get(env_id)
