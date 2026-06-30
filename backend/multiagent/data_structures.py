"""
Multi-Agent Data Structures
===========================

Data structures for tracking multi-agent RL training metrics,
agent states, team performance, and coordination metrics.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
import numpy as np


class AgentStatus(Enum):
    """Status of an individual agent during episode"""
    ACTIVE = "active"
    DONE = "done"  # Agent finished episode
    CRASHED = "crashed"  # Agent encountered error
    INACTIVE = "inactive"  # Agent not yet activated


class ScenarioType(Enum):
    """Type of multi-agent scenario"""
    COOPERATIVE = "cooperative"
    COMPETITIVE = "competitive"
    MIXED = "mixed"
    SINGLE_AGENT = "single-agent"


@dataclass
class AgentMetrics:
    """
    Metrics for a single agent in an episode.
    """
    agent_id: str
    episode_reward: float = 0.0
    actions_taken: int = 0
    current_action: Optional[Any] = None
    status: AgentStatus = AgentStatus.ACTIVE

    # Additional metrics
    average_reward_per_step: float = 0.0
    episode_length: int = 0
    collision_count: int = 0  # For navigation tasks
    success_count: int = 0  # For task completion


@dataclass
class TeamMetrics:
    """
    Metrics for a team in multi-agent scenarios.
    """
    team_id: str
    agent_ids: List[str]
    team_reward: float = 0.0
    team_success: bool = False
    coordination_score: float = 0.0


@dataclass
class MultiAgentEpisodeData:
    """
    Complete data for one multi-agent episode.
    """
    episode: int
    timestamp: float

    # Per-agent metrics
    agent_metrics: Dict[str, AgentMetrics] = field(default_factory=dict)

    # Team metrics (if applicable)
    team_metrics: Optional[Dict[str, TeamMetrics]] = None

    # Global metrics
    global_reward: float = 0.0  # Sum of all agent rewards
    episode_length: int = 0
    success: bool = False

    # Coordination metrics
    coordination_score: float = 0.0
    interaction_count: int = 0  # Number of agent-agent interactions


@dataclass
class MultiAgentStepData:
    """
    Data for a single step in multi-agent training.
    """
    step: int

    # Per-agent data
    observations: Dict[str, Any]
    actions: Dict[str, Any]
    rewards: Dict[str, float]
    dones: Dict[str, bool]
    truncated: Dict[str, bool]
    infos: Dict[str, Any]

    # Optional: communication messages
    communications: Optional[Dict[str, Any]] = None


@dataclass
class MultiAgentTrajectory:
    """
    Complete trajectory for a multi-agent episode.
    Stores all steps for replay and analysis.
    """
    episode_id: int
    agent_ids: List[str]
    total_steps: int
    total_reward: float  # Global reward

    # All steps in the episode
    steps: List[MultiAgentStepData] = field(default_factory=list)

    # Per-agent trajectories (for individual analysis)
    agent_rewards: Dict[str, List[float]] = field(default_factory=dict)
    agent_actions: Dict[str, List[Any]] = field(default_factory=dict)

    def get_agent_trajectory(self, agent_id: str) -> List[Tuple[Any, Any, float]]:
        """
        Get trajectory for specific agent.

        Returns:
            List of (observation, action, reward) tuples
        """
        trajectory = []
        for step in self.steps:
            if agent_id in step.observations:
                trajectory.append((
                    step.observations[agent_id],
                    step.actions.get(agent_id),
                    step.rewards.get(agent_id, 0.0)
                ))
        return trajectory


@dataclass
class CoordinationMetrics:
    """
    Metrics measuring agent coordination and interaction.
    """
    # Interaction heatmap: matrix of interaction frequencies between agents
    interaction_heatmap: np.ndarray

    # Cooperation score: how well agents coordinate (0-1)
    cooperation_score: float

    # Communication metrics (if applicable)
    message_count: Optional[Dict[str, int]] = None  # {agent_id: num_messages_sent}
    communication_graph: Optional[Dict[Tuple[str, str], int]] = None  # {(sender, receiver): count}

    # Spatial proximity metrics
    average_distance: Optional[float] = None  # Average distance between agents
    proximity_events: Optional[int] = None  # Number of times agents were close

    # Role specialization (if detected)
    role_assignments: Optional[Dict[str, str]] = None  # {agent_id: role_name}


@dataclass
class MultiAgentSessionTrainingData:
    """
    Aggregated training data for a multi-agent session.
    Extends SessionTrainingData for multi-agent scenarios.
    """
    session_id: str

    # Episode data
    episode_data: List[MultiAgentEpisodeData] = field(default_factory=list)

    # Best episodes per metric
    best_episode_global_reward: int = 0
    best_global_reward: float = float('-inf')
    best_episode_coordination: int = 0
    best_coordination_score: float = 0.0

    # Trajectories (best, worst, latest)
    best_trajectory: Optional[MultiAgentTrajectory] = None
    worst_trajectory: Optional[MultiAgentTrajectory] = None
    latest_trajectory: Optional[MultiAgentTrajectory] = None

    # Per-agent statistics
    agent_statistics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # Structure: {agent_id: {"avg_reward": 123.4, "avg_length": 200, ...}}

    # Coordination metrics over time
    coordination_history: List[CoordinationMetrics] = field(default_factory=list)

    def add_episode(self, episode_data: MultiAgentEpisodeData):
        """Add episode data and update statistics"""
        self.episode_data.append(episode_data)

        # Update best episodes
        if episode_data.global_reward > self.best_global_reward:
            self.best_global_reward = episode_data.global_reward
            self.best_episode_global_reward = episode_data.episode

        if episode_data.coordination_score > self.best_coordination_score:
            self.best_coordination_score = episode_data.coordination_score
            self.best_episode_coordination = episode_data.episode

        # Update per-agent statistics
        for agent_id, metrics in episode_data.agent_metrics.items():
            if agent_id not in self.agent_statistics:
                self.agent_statistics[agent_id] = {
                    "total_reward": 0.0,
                    "total_episodes": 0,
                    "avg_reward": 0.0,
                    "best_reward": float('-inf'),
                    "worst_reward": float('inf')
                }

            stats = self.agent_statistics[agent_id]
            stats["total_reward"] += metrics.episode_reward
            stats["total_episodes"] += 1
            stats["avg_reward"] = stats["total_reward"] / stats["total_episodes"]
            stats["best_reward"] = max(stats["best_reward"], metrics.episode_reward)
            stats["worst_reward"] = min(stats["worst_reward"], metrics.episode_reward)

    def get_agent_average_reward(self, agent_id: str) -> float:
        """Get average reward for a specific agent"""
        return self.agent_statistics.get(agent_id, {}).get("avg_reward", 0.0)

    def get_average_global_reward(self) -> float:
        """Get average global reward across all episodes"""
        if not self.episode_data:
            return 0.0
        total = sum(ep.global_reward for ep in self.episode_data)
        return total / len(self.episode_data)


@dataclass
class MultiAgentExplanation:
    """
    Explanation for a multi-agent decision.
    Extends single-agent explanation with multi-agent context.
    """
    agent_id: str
    step: int

    # Own decision
    chosen_action: Any
    confidence_score: float

    # Algorithm-specific values
    q_values: Optional[np.ndarray] = None
    policy_probs: Optional[np.ndarray] = None
    value_estimate: Optional[float] = None

    # Multi-agent context
    other_agents_observed: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Structure: {agent_id: {"position": [x, y], "velocity": [vx, vy], ...}}

    # Reasoning
    coordination_reasoning: str = ""  # "Agent moved left to avoid Agent 2"
    team_context: str = ""  # "Agent 1 covering landmark 3"

    # Action ranking
    top_actions: List[Tuple[Any, float, str]] = field(default_factory=list)
    # Structure: [(action, value, reasoning), ...]

    # Communication (if applicable)
    messages_sent: Optional[List[str]] = None
    messages_received: Optional[List[str]] = None


def compute_interaction_heatmap(
    trajectories: Dict[str, List[Dict[str, Any]]],
    distance_threshold: float = 1.0
) -> np.ndarray:
    """
    Compute interaction heatmap between agents.

    Args:
        trajectories: {agent_id: [states]} where each state contains position
        distance_threshold: Distance threshold for counting an interaction

    Returns:
        Interaction matrix of shape (n_agents, n_agents)
    """
    agent_ids = list(trajectories.keys())
    n_agents = len(agent_ids)
    heatmap = np.zeros((n_agents, n_agents))

    # Count interactions at each timestep
    max_steps = min(len(traj) for traj in trajectories.values())

    for step in range(max_steps):
        positions = {}
        for agent_id in agent_ids:
            state = trajectories[agent_id][step]
            if "position" in state:
                positions[agent_id] = np.array(state["position"])

        # Compute pairwise distances
        for i, agent_i in enumerate(agent_ids):
            for j, agent_j in enumerate(agent_ids):
                if i != j and agent_i in positions and agent_j in positions:
                    distance = np.linalg.norm(positions[agent_i] - positions[agent_j])
                    if distance < distance_threshold:
                        heatmap[i, j] += 1

    return heatmap


def compute_cooperation_score(
    agent_rewards: Dict[str, List[float]],
    global_rewards: List[float]
) -> float:
    """
    Compute cooperation score based on reward correlation.

    A high score indicates agents are cooperating well (rewards correlated).
    A low score indicates independent or conflicting behavior.

    Args:
        agent_rewards: {agent_id: [rewards per episode]}
        global_rewards: [global reward per episode]

    Returns:
        Cooperation score (0-1)
    """
    if not agent_rewards or not global_rewards:
        return 0.0

    # Compute correlation between individual and global rewards
    correlations = []
    for agent_id, rewards in agent_rewards.items():
        if len(rewards) > 1 and len(global_rewards) > 1:
            corr = np.corrcoef(rewards, global_rewards)[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)

    if not correlations:
        return 0.0

    # Average correlation, normalized to 0-1
    avg_corr = np.mean(correlations)
    return (avg_corr + 1) / 2  # Convert from [-1, 1] to [0, 1]
