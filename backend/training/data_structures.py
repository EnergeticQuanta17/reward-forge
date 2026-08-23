"""
Enhanced data structures for comprehensive RL training metrics collection.
Implements the data requirements specified in BACKEND_DATA_REQUIREMENTS.md
"""

import numpy as np
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field
from collections import deque
import logging

logger = logging.getLogger(__name__)

@dataclass
class QValuesMetrics:
    """Q-values statistics for value-based algorithms."""
    mean: float = 0.0
    std: float = 0.0
    max: float = 0.0
    min: float = 0.0

@dataclass
class PolicyMetrics:
    """Policy-specific metrics for policy-based algorithms."""
    entropy: float = 0.0
    kl_divergence: Optional[float] = None
    clip_fraction: Optional[float] = None
    explained_variance: Optional[float] = None

@dataclass
class AlgorithmSpecificMetrics:
    """Container for algorithm-specific metrics."""
    # DQN/Double DQN
    q_values: Optional[QValuesMetrics] = None
    target_q_values: Optional[QValuesMetrics] = None
    replay_buffer_size: Optional[int] = None
    target_network_update_frequency: Optional[int] = None
    
    # PPO
    policy_loss: Optional[float] = None
    value_loss: Optional[float] = None
    entropy_loss: Optional[float] = None
    
    # A2C/A3C
    actor_loss: Optional[float] = None
    critic_loss: Optional[float] = None
    entropy_bonus: Optional[float] = None
    value_function_loss: Optional[float] = None
    advantage_mean: Optional[float] = None
    advantage_std: Optional[float] = None
    
    # SAC
    alpha_loss: Optional[float] = None
    temperature: Optional[float] = None
    q1_values: Optional[QValuesMetrics] = None
    q2_values: Optional[QValuesMetrics] = None

@dataclass
class EpisodeMetrics:
    """Comprehensive metrics for a single episode."""
    episode: int
    reward: float
    length: int
    exploration_steps: int = 0
    exploitation_steps: int = 0
    final_loss: float = 0.0
    epsilon: float = 0.0
    learning_rate: float = 0.0
    gradient_norm: float = 0.0
    timestamp: float = field(default_factory=time.time)
    algorithm_metrics: AlgorithmSpecificMetrics = field(default_factory=AlgorithmSpecificMetrics)

@dataclass
class TrainingStepMetrics:
    """Metrics collected at each training step."""
    step: int
    loss: float = 0.0
    gradient_norm: float = 0.0
    learning_rate: float = 0.0
    timestamp: float = field(default_factory=time.time)
    algorithm_metrics: AlgorithmSpecificMetrics = field(default_factory=AlgorithmSpecificMetrics)

class MovingStatistics:
    """Efficient moving statistics calculation with configurable window size."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.values = deque(maxlen=window_size)
        self._sum = 0.0
        self._sum_sq = 0.0
    
    def add(self, value: float):
        """Add a new value and update statistics."""
        if len(self.values) == self.window_size:
            # Remove oldest value from sums
            old_value = self.values[0]
            self._sum -= old_value
            self._sum_sq -= old_value * old_value
        
        # Add new value
        self.values.append(value)
        self._sum += value
        self._sum_sq += value * value
    
    def mean(self) -> float:
        """Get current mean."""
        if not self.values:
            return 0.0
        return self._sum / len(self.values)
    
    def std(self) -> float:
        """Get current standard deviation."""
        if len(self.values) < 2:
            return 0.0
        
        n = len(self.values)
        variance = (self._sum_sq / n) - (self._sum / n) ** 2
        return max(0.0, variance) ** 0.5
    
    def min(self) -> float:
        """Get minimum value in window."""
        return min(self.values) if self.values else 0.0
    
    def max(self) -> float:
        """Get maximum value in window."""
        return max(self.values) if self.values else 0.0
    
    def get_all_values(self) -> List[float]:
        """Get all values in the current window."""
        return list(self.values)

class ComprehensiveTrainingMetrics:
    """Comprehensive training metrics collector with multiple window sizes."""
    
    def __init__(self, window_sizes: List[int] = None):
        if window_sizes is None:
            window_sizes = [10, 50, 100]
        
        self.window_sizes = window_sizes
        self.start_time = time.time()
        
        # Episode-level metrics
        self.episode_rewards = MovingStatistics(max(window_sizes))
        self.episode_lengths = MovingStatistics(max(window_sizes))
        self.exploration_ratios = MovingStatistics(max(window_sizes))
        
        # Training step metrics
        self.losses = MovingStatistics(max(window_sizes))
        self.gradient_norms = MovingStatistics(max(window_sizes))
        self.learning_rates = MovingStatistics(max(window_sizes))
        
        # Algorithm-specific metric trackers
        self.q_value_means = MovingStatistics(max(window_sizes))
        self.policy_entropies = MovingStatistics(max(window_sizes))
        self.actor_losses = MovingStatistics(max(window_sizes))
        self.critic_losses = MovingStatistics(max(window_sizes))
        
        # Raw data storage for export
        self.episode_data: List[EpisodeMetrics] = []
        self.step_data: List[TrainingStepMetrics] = []
        
        # Current state
        self.current_episode = 0
        self.current_step = 0
        self.best_reward = float('-inf')
        self.best_episode = 0
        self.cumulative_reward = 0.0
        self.end_time: Optional[float] = None
        
        # Aggregated statistics for different window sizes
        self.windowed_stats: Dict[int, Dict[str, MovingStatistics]] = {}
        for window_size in window_sizes:
            self.windowed_stats[window_size] = {
                'rewards': MovingStatistics(window_size),
                'lengths': MovingStatistics(window_size),
                'losses': MovingStatistics(window_size),
                'exploration_ratios': MovingStatistics(window_size)
            }
    
    def add_episode_data(self, episode_metrics: EpisodeMetrics):
        """Add episode-level metrics."""
        self.current_episode = episode_metrics.episode
        self.cumulative_reward += episode_metrics.reward
        
        # Update best reward tracking
        if episode_metrics.reward > self.best_reward:
            self.best_reward = episode_metrics.reward
            self.best_episode = episode_metrics.episode
        
        # Add to moving statistics
        self.episode_rewards.add(episode_metrics.reward)
        self.episode_lengths.add(episode_metrics.length)
        
        # Calculate exploration ratio
        total_steps = episode_metrics.exploration_steps + episode_metrics.exploitation_steps
        exploration_ratio = episode_metrics.exploration_steps / total_steps if total_steps > 0 else 0.0
        self.exploration_ratios.add(exploration_ratio)
        
        # Add algorithm-specific metrics
        if episode_metrics.algorithm_metrics.q_values:
            self.q_value_means.add(episode_metrics.algorithm_metrics.q_values.mean)
        
        if episode_metrics.algorithm_metrics.policy_loss is not None:
            self.policy_entropies.add(episode_metrics.algorithm_metrics.policy_loss)
        
        if episode_metrics.algorithm_metrics.actor_loss is not None:
            self.actor_losses.add(episode_metrics.algorithm_metrics.actor_loss)
        
        if episode_metrics.algorithm_metrics.critic_loss is not None:
            self.critic_losses.add(episode_metrics.algorithm_metrics.critic_loss)
        
        # Update windowed statistics
        for window_size, stats in self.windowed_stats.items():
            stats['rewards'].add(episode_metrics.reward)
            stats['lengths'].add(episode_metrics.length)
            stats['exploration_ratios'].add(exploration_ratio)
        
        # Store raw data
        self.episode_data.append(episode_metrics)
        
        logger.debug(f"Added episode {episode_metrics.episode} data: reward={episode_metrics.reward:.2f}, "
                    f"length={episode_metrics.length}, exploration_ratio={exploration_ratio:.3f}")
    
    def add_step_data(self, step_metrics: TrainingStepMetrics):
        """Add training step-level metrics."""
        self.current_step = step_metrics.step
        
        # Add to moving statistics
        if step_metrics.loss > 0:  # Only add positive losses
            self.losses.add(step_metrics.loss)
        
        if step_metrics.gradient_norm > 0:
            self.gradient_norms.add(step_metrics.gradient_norm)
        
        if step_metrics.learning_rate > 0:
            self.learning_rates.add(step_metrics.learning_rate)
        
        # Update windowed statistics for losses
        if step_metrics.loss > 0:
            for window_size, stats in self.windowed_stats.items():
                stats['losses'].add(step_metrics.loss)
        
        # Store raw data (with sampling for long training runs)
        if len(self.step_data) < 10000 or step_metrics.step % 100 == 0:
            self.step_data.append(step_metrics)
    
    def get_current_statistics(self, window_size: int = 100) -> Dict[str, Any]:
        """Get current training statistics for a specific window size."""
        elapsed_time = time.time() - self.start_time
        
        # Use the closest available window size
        available_window = min(self.window_sizes, key=lambda x: abs(x - window_size))
        windowed_stats = self.windowed_stats.get(available_window, self.windowed_stats[self.window_sizes[0]])
        
        stats = {
            # Episode metrics
            "episode": self.current_episode,
            "total_episodes": len(self.episode_data),
            "current_reward": self.episode_data[-1].reward if self.episode_data else 0.0,
            "average_reward": windowed_stats['rewards'].mean(),
            "best_reward": self.best_reward,
            "cumulative_reward": self.cumulative_reward,
            "moving_average_reward": windowed_stats['rewards'].mean(),
            
            # Progress tracking
            "progress_percentage": 0.0,  # Will be calculated by callback
            "elapsed_time_seconds": int(elapsed_time),
            "estimated_time_remaining_seconds": 0,  # Will be calculated by callback
            
            # Episode details
            "episode_length": self.episode_data[-1].length if self.episode_data else 0,
            "exploration_steps": self.episode_data[-1].exploration_steps if self.episode_data else 0,
            "exploitation_steps": self.episode_data[-1].exploitation_steps if self.episode_data else 0,
            
            # Learning metrics
            "loss": self.losses.mean() if self.losses.values else 0.0,
            "epsilon": self.episode_data[-1].epsilon if self.episode_data else 0.0,
            "learning_rate": self.learning_rates.mean() if self.learning_rates.values else 0.0,
            "gradient_norm": self.gradient_norms.mean() if self.gradient_norms.values else 0.0,
            
            # Policy metrics
            "policy_entropy": self.policy_entropies.mean() if self.policy_entropies.values else 0.0,
        }
        
        # Add algorithm-specific metrics from latest episode
        if self.episode_data:
            latest_episode = self.episode_data[-1]
            algo_metrics = latest_episode.algorithm_metrics
            
            # Q-values (DQN-style algorithms)
            if algo_metrics.q_values:
                stats["q_values"] = {
                    "mean": algo_metrics.q_values.mean,
                    "std": algo_metrics.q_values.std,
                    "max": algo_metrics.q_values.max,
                    "min": algo_metrics.q_values.min
                }
            
            # Policy metrics
            if algo_metrics.actor_loss is not None:
                stats["actor_loss"] = algo_metrics.actor_loss
            if algo_metrics.critic_loss is not None:
                stats["critic_loss"] = algo_metrics.critic_loss
            if algo_metrics.value_function_loss is not None:
                stats["value_function_loss"] = algo_metrics.value_function_loss
        
        return stats
    
    def get_aggregated_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get aggregated metrics for different window sizes."""
        aggregated = {}
        
        for window_size in self.window_sizes:
            stats = self.windowed_stats[window_size]
            aggregated[f"window_{window_size}"] = {
                "mean_reward": stats['rewards'].mean(),
                "std_reward": stats['rewards'].std(),
                "min_reward": stats['rewards'].min(),
                "max_reward": stats['rewards'].max(),
                "mean_length": stats['lengths'].mean(),
                "mean_loss": stats['losses'].mean(),
                "exploration_ratio": stats['exploration_ratios'].mean()
            }
        
        return aggregated
    
    def export_training_data(self, session_id: str, algorithm: str, environment: str,
                           hyperparameters: Dict[str, Any]) -> Dict[str, Any]:
        """Export comprehensive training data for analysis."""
        elapsed_time = (self.end_time - self.start_time) if self.end_time else (time.time() - self.start_time)
        
        return {
            "metadata": {
                "session_id": session_id,
                "algorithm": algorithm,
                "environment": environment,
                "total_episodes": len(self.episode_data),
                "total_training_time": elapsed_time,
                "hyperparameters": hyperparameters,
                "export_timestamp": datetime.utcnow().isoformat()
            },
            "episode_data": [
                {
                    "episode": ep.episode,
                    "reward": ep.reward,
                    "length": ep.length,
                    "exploration_steps": ep.exploration_steps,
                    "exploitation_steps": ep.exploitation_steps,
                    "final_loss": ep.final_loss,
                    "epsilon": ep.epsilon,
                    "learning_rate": ep.learning_rate,
                    "gradient_norm": ep.gradient_norm,
                    "timestamp": ep.timestamp
                }
                for ep in self.episode_data
            ],
            "training_steps": [
                {
                    "step": step.step,
                    "loss": step.loss,
                    "gradient_norm": step.gradient_norm,
                    "learning_rate": step.learning_rate,
                    "timestamp": step.timestamp
                }
                for step in self.step_data[-1000:]  # Last 1000 steps
            ],
            "aggregated_metrics": self.get_aggregated_metrics(),
            "final_statistics": {
                "best_reward": self.best_reward,
                "average_reward": self.episode_rewards.mean(),
                "success_rate": self._calculate_success_rate(),
                "convergence_episode": self._estimate_convergence_episode(),
                "final_loss": self.losses.mean() if self.losses.values else 0.0,
                "total_steps": self.current_step
            }
        }
    
    def _calculate_success_rate(self, threshold: float = 0.0) -> float:
        """Calculate success rate based on reward threshold."""
        if not self.episode_data:
            return 0.0
        
        successful_episodes = sum(1 for ep in self.episode_data if ep.reward >= threshold)
        return successful_episodes / len(self.episode_data)
    
    def _estimate_convergence_episode(self) -> int:
        """Estimate when the algorithm converged (simplified heuristic)."""
        if len(self.episode_data) < 20:
            return len(self.episode_data)
        
        # Look for the episode where reward became consistently high
        # (within top 25% of all rewards for at least 10 consecutive episodes)
        all_rewards = [ep.reward for ep in self.episode_data]
        threshold = np.percentile(all_rewards, 75)
        
        consecutive_count = 0
        for i, ep in enumerate(self.episode_data):
            if ep.reward >= threshold:
                consecutive_count += 1
                if consecutive_count >= 10:
                    return max(1, i - 9)  # Episode where the streak started
            else:
                consecutive_count = 0
        
        return len(self.episode_data)  # Fallback to total episodes
