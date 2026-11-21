from training.loop_trace import LoopTrace
import os
import logging
import time
import warnings
import threading
import platform
import json
import zipfile
import tempfile
import glob
import uuid
import re
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable, Union
from dataclasses import dataclass
import numpy as np

# Force headless operation before any imports that might trigger pygame
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

# Suppress common deprecation warnings from dependencies
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)

from stable_baselines3 import DQN, PPO, A2C, SAC, TD3, DDPG
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym
from training.algorithm_configs import ALGORITHM_CONFIGS
from training.config_loader import get_config_manager
from rendering.frame_cache import get_frame_cache
from utils.serialization import (
    validate_hyperparameters, create_training_update, 
    create_training_complete, create_training_stopped, create_error_message,
    create_demo_frame, create_demo_started, create_demo_completed,
    encode_image_to_jpeg_base64
)
from core.config import VIDEO_SAVE_PATH
from training.data_structures import (
    ComprehensiveTrainingMetrics, EpisodeMetrics, TrainingStepMetrics,
    AlgorithmSpecificMetrics, QValuesMetrics, PolicyMetrics
)
import cloudpickle
from rendering.mujoco_renderer import create_subprocess_renderer_if_needed

logger = logging.getLogger(__name__)

@dataclass
class EpisodeData:
    """Store data for individual training episodes."""
    episode: int
    reward: float
    length: int
    timestamp: float
    
@dataclass 
class SessionTrainingData:
    """Store complete training data for a session."""
    session_id: str
    episode_data: List[EpisodeData]
    best_episode: int
    best_reward: float
    total_episodes: int
    average_reward: float
    
    def get_episode_rewards(self) -> List[float]:
        """Get list of all episode rewards."""
        return [ep.reward for ep in self.episode_data]
    
    def get_best_episode_data(self) -> Optional[EpisodeData]:
        """Get data for the best performing episode."""
        if not self.episode_data:
            return None
        return max(self.episode_data, key=lambda ep: ep.reward)
    
    def get_latest_episode_data(self) -> Optional[EpisodeData]:
        """Get data for the most recent episode."""
        if not self.episode_data:
            return None
        return max(self.episode_data, key=lambda ep: ep.episode)
    
    def get_random_episode_data(self) -> Optional[EpisodeData]:
        """Get data for a random episode."""
        if not self.episode_data:
            return None
        import random
        return random.choice(self.episode_data)

class WebSocketCallback(BaseCallback):
    """Enhanced callback for sending comprehensive training updates via WebSocket."""
    
    def __init__(self, websocket_handler: Callable, session_id: str, 
                 total_timesteps: int, update_frequency: int = 100, 
                 max_episodes: int = None, verbose: int = 0,
                 pause_event: threading.Event = None, stop_event: threading.Event = None,
                 algorithm_name: str = "Unknown", success_threshold: float = None,
                 run_id: str = None, environment_id: str = None):
        super().__init__(verbose)
        self.websocket_handler = websocket_handler
        self.session_id = session_id
        self.algorithm_name = algorithm_name
        self.total_timesteps = total_timesteps
        self.max_episodes = max_episodes
        self.update_frequency = update_frequency
        self.pause_event = pause_event
        self.stop_event = stop_event
        self.success_threshold = success_threshold
        
        self.loop_trace = LoopTrace(session_id, run_id, environment_id, algorithm_name)

        # Initialize comprehensive metrics collector
        self.metrics = ComprehensiveTrainingMetrics()
        
        # Episode tracking
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.current_exploration_steps = 0
        self.current_exploitation_steps = 0
        self.step_count = 0
        self.start_time = time.time()
        
        # Episode timing tracking for episodes per second calculation
        self.current_episode_start_time = time.time()
        self.episode_start_times = []
        self.episode_end_times = []
        self.last_episode_duration = 0.0
        
        # Legacy compatibility
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_count = 0
        self.best_reward = float('-inf')
        self.best_episode = 0
        self.worst_reward = float('inf')
        self.worst_episode = 0
        self.recent_losses = []
        self.episode_data = []
        self.episode_term_history: List[Dict[str, Any]] = []

        # Trajectory storage for explainable AI
        # Store complete trajectories for best, worst, and latest episodes
        self.best_trajectory = None
        self.worst_trajectory = None
        self.latest_trajectory = None

        # Current episode trajectory being built
        self.current_trajectory = []
    
    def _on_training_start(self) -> None:
        """Called when training starts."""
        logger.info(f"[WebSocketCallback] Enhanced training started for session {self.session_id}")
        self.start_time = time.time()
        self.metrics.start_time = self.start_time
        # Initialize first episode timing
        self.current_episode_start_time = self.start_time
    
    def _on_step(self) -> bool:
        """Called at each training step with enhanced metrics collection."""
        # Check for stop signal
        if self.stop_event and self.stop_event.is_set():
            logger.info(f"[WebSocketCallback] Stop signal received for session {self.session_id}")
            return False  # Stop training
        
        # Check for pause signal
        if self.pause_event and self.pause_event.is_set():
            logger.info(f"[WebSocketCallback] Pause signal received for session {self.session_id}")
            # Wait until pause is cleared or stop is signaled
            while self.pause_event.is_set():
                if self.stop_event and self.stop_event.is_set():
                    logger.info(f"[WebSocketCallback] Stop signal during pause for session {self.session_id}")
                    return False  # Stop training
                time.sleep(0.1)  # Small sleep to avoid busy waiting
            logger.info(f"[WebSocketCallback] Resume signal received for session {self.session_id}")
        
        self.loop_trace.capture(getattr(self.model, "_last_obs", None), self.locals,
                                self.episode_count + 1, self.step_count + 1,
                                getattr(self.model.logger, "name_to_value", {}))
        self.step_count += 1
        self.current_episode_length += 1

        # Get rewards from environment
        rewards = self.locals.get("rewards", [0])
        if isinstance(rewards, (list, np.ndarray)):
            step_reward = float(rewards[0])
        else:
            step_reward = float(rewards)

        self.current_episode_reward += step_reward
        self._track_other_envs(rewards)

        # Capture trajectory data for this step
        self._capture_step_trajectory(step_reward)

        # Determine if this was an exploration or exploitation step
        # This is algorithm-specific and approximate
        is_exploration = self._is_exploration_step()
        if is_exploration is True:
            self.current_exploration_steps += 1
        elif is_exploration is False:
            self.current_exploitation_steps += 1

        # Collect step-level metrics
        self._collect_step_metrics()

        # Check if episode is done
        dones = self.locals.get("dones", [False])
        if isinstance(dones, (list, np.ndarray)):
            done = bool(dones[0])
        else:
            done = bool(dones)
        
        if done:
            self._handle_episode_completion()
            
            # Check if we've reached the maximum number of episodes
            if self.max_episodes and self.episode_count >= self.max_episodes:
                logger.info(f"[WebSocketCallback] Reached maximum episodes ({self.max_episodes}) for session {self.session_id}")
                return False  # Stop training
        
        # Send periodic updates during training
        if self.step_count % self.update_frequency == 0:
            self._send_step_update()
        
        return True
    
    def _num_envs(self) -> int:
        try:
            return max(1, int(getattr(self.training_env, "num_envs", 1) or 1))
        except Exception:
            return 1

    def _record_episode_terms(self, step_info: Dict[str, Any], reward: float, length: int) -> None:
        """Append one finished episode (from any env) to the per-episode training log."""
        terms = step_info.get("episode_reward_terms") or {}
        fitness_val = step_info.get("episode_fitness")
        self.episode_term_history.append({
            "episode": len(self.episode_term_history) + 1,
            "terms": terms,
            "fitness": float(fitness_val) if fitness_val is not None else None,
            "reward": float(reward),
            "length": int(length),
        })

    def _track_other_envs(self, rewards) -> None:
        """With parallel envs, log finished episodes of envs 1..N-1 too.

        Env 0 keeps driving the detailed per-episode metrics/trajectories (unchanged single-env
        path); this only makes the episode_terms log (forge train curve and divergence detector)
        cover every env instead of a 1/N sample.
        """
        if not isinstance(rewards, np.ndarray) or rewards.ndim == 0 or rewards.shape[0] <= 1:
            return
        n = rewards.shape[0]
        if getattr(self, "_other_ep_reward", None) is None or self._other_ep_reward.shape[0] != n:
            self._other_ep_reward = np.zeros(n, dtype=np.float64)
            self._other_ep_len = np.zeros(n, dtype=np.int64)
        self._other_ep_reward += rewards.astype(np.float64)
        self._other_ep_len += 1
        dones = self.locals.get("dones")
        infos = self.locals.get("infos") or []
        if not isinstance(dones, np.ndarray):
            return
        for i in range(1, n):
            if bool(dones[i]):
                info = infos[i] if i < len(infos) and isinstance(infos[i], dict) else {}
                self._record_episode_terms(info, float(self._other_ep_reward[i]), int(self._other_ep_len[i]))
                self._other_ep_reward[i] = 0.0
                self._other_ep_len[i] = 0

    def _capture_step_trajectory(self, step_reward: float):
        """Capture trajectory data for the current step."""
        try:
            # Get observation from locals - try multiple possible key names
            obs_array = None
            obs_keys = ["obs_tensor", "new_obs", "observations", "obs", "_last_obs"]
            for key in obs_keys:
                obs = self.locals.get(key)
                if obs is not None:
                    if isinstance(obs, np.ndarray):
                        obs_array = obs
                    elif hasattr(obs, 'cpu'):  # PyTorch tensor
                        obs_array = obs.cpu().numpy()
                    else:
                        obs_array = np.array(obs)

                    # Flatten if needed and take first observation if batched
                    if len(obs_array.shape) > 1:
                        obs_array = obs_array[0]
                    break

            # If still no observation, try to get it from environment
            if obs_array is None and hasattr(self, 'training_env') and hasattr(self.training_env, '_last_obs'):
                try:
                    last_obs = self.training_env._last_obs
                    if last_obs is not None:
                        if isinstance(last_obs, (list, tuple)) and len(last_obs) > 0:
                            obs_array = np.array(last_obs[0])
                        else:
                            obs_array = np.array(last_obs)
                except Exception:
                    pass

            # Get action - try multiple possible key names
            action = 0
            action_keys = ["actions", "action", "_last_actions"]
            for key in action_keys:
                actions = self.locals.get(key)
                if actions is not None:
                    if isinstance(actions, (list, np.ndarray)):
                        # Handle both discrete and continuous action spaces
                        if isinstance(actions, np.ndarray):
                            # For continuous actions, store the array as a list
                            # For discrete actions with shape (1,), extract the scalar
                            if actions.ndim == 0:
                                # Scalar numpy array
                                action = int(actions)
                            elif actions.size == 1:
                                # Single element array
                                action = int(actions.flatten()[0])
                            else:
                                # Multi-dimensional continuous action
                                action = actions.flatten().tolist()
                        else:
                            # Regular list
                            action = int(actions[0]) if len(actions) > 0 else 0
                    else:
                        # Single scalar value
                        action = int(actions)
                    break

            # Get done status - try multiple possible key names
            done = False
            done_keys = ["dones", "done", "episode_starts", "terminals"]
            for key in done_keys:
                dones = self.locals.get(key)
                if dones is not None:
                    if isinstance(dones, (list, np.ndarray)):
                        done = bool(dones[0]) if len(dones) > 0 else False
                    else:
                        done = bool(dones)
                    break

            # Store step data only if we have valid observation data
            if obs_array is not None:
                step_data = {
                    'step': self.current_episode_length,
                    'observation': obs_array.tolist(),
                    'action': action,
                    'reward': float(step_reward),
                    'done': done,
                    'truncated': False  # Will be updated if episode ends
                }

                self.current_trajectory.append(step_data)

                # Log successful capture for debugging (only occasionally to avoid spam)
                if self.step_count % 100 == 0:
                    logger.debug(f"Successfully captured trajectory step {self.step_count} for session {self.session_id}")
            else:
                # Log warning only occasionally to avoid spam
                if self.step_count % 100 == 0:
                    available_keys = list(self.locals.keys())
                    logger.debug(f"No observation data found in locals for session {self.session_id}. Available keys: {available_keys}")

        except Exception as e:
            logger.warning(f"Error capturing trajectory step for session {self.session_id}: {e}")

    def _is_exploration_step(self) -> Optional[bool]:
        """SB3 does not expose the selected action's random/greedy branch here."""
        # Epsilon is a probability, not a measurement of this transition.
        return None

    def _collect_step_metrics(self):
        """Collect metrics at each training step."""
        try:
            # Get current loss if available
            loss = 0.0
            gradient_norm = 0.0
            learning_rate = 0.0
            
            # Try to get loss from model logger
            if hasattr(self.model, 'logger') and hasattr(self.model.logger, 'name_to_value'):
                loss_dict = self.model.logger.name_to_value
                if isinstance(loss_dict, dict):
                    if 'train/loss' in loss_dict:
                        loss = float(loss_dict['train/loss'])
                    elif 'rollout/ep_len_mean' in loss_dict:
                        # Try alternative loss keys
                        for key in loss_dict:
                            if 'loss' in key.lower():
                                loss = float(loss_dict[key])
                                break
            
            # Get learning rate
            if hasattr(self.model, 'learning_rate'):
                learning_rate = float(self.model.learning_rate)
            elif hasattr(self.model, 'lr_schedule') and callable(self.model.lr_schedule):
                learning_rate = float(self.model.lr_schedule(1.0))
            
            # Create algorithm-specific metrics
            algo_metrics = self._collect_algorithm_specific_metrics()
            
            # Create step metrics object
            step_metrics = TrainingStepMetrics(
                step=self.step_count,
                loss=loss,
                gradient_norm=gradient_norm,
                learning_rate=learning_rate,
                algorithm_metrics=algo_metrics
            )
            
            # Add to comprehensive metrics
            self.metrics.add_step_data(step_metrics)
            
            # Store recent losses for compatibility
            if loss > 0:
                self.recent_losses.append(loss)
                if len(self.recent_losses) > 100:
                    self.recent_losses.pop(0)
                    
        except Exception as e:
            logger.debug(f"Could not collect step metrics: {e}")
    
    def _collect_algorithm_specific_metrics(self) -> AlgorithmSpecificMetrics:
        """Collect algorithm-specific metrics."""
        algo_metrics = AlgorithmSpecificMetrics()
        
        try:
            algorithm_type = type(self.model).__name__
            
            if algorithm_type == "DQN":
                algo_metrics = self._collect_dqn_metrics()
            elif algorithm_type == "PPO":
                algo_metrics = self._collect_ppo_metrics()
            elif algorithm_type in ["A2C", "A3C"]:
                algo_metrics = self._collect_a2c_metrics()
            elif algorithm_type == "SAC":
                algo_metrics = self._collect_sac_metrics()
            
        except Exception as e:
            logger.debug(f"Could not collect {self.algorithm_name} specific metrics: {e}")
        
        return algo_metrics
    
    def _collect_dqn_metrics(self) -> AlgorithmSpecificMetrics:
        """Collect DQN-specific metrics."""
        algo_metrics = AlgorithmSpecificMetrics()
        
        try:
            # Get Q-values statistics
            if hasattr(self.model, 'q_net') and hasattr(self.model.q_net, 'forward'):
                # This is approximate since we don't have current observation
                algo_metrics.q_values = QValuesMetrics(
                    mean=0.0,  # Would need current Q-values
                    std=0.0,
                    max=0.0,
                    min=0.0
                )
            
            # Get replay buffer size
            if hasattr(self.model, 'replay_buffer') and hasattr(self.model.replay_buffer, 'size'):
                algo_metrics.replay_buffer_size = self.model.replay_buffer.size()
            
        except Exception as e:
            logger.debug(f"Could not collect DQN metrics: {e}")
        
        return algo_metrics
    
    def _collect_ppo_metrics(self) -> AlgorithmSpecificMetrics:
        """Collect PPO-specific metrics."""
        algo_metrics = AlgorithmSpecificMetrics()
        
        try:
            # Try to get PPO-specific losses from logger
            if hasattr(self.model, 'logger') and hasattr(self.model.logger, 'name_to_value'):
                loss_dict = self.model.logger.name_to_value
                if isinstance(loss_dict, dict):
                    if 'train/policy_gradient_loss' in loss_dict:
                        algo_metrics.policy_loss = float(loss_dict['train/policy_gradient_loss'])
                    if 'train/value_loss' in loss_dict:
                        algo_metrics.value_loss = float(loss_dict['train/value_loss'])
                    if 'train/entropy_loss' in loss_dict:
                        algo_metrics.entropy_loss = float(loss_dict['train/entropy_loss'])
                    if 'train/clip_fraction' in loss_dict:
                        algo_metrics.clip_fraction = float(loss_dict['train/clip_fraction'])
                    if 'train/explained_variance' in loss_dict:
                        algo_metrics.explained_variance = float(loss_dict['train/explained_variance'])
                        
        except Exception as e:
            logger.debug(f"Could not collect PPO metrics: {e}")
        
        return algo_metrics
    
    def _collect_a2c_metrics(self) -> AlgorithmSpecificMetrics:
        """Collect A2C/A3C-specific metrics."""
        algo_metrics = AlgorithmSpecificMetrics()
        
        try:
            # Similar to PPO but with A2C-specific metrics
            if hasattr(self.model, 'logger') and hasattr(self.model.logger, 'name_to_value'):
                loss_dict = self.model.logger.name_to_value
                if isinstance(loss_dict, dict):
                    if 'train/policy_loss' in loss_dict:
                        algo_metrics.actor_loss = float(loss_dict['train/policy_loss'])
                    if 'train/value_loss' in loss_dict:
                        algo_metrics.critic_loss = float(loss_dict['train/value_loss'])
                        algo_metrics.value_function_loss = float(loss_dict['train/value_loss'])
                        
        except Exception as e:
            logger.debug(f"Could not collect A2C metrics: {e}")
        
        return algo_metrics
    
    def _collect_sac_metrics(self) -> AlgorithmSpecificMetrics:
        """Collect SAC-specific metrics."""
        algo_metrics = AlgorithmSpecificMetrics()
        
        try:
            if hasattr(self.model, 'logger') and hasattr(self.model.logger, 'name_to_value'):
                loss_dict = self.model.logger.name_to_value
                if isinstance(loss_dict, dict):
                    if 'train/actor_loss' in loss_dict:
                        algo_metrics.actor_loss = float(loss_dict['train/actor_loss'])
                    if 'train/critic_loss' in loss_dict:
                        algo_metrics.critic_loss = float(loss_dict['train/critic_loss'])
                    if 'train/ent_coef_loss' in loss_dict:
                        algo_metrics.alpha_loss = float(loss_dict['train/ent_coef_loss'])
                        
        except Exception as e:
            logger.debug(f"Could not collect SAC metrics: {e}")
        
        return algo_metrics
    
    def _calculate_episodes_per_second(self) -> tuple[float, float]:
        """Calculate episodes per second metrics.
        
        Returns:
            tuple: (current_episodes_per_second, average_episodes_per_second)
        """
        current_eps = 0.0
        average_eps = 0.0
        
        # Current episode per second (instantaneous rate based on last episode)
        if self.last_episode_duration > 0:
            current_eps = 1.0 / self.last_episode_duration
        
        # Average episodes per second (total episodes / total time)
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 0 and self.episode_count > 0:
            average_eps = self.episode_count / elapsed_time
        
        return current_eps, average_eps
    
    def _handle_episode_completion(self):
        """Handle episode completion with comprehensive metrics."""
        current_time = time.time()
        
        # Track episode timing
        self.episode_end_times.append(current_time)
        self.last_episode_duration = current_time - self.current_episode_start_time
        
        self.episode_count += 1
        
        # Legacy compatibility
        self.episode_rewards.append(self.current_episode_reward)
        self.episode_lengths.append(self.current_episode_length)
        
        # Update best reward tracking and store trajectory
        if self.current_episode_reward > self.best_reward:
            self.best_reward = self.current_episode_reward
            self.best_episode = self.episode_count
            # Store the best trajectory
            self.best_trajectory = {
                'episode_id': self.episode_count,
                'total_reward': self.current_episode_reward,
                'steps': list(self.current_trajectory)  # Make a copy
            }
            logger.info(f"Stored new best trajectory: Episode {self.episode_count}, Reward: {self.current_episode_reward:.2f}")

        # Update worst reward tracking and store trajectory
        if self.current_episode_reward < self.worst_reward:
            self.worst_reward = self.current_episode_reward
            self.worst_episode = self.episode_count
            # Store the worst trajectory
            self.worst_trajectory = {
                'episode_id': self.episode_count,
                'total_reward': self.current_episode_reward,
                'total_steps': self.current_episode_length,
                'steps': list(self.current_trajectory)  # Make a copy
            }
            logger.info(f"Stored new worst trajectory: Episode {self.episode_count}, Reward: {self.current_episode_reward:.2f}")

        # Always update latest trajectory
        self.latest_trajectory = {
            'episode_id': self.episode_count,
            'total_reward': self.current_episode_reward,
            'total_steps': self.current_episode_length,
            'steps': list(self.current_trajectory)  # Make a copy
        }

        # Log trajectory capture status for debugging
        trajectory_steps = len(self.current_trajectory)
        logger.info(f"Episode {self.episode_count} completed: {trajectory_steps} trajectory steps captured out of {self.current_episode_length} total steps")
        
        # Get current algorithm-specific metrics
        algo_metrics = self._collect_algorithm_specific_metrics()
        
        # Get current epsilon if available
        epsilon = 0.0
        if hasattr(self.model, 'exploration_rate'):
            epsilon = float(self.model.exploration_rate)
        
        # Get current learning rate
        learning_rate = 0.0
        if hasattr(self.model, 'learning_rate'):
            learning_rate = float(self.model.learning_rate)
        
        # Create comprehensive episode metrics
        episode_metrics = EpisodeMetrics(
            episode=self.episode_count,
            reward=self.current_episode_reward,
            length=self.current_episode_length,
            exploration_steps=self.current_exploration_steps,
            exploitation_steps=self.current_exploitation_steps,
            final_loss=self.recent_losses[-1] if self.recent_losses else 0.0,
            epsilon=epsilon,
            learning_rate=learning_rate,
            gradient_norm=0.0,  # Would need gradient computation
            algorithm_metrics=algo_metrics
        )
        
        # Add to comprehensive metrics
        self.metrics.add_episode_data(episode_metrics)
        
        # Store for legacy compatibility
        episode_info = {
            "episode": self.episode_count,
            "reward": self.current_episode_reward,
            "length": self.current_episode_length,
            "timestamp": time.time()
        }
        self.episode_data.append(episode_info)

        # Collect episode reward terms and fitness from env info if available
        infos = self.locals.get("infos", [{}])
        step_info = infos[0] if (infos and isinstance(infos, (list, tuple)) and isinstance(infos[0], dict)) else {}
        self._record_episode_terms(step_info, self.current_episode_reward, self.current_episode_length)
        
        # Send episode completion update
        self._send_episode_update()
        
        # Reset episode counters and start timing for next episode
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.current_exploration_steps = 0
        self.current_exploitation_steps = 0

        # Reset trajectory for next episode
        self.current_trajectory = []

        # Start timing for next episode
        self.current_episode_start_time = current_time
        self.episode_start_times.append(current_time)
    
    def _on_training_end(self) -> None:
        """Called when training ends with enhanced metrics."""
        logger.info(f"[WebSocketCallback] Enhanced training ended for session {self.session_id}")
        
        total_time = int(time.time() - self.start_time)
        final_avg_reward = np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0.0
        
        # Send training completion message
        message = create_training_complete(
            session_id=self.session_id,
            total_episodes=self.episode_count,
            final_average_reward=float(final_avg_reward),
            best_reward=float(self.best_reward),
            total_training_time_seconds=total_time,
            training_summary={
                "convergence_episode": self.metrics._estimate_convergence_episode(),
                "final_loss": self.recent_losses[-1] if self.recent_losses else 0.0,
                "total_steps": self.step_count
            }
        )
        
        try:
            self.websocket_handler(message)
        except Exception as e:
            logger.error(f"Error sending training completion for session {self.session_id}: {e}")
    
    def _send_episode_update(self):
        """Send enhanced episode completion update."""
        if self.episode_count == 0:
            return
            
        # Get current comprehensive statistics
        current_stats = self.metrics.get_current_statistics()
        
        elapsed_time = int(time.time() - self.start_time)
        
        # Calculate episodes per second
        current_eps, average_eps = self._calculate_episodes_per_second()
        
        # Calculate progress and estimated remaining time
        if self.max_episodes:
            # Use episode-based progress (more accurate for training with episode limits)
            progress = (self.episode_count / self.max_episodes) * 100
            if average_eps > 0 and self.episode_count > 0:
                remaining_episodes = self.max_episodes - self.episode_count
                remaining_time = int(remaining_episodes / average_eps)
            else:
                remaining_time = 0
        else:
            # Use step-based progress (with improved stability)
            progress = (self.step_count * self._num_envs() / self.total_timesteps) * 100
            if progress > 5.0 and elapsed_time > 10:  # Only estimate after 5% progress and 10 seconds
                estimated_total_time = elapsed_time / (progress / 100)
                remaining_time = max(0, int(estimated_total_time - elapsed_time))
            else:
                remaining_time = 0
        
        # Ensure progress doesn't exceed 100%
        progress = min(100.0, progress)
        
        # Update progress and timing information
        current_stats.update({
            # Consumers use this to distinguish a completed episode from the
            # periodic, in-progress updates emitted below.  Without it the UI
            # can overwrite a completed reward with a partial episode reward.
            "is_episode_complete": True,
            "progress_percentage": float(progress),
            "elapsed_time_seconds": elapsed_time,
            "estimated_time_remaining_seconds": remaining_time,
            "episodes_per_second_current": float(current_eps),
            "episodes_per_second_average": float(average_eps),
            "last_episode_duration_seconds": float(self.last_episode_duration)
        })

        # Calculate success rate if threshold is provided
        if self.success_threshold is not None:
            current_stats["success_rate"] = self.metrics._calculate_success_rate(self.success_threshold) * 100
        
        message = create_training_update(
            session_id=self.session_id,
            enhanced_data=current_stats
        )
        
        try:
            self.websocket_handler(message)
        except Exception as e:
            logger.error(f"Error sending enhanced episode update for session {self.session_id}: {e}")
    
    def _send_step_update(self):
        """Send enhanced periodic step update."""
        # Get current comprehensive statistics
        current_stats = self.metrics.get_current_statistics()
        
        elapsed_time = int(time.time() - self.start_time)
        
        # Calculate episodes per second
        current_eps, average_eps = self._calculate_episodes_per_second()
        
        # Calculate progress and estimated remaining time
        if self.max_episodes:
            # Use episode-based progress (more accurate for training with episode limits)
            progress = (self.episode_count / self.max_episodes) * 100
            if average_eps > 0 and self.episode_count > 0:
                remaining_episodes = self.max_episodes - self.episode_count
                remaining_time = int(remaining_episodes / average_eps)
            else:
                remaining_time = 0
        else:
            # Use step-based progress (with improved stability)
            progress = (self.step_count * self._num_envs() / self.total_timesteps) * 100
            if progress > 5.0 and elapsed_time > 10:  # Only estimate after 5% progress and 10 seconds
                estimated_total_time = elapsed_time / (progress / 100)
                remaining_time = max(0, int(estimated_total_time - elapsed_time))
            else:
                remaining_time = 0
        
        # Ensure progress doesn't exceed 100%
        progress = min(100.0, progress)
        
        # Update progress and timing information
        current_stats.update({
            "is_episode_complete": False,
            "progress_percentage": float(progress),
            "elapsed_time_seconds": elapsed_time,
            "estimated_time_remaining_seconds": remaining_time,
            "current_reward": self.current_episode_reward,  # Current episode reward in progress
            "episodes_per_second_current": float(current_eps),
            "episodes_per_second_average": float(average_eps),
            "last_episode_duration_seconds": float(self.last_episode_duration)
        })

        # Calculate success rate if threshold is provided
        if self.success_threshold is not None:
            current_stats["success_rate"] = self.metrics._calculate_success_rate(self.success_threshold) * 100
        
        message = create_training_update(
            session_id=self.session_id,
            enhanced_data=current_stats
        )
        
        try:
            self.websocket_handler(message)
        except Exception as e:
            logger.error(f"Error sending enhanced step update for session {self.session_id}: {e}")
    
    def _get_metrics(self) -> Dict[str, Any]:
        """Get current training metrics (legacy compatibility)."""
        return self.metrics.get_current_statistics()
    
    def get_comprehensive_metrics(self) -> ComprehensiveTrainingMetrics:
        """Get the comprehensive metrics object."""
        return self.metrics

class AlgorithmManager:
    """Manages RL algorithms and training processes."""
    
    def __init__(self, model_save_path: str = "./models"):
        self.model_save_path = model_save_path
        self.active_models: Dict[str, BaseAlgorithm] = {}
        self.model_configs: Dict[str, Dict[str, Any]] = {}
        self.session_training_data: Dict[str, SessionTrainingData] = {}
        self._session_metrics: Dict[str, ComprehensiveTrainingMetrics] = {}  # Store comprehensive metrics
        self._session_callbacks: Dict[str, WebSocketCallback] = {}  # Store callbacks for trajectory access
        self.algorithm_classes = {
            "DQN": DQN,
            "PPO": PPO,
            "A2C": A2C,
            "SAC": SAC,
            "TD3": TD3,
            "DDPG": DDPG
        }

        # Ensure model directory exists
        os.makedirs(model_save_path, exist_ok=True)
    
    def get_available_algorithms(self) -> List[Dict[str, Any]]:
        """Get list of available algorithms with metadata using dynamic configuration."""
        try:
            config_manager = get_config_manager()
            algorithms = config_manager.list_algorithms()
            
            # Convert to format expected by existing code
            result = []
            for algo_config in algorithms:
                algo_entry = {
                    "id": algo_config.get('id'),
                    "name": algo_config.get('name'),
                    "description": algo_config.get('description'),
                    "action_space_type": algo_config.get('action_space_type'),
                    "category": algo_config.get('category'),
                    "tags": algo_config.get('tags', []),
                    "hyperparameters": algo_config.get('hyperparameters', {}),
                    "config": algo_config  # Include full config for detailed access
                }
                result.append(algo_entry)
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to get algorithms from dynamic config: {e}")
            # Fallback to hardcoded configurations
            logger.info("Falling back to hardcoded algorithm configurations")
            return self._get_fallback_algorithms()
    
    def _get_fallback_algorithms(self) -> List[Dict[str, Any]]:
        """Fallback method using hardcoded configurations."""
        algorithms = []
        
        for algo_name, config in ALGORITHM_CONFIGS.items():
            algorithms.append({
                "id": algo_name,
                "name": algo_name,
                "description": config["description"],
                "action_space_type": config["action_space_type"],
                "hyperparameters": {
                    key: value for key, value in config.items()
                    if key not in ["description", "action_space_type"]
                }
            })
        
        return algorithms
    
    def create_algorithm(self, session_id: str, algorithm_name: str, 
                        environment: gym.Env, vec_env=None, device: Optional[str] = None,
                        **hyperparameters) -> BaseAlgorithm:
        """Create and configure an algorithm instance.

        ``vec_env``: optional pre-built VecEnv (parallel training, see training/compute.py). When
        omitted, ``environment`` is wrapped in a single-env DummyVecEnv (legacy behaviour).
        ``device``: optional torch device; omitted keeps SB3's default ("auto").
        """
        if algorithm_name not in self.algorithm_classes:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")
        
        # Validate hyperparameters
        validated_params = validate_hyperparameters(algorithm_name, hyperparameters)
        
        # Check action space compatibility
        self._validate_action_space_compatibility(algorithm_name, environment.action_space)
        
        # Create vectorized environment
        if vec_env is None:
            vec_env = DummyVecEnv([lambda: environment])
        else:
            # Keep the per-update rollout size constant so timestep budgets keep their meaning.
            from training.compute import scaled_rollout_params
            overrides = scaled_rollout_params(algorithm_name, vec_env.num_envs, hyperparameters,
                                              default_n_steps=int(validated_params.get("n_steps") or 2048))
            if overrides:
                logger.info(f"Scaling rollout for {vec_env.num_envs} envs: {overrides}")
                validated_params.update(overrides)
        if device:
            validated_params["device"] = device
        
        try:
            # Get algorithm class
            algo_class = self.algorithm_classes[algorithm_name]
            
            # Create algorithm instance
            model = algo_class(
                env=vec_env,
                **validated_params
            )
            
            # Store active model
            self.active_models[session_id] = model
            
            logger.info(f"Created {algorithm_name} model for session {session_id}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to create {algorithm_name} model: {e}")
            raise
    
    def _validate_action_space_compatibility(self, algorithm_name: str, action_space: gym.Space):
        """Validate that algorithm is compatible with action space."""
        algo_config = ALGORITHM_CONFIGS[algorithm_name]
        action_space_type = algo_config["action_space_type"]

        if action_space_type == "discrete" and not isinstance(action_space, gym.spaces.Discrete):
            raise ValueError(f"{algorithm_name} only supports discrete action spaces")
        elif action_space_type == "continuous" and not isinstance(action_space, gym.spaces.Box):
            raise ValueError(f"{algorithm_name} only supports continuous action spaces")
        # "both" type algorithms support any action space

    def _determine_episode_outcome(self, env_name: str, terminated: bool, truncated: bool,
                                   info: dict, episode_reward: float) -> tuple[str, str]:
        """Determine episode outcome based on environment-specific success criteria.

        Args:
            env_name: Environment specification ID (e.g., 'CartPole-v1')
            terminated: Whether episode reached terminal state
            truncated: Whether episode was truncated (time/step limit)
            info: Info dict from final step (may contain 'is_success' or other indicators)
            episode_reward: Total reward for the episode

        Returns:
            tuple: (outcome, outcome_reason) where outcome is "SUCCESS" or "FAILED"
        """
        # 1. Check for explicit success indicator in info dict (many Gymnasium envs provide this)
        if 'is_success' in info:
            if info['is_success']:
                return "SUCCESS", f"Agent achieved the goal with a reward of {episode_reward:.2f}."
            else:
                return "FAILED", f"Agent did not achieve the goal. Final reward: {episode_reward:.2f}."

        # 2. Environment-specific success criteria
        env_name_lower = env_name.lower()

        # CartPole: Success if truncated (stayed balanced until time limit)
        if 'cartpole' in env_name_lower:
            if truncated:
                return "SUCCESS", f"Pole remained balanced for the full episode (reward: {episode_reward:.2f})."
            else:
                return "FAILED", "Pole fell over before completing the episode."

        # MountainCar: Success if terminated (reached flag at position >= 0.5)
        elif 'mountaincar' in env_name_lower:
            if terminated and not truncated:
                return "SUCCESS", f"Car reached the goal flag (reward: {episode_reward:.2f})."
            elif truncated:
                return "FAILED", "Car did not reach the goal within the time limit."
            else:
                return "FAILED", "Episode ended before reaching the goal."

        # Acrobot: Success if terminated (swung up to target height)
        elif 'acrobot' in env_name_lower:
            if terminated and not truncated:
                return "SUCCESS", f"Acrobot reached the target height (reward: {episode_reward:.2f})."
            elif truncated:
                return "FAILED", "Acrobot did not reach target height within time limit."
            else:
                return "FAILED", "Episode ended before reaching target height."

        # Pendulum: No natural success condition - use reward threshold
        elif 'pendulum' in env_name_lower:
            # Pendulum best possible reward is 0 (upright), worst is around -1600
            if episode_reward > -200:  # Reasonable threshold for "good" performance
                return "SUCCESS", f"Pendulum maintained good control (reward: {episode_reward:.2f})."
            else:
                return "FAILED", f"Pendulum control was poor (reward: {episode_reward:.2f})."

        # LunarLander: Success if landed safely (reward > 200 is good landing)
        elif 'lunarlander' in env_name_lower:
            if episode_reward >= 200:
                return "SUCCESS", f"Lander successfully landed (reward: {episode_reward:.2f})."
            elif terminated and episode_reward > 0:
                return "SUCCESS", f"Lander landed, but not perfectly (reward: {episode_reward:.2f})."
            else:
                return "FAILED", f"Lander crashed or failed to land (reward: {episode_reward:.2f})."

        # BipedalWalker: Success if reached far distance (reward > 300)
        elif 'bipedalwalker' in env_name_lower:
            if episode_reward >= 300:
                return "SUCCESS", f"Walker successfully traversed the terrain (reward: {episode_reward:.2f})."
            else:
                return "FAILED", f"Walker fell or made insufficient progress (reward: {episode_reward:.2f})."

        # Taxi: Success if passenger delivered (info usually has this)
        elif 'taxi' in env_name_lower:
            if terminated and episode_reward > -100:  # Successful delivery gives positive reward
                return "SUCCESS", f"Passenger successfully delivered (reward: {episode_reward:.2f})."
            else:
                return "FAILED", f"Failed to deliver passenger efficiently (reward: {episode_reward:.2f})."

        # FrozenLake: Success if reached goal
        elif 'frozenlake' in env_name_lower:
            if terminated and episode_reward > 0:  # Reward of 1.0 for reaching goal
                return "SUCCESS", f"Reached the goal (reward: {episode_reward:.2f})."
            else:
                return "FAILED", "Fell into a hole or did not reach the goal."

        # MuJoCo environments: Use reward thresholds and termination status
        elif any(mujoco_env in env_name_lower for mujoco_env in
                 ['ant', 'halfcheetah', 'hopper', 'walker2d', 'swimmer', 'humanoid']):
            # Most MuJoCo envs: truncated = success (survived episode), terminated = fell/failed
            if truncated:
                return "SUCCESS", f"Agent completed the episode successfully (reward: {episode_reward:.2f})."
            elif terminated:
                return "FAILED", f"Agent fell or violated constraints (reward: {episode_reward:.2f})."
            else:
                return "FAILED", f"Episode ended unexpectedly (reward: {episode_reward:.2f})."

        # 3. Generic fallback logic
        # If truncated (time limit) and reasonable positive reward, consider success
        elif truncated and episode_reward > 0:
            return "SUCCESS", f"Episode completed with positive reward: {episode_reward:.2f}."
        # If terminated early without truncation, usually means failure
        elif terminated and not truncated:
            return "FAILED", f"Episode terminated early (reward: {episode_reward:.2f})."
        # If truncated with negative reward, likely failed objective
        elif truncated and episode_reward < 0:
            return "FAILED", f"Episode reached time limit without success (reward: {episode_reward:.2f})."
        # Default fallback
        else:
            return "FAILED", f"Episode ended with uncertain outcome (reward: {episode_reward:.2f})."
    
    def train_algorithm(self, session_id: str, total_timesteps: int, 
                       websocket_handler: Callable, update_frequency: int = 10,
                       max_episodes: int = None, pause_event: threading.Event = None,
                       stop_event: threading.Event = None, success_threshold: float = None,
                       run_id: str = None, environment_id: str = None) -> Dict[str, Any]:
        """Train an algorithm with enhanced WebSocket progress updates."""
        logger.info(f"[train_algorithm] Entry: session_id={session_id}, total_timesteps={total_timesteps}, max_episodes={max_episodes}, success_threshold={success_threshold}")
        if session_id not in self.active_models:
            logger.error(f"[train_algorithm] No model found for session {session_id}")
            raise ValueError(f"No model found for session {session_id}")
        
        model = self.active_models[session_id]
        algorithm_name = type(model).__name__
        
        # If max_episodes is specified and no specific timesteps given, set a high timestep limit
        if max_episodes and total_timesteps == 20000:  # Default timesteps
            total_timesteps = 1000000  # High limit, will be stopped by episode count
            
        # Create enhanced callback for WebSocket updates
        callback = WebSocketCallback(
            websocket_handler=websocket_handler,
            session_id=session_id,
            total_timesteps=total_timesteps,
            update_frequency=update_frequency,
            max_episodes=max_episodes,
            pause_event=pause_event,
            stop_event=stop_event,
            algorithm_name=algorithm_name,
            success_threshold=success_threshold, run_id=run_id, environment_id=environment_id
        )
        self._session_callbacks[session_id] = callback
        
        try:
            logger.info(f"[train_algorithm] Starting model.learn for session {session_id} with algorithm {algorithm_name}")
            model.learn(
                total_timesteps=total_timesteps,
                callback=callback,
                reset_num_timesteps=False
            )
            logger.info(f"[train_algorithm] model.learn finished for session {session_id}")
            
            # Get comprehensive metrics for storage
            comprehensive_metrics = callback.get_comprehensive_metrics()

            # Store comprehensive metrics for export
            self._session_metrics[session_id] = comprehensive_metrics

            # Store callback for trajectory access
            self._session_callbacks[session_id] = callback
            
            # Convert comprehensive metrics to legacy episode data format
            # Ensure all numpy types are converted to Python native types
            episode_data_list = []
            for ep_data in comprehensive_metrics.episode_data:
                episode_data_list.append(EpisodeData(
                    episode=int(ep_data.episode),
                    reward=float(ep_data.reward),
                    length=int(ep_data.length),
                    timestamp=float(ep_data.timestamp)
                ))
            
            # Store training data for later demo use
            # Ensure all numpy types are converted to Python native types
            session_data = SessionTrainingData(
                session_id=session_id,
                episode_data=episode_data_list,
                best_episode=int(comprehensive_metrics.best_episode),
                best_reward=float(comprehensive_metrics.best_reward),
                total_episodes=int(len(comprehensive_metrics.episode_data)),
                average_reward=float(comprehensive_metrics.episode_rewards.mean())
            )
            
            self.session_training_data[session_id] = session_data
            comprehensive_metrics.end_time = time.time()
            logger.info(f"Stored enhanced training data for session {session_id}: {len(episode_data_list)} episodes")
            
            # Return enhanced metrics
            # Ensure all numpy types are converted to Python native types
            return {
                "episodes_completed": int(len(comprehensive_metrics.episode_data)),
                "total_steps": int(comprehensive_metrics.current_step),
                "final_reward": float(comprehensive_metrics.episode_data[-1].reward) if comprehensive_metrics.episode_data else 0.0,
                "average_reward": float(comprehensive_metrics.episode_rewards.mean()),
                "best_reward": float(comprehensive_metrics.best_reward),
                "best_episode": int(comprehensive_metrics.best_episode),
                "comprehensive_metrics": comprehensive_metrics.get_aggregated_metrics(),
                "episode_terms": list(callback.episode_term_history)
            }
            
        except Exception as e:
            logger.error(f"[train_algorithm] Training failed for session {session_id}: {e}")
            raise
    
    def save_model(self, session_id: str, model_name: str) -> str:
        """Save a trained model to disk."""
        if session_id not in self.active_models:
            raise ValueError(f"No model found for session {session_id}")
        
        model = self.active_models[session_id]
        
        # Create filename
        filename = f"{model_name}_{type(model).__name__}"
        filepath = os.path.join(self.model_save_path, filename)
        
        try:
            # Save model
            model.save(filepath)
            
            # Save metadata
            metadata = {
                "model_name": model_name,
                "algorithm": type(model).__name__,
                "total_timesteps": model.num_timesteps,
                "session_id": session_id
            }
            
            metadata_path = f"{filepath}_metadata.pkl"
            with open(metadata_path, "wb") as f:
                cloudpickle.dump(metadata, f)
            
            logger.info(f"Saved model {model_name} to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Failed to save model {model_name}: {e}")
            raise
    
    def save_model_package(self, session_id: str, model_name: str, training_stats: Dict[str, Any] = None) -> str:
        """Save a complete model package as a ZIP file with weights, config, environment info, and training stats."""
        if session_id not in self.active_models:
            raise ValueError(f"No model found for session {session_id}")
        
        model = self.active_models[session_id]
        
        # Create temporary directory for package files
        with tempfile.TemporaryDirectory() as temp_dir:
            # 1. Save model weights
            model_weights_path = os.path.join(temp_dir, "model_weights")
            model.save(model_weights_path)
            
            # 2. Create config.json with hyperparameters
            config_data = {
                "algorithm": type(model).__name__,
                "hyperparameters": self._get_model_hyperparameters(model),
                "total_timesteps": getattr(model, 'num_timesteps', 0),
                "created_at": datetime.now().isoformat(),
                "session_id": session_id,
                "model_name": model_name
            }
            
            config_path = os.path.join(temp_dir, "config.json")
            with open(config_path, "w") as f:
                json.dump(config_data, f, indent=2)
            
            # 3. Create environment_info.json
            env_info = {
                "environment_name": getattr(model.env, 'spec', {}).id if hasattr(model.env, 'spec') else "Unknown",
                "observation_space": str(model.env.observation_space),
                "action_space": str(model.env.action_space),
                "reward_range": getattr(model.env, 'reward_range', None),
                "max_episode_steps": getattr(model.env, '_max_episode_steps', None)
            }
            
            env_info_path = os.path.join(temp_dir, "environment_info.json")
            with open(env_info_path, "w") as f:
                json.dump(env_info, f, indent=2)
            
            # 4. Create training_stats.json using provided training stats
            if training_stats is None:
                training_stats = {}
            
            training_stats_path = os.path.join(temp_dir, "training_stats.json")
            with open(training_stats_path, "w") as f:
                json.dump(training_stats, f, indent=2)
            
            # Create ZIP file
            zip_filename = f"{model_name}_{type(model).__name__}_{session_id[:8]}.zip"
            zip_filepath = os.path.join(self.model_save_path, zip_filename)
            
            with zipfile.ZipFile(zip_filepath, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # Add model weights (this creates multiple files)
                if os.path.exists(model_weights_path):
                    for root, dirs, files in os.walk(model_weights_path):
                        for file in files:
                            file_path = os.path.join(root, file)
                            arcname = os.path.join("model_weights", os.path.relpath(file_path, model_weights_path))
                            zipf.write(file_path, arcname)
                else:
                    # Handle case where model.save() creates a single file
                    if os.path.exists(f"{model_weights_path}.zip"):
                        zipf.write(f"{model_weights_path}.zip", "model_weights.zip")
                    elif os.path.exists(f"{model_weights_path}.pkl"):
                        zipf.write(f"{model_weights_path}.pkl", "model_weights.pkl")
                    else:
                        # Look for any files starting with the model_weights name
                        weight_files = glob.glob(f"{model_weights_path}*")
                        for weight_file in weight_files:
                            arcname = f"model_weights{os.path.splitext(weight_file)[1]}"
                            zipf.write(weight_file, arcname)
                
                # Add other files
                zipf.write(config_path, "config.json")
                zipf.write(env_info_path, "environment_info.json")
                zipf.write(training_stats_path, "training_stats.json")
            
            logger.info(f"Saved model package {model_name} to {zip_filepath}")
            return zip_filepath
    
    def _get_model_hyperparameters(self, model: BaseAlgorithm) -> Dict[str, Any]:
        """Extract hyperparameters from a trained model."""
        hyperparams = {}
        
        # Common hyperparameters
        if hasattr(model, 'learning_rate'):
            hyperparams['learning_rate'] = float(model.learning_rate)
        if hasattr(model, 'gamma'):
            hyperparams['gamma'] = float(model.gamma)
        if hasattr(model, 'batch_size'):
            hyperparams['batch_size'] = int(model.batch_size)
        if hasattr(model, 'buffer_size'):
            hyperparams['buffer_size'] = int(model.buffer_size)
        
        # Algorithm-specific hyperparameters
        algo_name = type(model).__name__
        if algo_name == "DQN":
            if hasattr(model, 'exploration_fraction'):
                hyperparams['exploration_fraction'] = float(model.exploration_fraction)
            if hasattr(model, 'exploration_initial_eps'):
                hyperparams['exploration_initial_eps'] = float(model.exploration_initial_eps)
            if hasattr(model, 'exploration_final_eps'):
                hyperparams['exploration_final_eps'] = float(model.exploration_final_eps)
            if hasattr(model, 'target_update_interval'):
                hyperparams['target_update_interval'] = int(model.target_update_interval)
                
        elif algo_name in ["PPO", "A2C"]:
            if hasattr(model, 'n_steps'):
                hyperparams['n_steps'] = int(model.n_steps)
            if hasattr(model, 'ent_coef'):
                hyperparams['ent_coef'] = float(model.ent_coef)
            if hasattr(model, 'vf_coef'):
                hyperparams['vf_coef'] = float(model.vf_coef)
            if hasattr(model, 'gae_lambda'):
                hyperparams['gae_lambda'] = float(model.gae_lambda)
                
        elif algo_name == "SAC":
            if hasattr(model, 'ent_coef'):
                hyperparams['ent_coef'] = str(model.ent_coef)  # Could be 'auto'
            if hasattr(model, 'tau'):
                hyperparams['tau'] = float(model.tau)
        
        return hyperparams
    
    def load_model_package(self, zip_filepath: str) -> str:
        """Load a complete model package from ZIP file and create new session."""
        try:
            import uuid
            session_id = str(uuid.uuid4())
            
            # Extract ZIP file to temporary directory
            with tempfile.TemporaryDirectory() as temp_dir:
                with zipfile.ZipFile(zip_filepath, 'r') as zipf:
                    zipf.extractall(temp_dir)
                
                # Read configuration files
                config_path = os.path.join(temp_dir, "config.json")
                env_info_path = os.path.join(temp_dir, "environment_info.json")
                training_stats_path = os.path.join(temp_dir, "training_stats.json")
                
                config_data = {}
                env_info = {}
                training_stats = {}
                
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        config_data = json.load(f)
                
                if os.path.exists(env_info_path):
                    with open(env_info_path, 'r') as f:
                        env_info = json.load(f)
                
                if os.path.exists(training_stats_path):
                    with open(training_stats_path, 'r') as f:
                        training_stats = json.load(f)
                
                # Get algorithm and environment info
                algorithm_name = config_data.get("algorithm", "DQN")
                environment_name = env_info.get("environment_name", "CartPole-v1")
                
                # Create environment
                import gymnasium as gym
                try:
                    env = gym.make(environment_name)
                except:
                    # Fallback to CartPole if environment not available
                    env = gym.make("CartPole-v1")
                    environment_name = "CartPole-v1"
                
                # Create vectorized environment
                vec_env = DummyVecEnv([lambda: env])
                
                # Find model weights files
                model_weights_dir = os.path.join(temp_dir, "model_weights")
                model_weights_files = []
                
                if os.path.exists(model_weights_dir):
                    # Look for model files in the model_weights directory
                    for file in os.listdir(model_weights_dir):
                        if file.endswith(('.zip', '.pkl')):
                            model_weights_files.append(os.path.join(model_weights_dir, file))
                else:
                    # Look for model weight files in the root
                    for file in os.listdir(temp_dir):
                        if file.startswith("model_weights") and file.endswith(('.zip', '.pkl')):
                            model_weights_files.append(os.path.join(temp_dir, file))
                
                if not model_weights_files:
                    raise ValueError("No model weights found in package")
                
                # Load the model using the first weights file found
                model_weights_path = model_weights_files[0]
                
                # Get algorithm class
                algorithm_class = self.algorithm_classes.get(algorithm_name)
                if not algorithm_class:
                    raise ValueError(f"Unsupported algorithm: {algorithm_name}")
                
                # Load the model
                model = algorithm_class.load(model_weights_path, env=vec_env)
                
                # Store the loaded model
                self.active_models[session_id] = model
                
                # Store configuration for later retrieval
                self.model_configs[session_id] = {
                    "algorithm": algorithm_name,
                    "environment_name": environment_name,
                    "hyperparameters": config_data.get("hyperparameters", {}),
                    "total_timesteps": config_data.get("total_timesteps", 0),
                    "training_stats": training_stats,
                    "env_info": env_info
                }
                
                logger.info(f"Loaded model package for session {session_id}")
                return session_id
                
        except Exception as e:
            logger.error(f"Failed to load model package: {e}")
            raise
    
    def load_model(self, filepath: str, environment: gym.Env) -> str:
        """Load a model from disk and create new session."""
        try:
            # Generate new session ID
            import uuid
            session_id = str(uuid.uuid4())
            
            # Create vectorized environment
            vec_env = DummyVecEnv([lambda: environment])
            
            # Determine algorithm type from filename or metadata
            metadata_path = f"{filepath}_metadata.pkl"
            if os.path.exists(metadata_path):
                with open(metadata_path, "rb") as f:
                    metadata = cloudpickle.load(f)
                algorithm_name = metadata["algorithm"]
            else:
                # Try to infer from filename
                for algo_name in self.algorithm_classes.keys():
                    if algo_name.lower() in os.path.basename(filepath).lower():
                        algorithm_name = algo_name
                        break
                else:
                    raise ValueError("Cannot determine algorithm type from filename")
            
            # Load model
            algo_class = self.algorithm_classes[algorithm_name]
            model = algo_class.load(filepath, env=vec_env)
            
            # Store loaded model
            self.active_models[session_id] = model
            
            logger.info(f"Loaded model {filepath} as session {session_id}")
            return session_id
            
        except Exception as e:
            logger.error(f"Failed to load model {filepath}: {e}")
            raise
    
    def get_model(self, session_id: str) -> Optional[BaseAlgorithm]:
        """Get model for a session."""
        return self.active_models.get(session_id)

    def get_callback(self, session_id: str) -> Optional[WebSocketCallback]:
        """Get training callback for a session (for trajectory access)."""
        return self._session_callbacks.get(session_id)

    def delete_model(self, session_id: str):
        """Delete model from memory."""
        if session_id in self.active_models:
            del self.active_models[session_id]
            logger.info(f"Deleted model for session {session_id}")
        if session_id in self._session_callbacks:
            del self._session_callbacks[session_id]
            logger.info(f"Deleted callback for session {session_id}")
    
    def predict_action(self, session_id: str, observation: np.ndarray, 
                      deterministic: bool = True) -> np.ndarray:
        """Predict action using trained model."""
        if session_id not in self.active_models:
            raise ValueError(f"No model found for session {session_id}")
        
        model = self.active_models[session_id]
        action, _ = model.predict(observation, deterministic=deterministic)
        return action
    
    def get_model_info(self, session_id: str) -> Dict[str, Any]:
        """Get information about a model."""
        if session_id not in self.active_models:
            raise ValueError(f"No model found for session {session_id}")
        
        model = self.active_models[session_id]
        
        return {
            "algorithm": type(model).__name__,
            "total_timesteps": model.num_timesteps,
            "policy": str(model.policy),
            "action_space": str(model.action_space),
            "observation_space": str(model.observation_space),
            "device": str(model.device)
        }
    
    def list_saved_models(self) -> List[Dict[str, Any]]:
        """List all saved models in the models directory."""
        models = []
        
        try:
            for filename in os.listdir(self.model_save_path):
                if filename.endswith(".zip"):
                    filepath = os.path.join(self.model_save_path, filename)
                    metadata_path = f"{filepath[:-4]}_metadata.pkl"
                    
                    model_info = {
                        "filename": filename,
                        "filepath": filepath,
                        "size_mb": round(os.path.getsize(filepath) / 1024 / 1024, 2)
                    }
                    
                    # Load metadata if available
                    if os.path.exists(metadata_path):
                        try:
                            with open(metadata_path, "rb") as f:
                                metadata = cloudpickle.load(f)
                            model_info.update(metadata)
                        except Exception as e:
                            logger.warning(f"Failed to load metadata for {filename}: {e}")
                    
                    models.append(model_info)
        
        except Exception as e:
            logger.error(f"Failed to list saved models: {e}")
        
        return models
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get statistics about active sessions."""
        return {
            "active_sessions": len(self.active_models),
            "algorithms_in_use": {
                session_id: type(model).__name__
                for session_id, model in self.active_models.items()
            },
            "total_available_algorithms": len(self.algorithm_classes)
        }
    
    def export_session_data(self, session_id: str, algorithm: str, environment: str,
                           hyperparameters: Dict[str, Any]) -> Dict[str, Any]:
        """Export comprehensive training data for a session."""
        # Get comprehensive metrics if available
        if hasattr(self, '_session_metrics') and session_id in self._session_metrics:
            comprehensive_metrics = self._session_metrics[session_id]
            return comprehensive_metrics.export_training_data(
                session_id=session_id,
                algorithm=algorithm,
                environment=environment,
                hyperparameters=hyperparameters
            )
        
        # Fallback to basic session data
        session_data = self.session_training_data.get(session_id)
        if session_data:
            return {
                "metadata": {
                    "session_id": session_id,
                    "algorithm": algorithm,
                    "environment": environment,
                    "total_episodes": session_data.total_episodes,
                    "hyperparameters": hyperparameters,
                    "export_timestamp": datetime.utcnow().isoformat()
                },
                "episode_data": [
                    {
                        "episode": ep.episode,
                        "reward": ep.reward,
                        "length": ep.length,
                        "timestamp": ep.timestamp
                    }
                    for ep in session_data.episode_data
                ],
                "final_statistics": {
                    "best_reward": session_data.best_reward,
                    "average_reward": session_data.average_reward,
                    "total_episodes": session_data.total_episodes,
                    "best_episode": session_data.best_episode
                }
            }

        # If no data found anywhere, raise error
        raise ValueError(f"No training data found for session {session_id}")
    
    def run_demo(self, session_id: str, environment_wrapper,
                websocket_handler: Callable, episodes: int = 10,
                fps: float = 20.0, episode_selection: Union[str, int] = 'latest',
                stop_event: threading.Event = None,
                pause_event: threading.Event = None,
                speed_settings: Dict[str, float] = None,
                run_id: str = None, realtime: bool = True) -> Dict[str, Any]:
        """Run a demo of the trained agent with episode selection support."""
        import time

        run_id = run_id or uuid.uuid4().hex

        if session_id not in self.active_models:
            raise ValueError(f"No model found for session {session_id}")

        model = self.active_models[session_id]
        video_path = None

        # Get training data for episode selection
        session_data = self.session_training_data.get(session_id)
        selected_episode_info = None

        if session_data and episode_selection not in ['random', 'demo']:
            if episode_selection == 'best':
                selected_episode_info = session_data.get_best_episode_data()
                episodes = 1  # Only run one episode for best episode
            elif episode_selection == 'latest':
                selected_episode_info = session_data.get_latest_episode_data()
                episodes = 1  # Only run one episode for latest episode
            elif isinstance(episode_selection, int):
                # Find specific episode
                for ep_data in session_data.episode_data:
                    if ep_data.episode == episode_selection:
                        selected_episode_info = ep_data
                        break
                episodes = 1  # Only run one episode for specific episode
        elif episode_selection == 'demo':
            # For uploaded models or general demo, run a single demonstration episode
            episodes = 1
            logger.info(f"Running demo episode for uploaded/loaded model in session {session_id}")        # Safety check for macOS background thread issues
        is_main_thread = threading.current_thread() is threading.main_thread()
        is_macos = platform.system() == 'Darwin'
        
        if is_macos and not is_main_thread:
            logger.warning(f"Running demo on macOS worker; rendering is isolated on a subprocess main thread")
        
        # Create render-enabled environment when safe to do so
        try:
            if hasattr(environment_wrapper, 'create_render_environment'):
                render_env = environment_wrapper.create_render_environment()
                logger.info(f"Created render environment for demo session {session_id}")
            else:
                render_env = environment_wrapper.env
                logger.info(f"Using regular environment for demo session {session_id}")
        except Exception as e:
            logger.warning(f"Could not create render environment, using regular env: {e}")
            render_env = environment_wrapper.env

        # Create subprocess renderer if needed (for MuJoCo on macOS background thread)
        subprocess_renderer = None
        try:
            subprocess_renderer = create_subprocess_renderer_if_needed(render_env, session_id)
            if subprocess_renderer:
                subprocess_renderer.start()
                logger.info(f"Started subprocess renderer for session {session_id}")
        except Exception as e:
            logger.warning(f"Could not create subprocess renderer, falling back to regular rendering: {e}")
            subprocess_renderer = None

        # Wrap main demo logic in try-finally for cleanup
        try:
            # Send demo started message with episode selection info
            try:
                start_message = create_demo_started(
                    session_id=session_id,
                    run_id=run_id,
                    run_index=1,
                    total_runs=episodes,
                    selected_episode=episode_selection,
                    source_training_episode=selected_episode_info.episode if selected_episode_info else None,
                    source_training_episode_reward=selected_episode_info.reward if selected_episode_info else None,
                )
                websocket_handler(start_message)
            except Exception as e:
                logger.error(f"Error sending demo start message: {e}")

            frame_interval = 1.0 / fps  # Time between frames for target FPS
            episode_rewards = []
            frames = []

            # Variables to store termination details
            final_info = {}

            # Log the episode selection
            if selected_episode_info:
                logger.info(f"Demo for session {session_id}: Selected episode {selected_episode_info.episode} "
                           f"with reward {selected_episode_info.reward:.2f}")
            else:
                logger.info(f"Demo for session {session_id}: No specific episode data, running {episodes} episodes")

            for demo_iteration in range(episodes):
                # Use the actual episode number from training data if available
                if selected_episode_info:
                    display_episode = selected_episode_info.episode
                else:
                    display_episode = demo_iteration + 1

                # Reset environment (use subprocess renderer if available)
                if subprocess_renderer:
                    obs, _ = subprocess_renderer.reset()
                else:
                    obs, _ = render_env.reset()
                episode_reward = 0.0
                step = 0
                done = False
                terminated = False
                truncated = False

                while not done:
                    # Check for stop signal
                    if stop_event and stop_event.is_set():
                        logger.info(f"Demo stop signal received for session {session_id}")
                        return {
                            "status": "stopped",
                            "reason": "user_requested",
                            "episodes_completed": demo_iteration,
                            "average_reward": np.mean(episode_rewards) if episode_rewards else 0.0
                        }

                    # Check for pause signal
                    if pause_event and pause_event.is_set():
                        logger.info(f"Demo pause signal received for session {session_id}")
                        while pause_event.is_set():
                            # Check for stop during pause
                            if stop_event and stop_event.is_set():
                                logger.info(f"Demo stop signal received during pause for session {session_id}")
                                return {
                                    "status": "stopped",
                                    "reason": "user_requested_during_pause",
                                    "episodes_completed": demo_iteration,
                                    "average_reward": np.mean(episode_rewards) if episode_rewards else 0.0
                                }
                            time.sleep(0.1)  # Small sleep to avoid busy waiting
                        logger.info(f"Demo resume signal received for session {session_id}")

                    # Get action from trained model
                    action, _ = model.predict(obs, deterministic=True)

                    # Convert action based on action space type
                    if isinstance(render_env.action_space, gym.spaces.Discrete):
                        # Discrete action space - convert to Python int
                        # This is required for environments like Taxi-v3 that use actions as dict keys
                        if isinstance(action, np.ndarray):
                            if action.size == 1:
                                action = int(action.item())
                            else:
                                action = int(action.flatten()[0])
                        else:
                            action = int(action)
                    elif isinstance(render_env.action_space, gym.spaces.Box):
                        # Continuous action space - keep as numpy array but ensure proper shape
                        if not isinstance(action, np.ndarray):
                            action = np.array(action)
                        # Flatten to 1D array for continuous action spaces
                        action = action.flatten()
                    else:
                        # Other action space types - try to handle gracefully
                        if isinstance(action, np.ndarray):
                            if action.size == 1:
                                action = int(action.item())
                            else:
                                # Keep as array for multi-dimensional spaces
                                action = action.flatten()
                        else:
                            action = int(action)

                    # Take step in environment (use subprocess renderer if available)
                    if subprocess_renderer:
                        obs, reward, terminated, truncated, info = subprocess_renderer.step(action)
                    else:
                        obs, reward, terminated, truncated, info = render_env.step(action)
                    done = terminated or truncated

                    # Convert numpy types to Python native types to avoid hashing errors
                    reward = float(reward) if hasattr(reward, 'item') else float(reward)
                    episode_reward += reward
                    step += 1

                    # Render frame from environment with timeout protection
                    frame_data = None
                    frame = None

                    try:
                        # Use subprocess renderer if available (no threading needed - subprocess handles it)
                        if subprocess_renderer:
                            try:
                                frame = subprocess_renderer.render()
                                if frame is not None and isinstance(frame, np.ndarray):
                                    frame_data = encode_image_to_jpeg_base64(frame, quality=80)
                                    logger.debug(f"[RENDER] Frame {step} created successfully (subprocess)")
                                else:
                                    logger.warning(f"[RENDER] Subprocess renderer did not return a valid frame")
                                    frame_data = None
                            except Exception as e:
                                logger.error(f"[RENDER] Subprocess renderer error: {e}")
                                frame_data = None
                        elif hasattr(render_env, 'render'):
                            # Use a timeout to prevent infinite blocking
                            render_result = [None]  # Mutable container to store result
                            render_error = [None]   # Store any errors

                            def render_with_timeout():
                                try:
                                    result = render_env.render()
                                    render_result[0] = result
                                except Exception as e:
                                    logger.error(f"[RENDER] render() raised exception: {e}")
                                    render_error[0] = e

                            # Start render in a separate thread with timeout
                            render_thread = threading.Thread(target=render_with_timeout, name=f"render-{session_id}-{step}")
                            render_thread.daemon = True

                            render_start = time.time()
                            render_thread.start()
                            render_thread.join(timeout=2.0)  # 2 second timeout
                            render_elapsed = time.time() - render_start

                            if render_thread.is_alive():
                                logger.error(f"[RENDER] TIMEOUT after {render_elapsed:.3f}s - render() is blocked!")
                                frame_data = None
                            elif render_error[0]:
                                logger.error(f"[RENDER] Error during render: {render_error[0]}")
                                frame_data = None
                            else:
                                frame = render_result[0]

                                if frame is not None and isinstance(frame, np.ndarray):
                                    # Successfully got frame, encode it
                                    frame_data = encode_image_to_jpeg_base64(frame, quality=80)
                                    logger.debug(f"[RENDER] Frame {step} created successfully")
                                else:
                                    logger.warning(f"[RENDER] render() did not return a valid numpy array")
                                    frame_data = None
                        else:
                            logger.warning(f"[RENDER] render_env does not have a render() method")

                    except Exception as render_error:
                        logger.error(f"[RENDER] Outer exception during render: {render_error}", exc_info=True)
                        frame_data = None
                    
                    if frame is not None:
                        frames.append(frame)

                    # Send step data with frame
                    try:
                        # Create a simple text-based frame representation
                        step_info = {
                            "episode": display_episode,
                            "step": step,
                            "action": str(action),
                            "reward": float(reward),
                            "total_reward": float(episode_reward),
                            "done": done,
                            "observation_shape": str(obs.shape) if hasattr(obs, 'shape') else str(type(obs)),
                            "platform_info": f"macOS_background_thread" if (is_macos and not is_main_thread) else "safe_thread"
                        }

                        # Log before sending demo frame
                        logger.debug(f"Sending demo_frame for session {session_id} - Episode: {display_episode}, Step: {step}, Action: {action}, Reward: {reward:.4f}")

                        # Cache the frame for timeline seeking
                        frame_cache = get_frame_cache()
                        frame_cache.add_frame(
                            session_id=session_id,
                            step=int(step),
                            frame_data=frame_data,
                            episode=int(display_episode),
                            reward=float(reward),
                            total_reward=float(episode_reward),
                            done=bool(done)
                        )

                        # Send step info as demo frame with actual frame data
                        frame_message = create_demo_frame(
                            session_id=session_id,
                            frame_data=frame_data,  # Now includes actual frame data or generated frame
                            episode=display_episode,
                            step=step,
                            reward=reward,
                            total_reward=episode_reward,
                            done=done,
                            extra_data=step_info,
                            run_id=run_id,
                            run_index=demo_iteration + 1,
                            total_runs=episodes,
                        )

                        websocket_handler(frame_message)

                        # Sleep to maintain target FPS with dynamic speed adjustment.
                        # Clamp the speed to a safe positive minimum so a 0
                        # (or negative/garbage) value stored in demo_speed_settings
                        # can never trigger a ZeroDivisionError / negative-sleep
                        # here even if it slipped past validation.
                        if speed_settings and session_id in speed_settings:
                            try:
                                current_speed = float(speed_settings[session_id])
                            except (TypeError, ValueError):
                                current_speed = 1.0
                            if not (0 < current_speed <= 16):
                                current_speed = 1.0
                            current_interval = frame_interval / current_speed
                        else:
                            current_interval = frame_interval
                        if realtime:
                            time.sleep(current_interval)

                    except Exception as e:
                        logger.warning(f"Could not send demo step info: {e}")
                        # Continue without sending step info if there's an issue

                    # Safety check to prevent infinite loops
                    if step > 10000:
                        logger.warning(f"Episode {display_episode} exceeded 10000 steps, terminating")
                        break

                episode_rewards.append(episode_reward)
                logger.info(f"Demo episode {display_episode}/{episodes} completed with reward: {episode_reward}")
                final_info = info # Capture the last info dict

            # Calculate final statistics and convert numpy types to Python native types
            average_reward = float(np.mean(episode_rewards)) if episode_rewards else 0.0
            best_reward = float(max(episode_rewards)) if episode_rewards else 0.0

            # Save video with H.264 codec
            if frames:
                import imageio
                safe_session = re.sub(r"[^A-Za-z0-9_-]+", "-", str(session_id)).strip("-") or "session"
                safe_run = re.sub(r"[^A-Za-z0-9_-]+", "-", str(run_id)).strip("-") or uuid.uuid4().hex
                os.makedirs(VIDEO_SAVE_PATH, exist_ok=True)
                video_path = os.path.join(VIDEO_SAVE_PATH, f"{safe_session}-{safe_run}.mp4")
                # Use H.264 codec for better compatibility
                try:
                    imageio.mimsave(video_path, frames, fps=int(fps), codec='libx264', quality=8)
                    logger.info(f"Saved demo video to {video_path} (H.264 codec)")
                except Exception as recording_error:
                    logger.warning(f"Could not save rollout recording for {session_id}/{run_id}: {recording_error}")
                    video_path = None

            # Send demo completed message with enhanced statistics
            try:
                # Determine outcome and reason using environment-aware logic
                env_name = render_env.spec.id if hasattr(render_env, 'spec') else 'Unknown'
                outcome, outcome_reason = self._determine_episode_outcome(
                    env_name=env_name,
                    terminated=terminated,
                    truncated=truncated,
                    info=final_info,
                    episode_reward=episode_reward
                )

                # Calculate comparison with training data if available
                training_comparison = {}
                if session_data:
                    training_avg = float(session_data.average_reward)
                    training_best = float(session_data.best_reward)
                    training_comparison = {
                        "training_average_reward": training_avg,
                        "training_best_reward": training_best,
                        "demo_vs_training_avg": float(((average_reward - training_avg) / training_avg * 100) if training_avg != 0 else 0),
                        "demo_vs_training_best": float(((best_reward - training_best) / training_best * 100) if training_best != 0 else 0)
                    }

                completion_message = create_demo_completed(
                    session_id=session_id,
                    run_id=run_id,
                    total_episodes=episodes,
                    average_reward=average_reward,
                    best_reward=best_reward,
                    episode_rewards=[float(r) for r in episode_rewards],  # Convert all to float
                    selected_episode=episode_selection,
                    training_comparison=training_comparison,
                    outcome=outcome,
                    outcome_reason=outcome_reason,
                    video_path=video_path if video_path and os.path.isfile(video_path) else None,
                )
                websocket_handler(completion_message)
            except Exception as e:
                logger.error(f"Error sending demo completion message: {e}")

            return {
                "episodes_completed": len(episode_rewards),
                "episode_rewards": [float(r) for r in episode_rewards],  # Convert all to float
                "average_reward": average_reward,
                "best_reward": best_reward,
                "selected_episode": episode_selection,
                "selected_episode_info": selected_episode_info.__dict__ if selected_episode_info else None,
                "video_path": video_path if video_path and os.path.isfile(video_path) else None
            }
        finally:
            # Cleanup subprocess renderer if it was created
            if subprocess_renderer:
                try:
                    logger.info(f"Cleaning up subprocess renderer for session {session_id}")
                    subprocess_renderer.stop()
                except Exception as e:
                    logger.error(f"Error stopping subprocess renderer: {e}")
