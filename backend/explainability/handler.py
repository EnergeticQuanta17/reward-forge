"""
Explainable AI Handler for RL Playground
Provides action explanations and decision analysis for trained RL agents.
"""

import logging
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import gymnasium as gym
import torch
from training.config_loader import get_environment_config
from utils.action_overlay import draw_action_on_frame

logger = logging.getLogger(__name__)


class ExplainableAIHandler:
    """Handler for generating explanations of RL agent decisions."""

    def __init__(self, rl_manager):
        """Initialize the Explainable AI Handler.

        Args:
            rl_manager: Reference to RLManager instance
        """
        self.rl_manager = rl_manager
        self.cached_episode_data = {}  # session_id -> episode_data with frames
        logger.info("ExplainableAIHandler initialized")

    def get_episode_data(self, session_id: str, episode_selection: str = 'best') -> Optional[Dict[str, Any]]:
        """
        Get episode replay data with observations and actions.

        Args:
            session_id: Training session ID
            episode_selection: Which episode to return ('best', 'latest', 'random', or episode number)

        Returns:
            Dictionary containing episode data with steps, observations, actions, rewards
        """
        try:
            if session_id not in self.rl_manager.active_sessions:
                logger.error(f"Session {session_id} not found")
                return None

            session = self.rl_manager.active_sessions[session_id]

            # Get training data from algorithm manager
            training_data = self.rl_manager.algorithm_manager.session_training_data.get(session_id)
            if not training_data:
                logger.warning(f"No training data found for session {session_id}")
                return None

            # Select episode based on criteria
            episode_data = self._select_episode(training_data, episode_selection)

            if not episode_data:
                logger.warning(f"Could not select episode for session {session_id}")
                return None

            return episode_data

        except Exception as e:
            logger.error(f"Error getting episode data for session {session_id}: {e}")
            return None

    def _select_episode(self, training_data: Dict[str, Any], selection: str) -> Optional[Dict[str, Any]]:
        """Select an episode based on the selection criteria."""
        try:
            episode_rewards = training_data.get('episode_rewards', [])
            episode_lengths = training_data.get('episode_lengths', [])

            if not episode_rewards:
                return None

            # Determine which episode to use
            if selection == 'best':
                episode_idx = np.argmax(episode_rewards)
            elif selection == 'latest':
                episode_idx = len(episode_rewards) - 1
            elif selection == 'random':
                episode_idx = np.random.randint(0, len(episode_rewards))
            else:
                # Assume it's an episode number
                try:
                    episode_idx = int(selection)
                    if episode_idx < 0 or episode_idx >= len(episode_rewards):
                        episode_idx = len(episode_rewards) - 1
                except ValueError:
                    episode_idx = len(episode_rewards) - 1

            # Get episode details
            episode_reward = episode_rewards[episode_idx]
            episode_length = episode_lengths[episode_idx] if episode_idx < len(episode_lengths) else 0

            # Build episode data structure
            # Note: We'll need to replay the episode to get step-by-step data
            return {
                'episode_id': episode_idx,
                'total_reward': float(episode_reward),
                'total_steps': int(episode_length),
                'selection_method': selection,
                'selected_episode_index': episode_idx
            }

        except Exception as e:
            logger.error(f"Error selecting episode: {e}")
            return None

    def replay_episode_with_explanations(self, session_id: str, episode_selection: str = 'best',
                                        max_steps: int = 1000) -> Optional[Dict[str, Any]]:
        """
        Replay a stored episode trajectory with step-by-step explanations AND render frames.

        Args:
            session_id: Training session ID
            episode_selection: Which episode to replay ('best', 'worst', or 'latest')
            max_steps: Maximum number of steps to replay

        Returns:
            Dictionary with episode replay data including observations, actions, explanations, and frames
        """
        try:
            if session_id not in self.rl_manager.active_sessions:
                logger.error(f"Session {session_id} not found")
                return None

            # Get the training callback which contains stored trajectories
            callback = self.rl_manager.algorithm_manager.get_callback(session_id)
            if not callback:
                logger.error(f"No training callback found for session {session_id}")
                return None

            # Get the requested trajectory
            trajectory = None
            if episode_selection == 'best':
                trajectory = callback.best_trajectory
            elif episode_selection == 'worst':
                trajectory = callback.worst_trajectory
            elif episode_selection == 'latest':
                trajectory = callback.latest_trajectory
            elif episode_selection == 'random':
                import random
                available_trajs = [t for t in [callback.best_trajectory, callback.worst_trajectory, callback.latest_trajectory] if t and t.get('steps')]
                trajectory = random.choice(available_trajs) if available_trajs else callback.latest_trajectory
            else:
                try:
                    ep_num = int(episode_selection)
                    trajectory = callback.latest_trajectory or callback.best_trajectory
                except (ValueError, TypeError):
                    logger.error(f"Invalid episode selection: {episode_selection}. Must be 'best', 'worst', 'latest', or 'random'")
                    return None

            if not trajectory or not trajectory.get('steps'):
                # Provide detailed debugging information
                if not trajectory:
                    logger.error(f"No trajectory object found for {episode_selection} episode in session {session_id}")
                else:
                    steps_count = len(trajectory.get('steps', []))
                    trajectory_keys = list(trajectory.keys())
                    logger.error(f"Trajectory found for {episode_selection} episode but contains {steps_count} steps. "
                               f"Trajectory keys: {trajectory_keys}")

                # Try to get information about all available trajectories for debugging
                if callback:
                    logger.info(f"Callback trajectory status for session {session_id}:")
                    for traj_type in ['best', 'worst', 'latest']:
                        traj = getattr(callback, f'{traj_type}_trajectory', None)
                        if traj:
                            steps_count = len(traj.get('steps', []))
                            logger.info(f"  {traj_type}_trajectory: {steps_count} steps, episode_id: {traj.get('episode_id', 'unknown')}")
                        else:
                            logger.info(f"  {traj_type}_trajectory: None")

                return None

            # Get the trained model for generating explanations
            model = self.rl_manager.algorithm_manager.get_model(session_id)
            if not model:
                logger.error(f"No trained model found for session {session_id}")
                return None

            # Get environment to replay and render frames
            env = self.rl_manager.environment_manager.get_environment(session_id)
            if not env:
                logger.warning(f"No environment found for session {session_id}, frames will not be rendered")
            else:
                logger.info(f"Environment found for session {session_id}: {type(env)}")
                logger.info(f"Environment.env type: {type(env.env)}")
                # Check if environment has render_mode set
                if hasattr(env.env, 'render_mode'):
                    logger.info(f"Environment render_mode: {env.env.render_mode}")
                else:
                    logger.warning(f"Environment does not have render_mode attribute")

            # Import required for frame encoding
            from utils.serialization import encode_image_to_jpeg_base64

            # Replay the episode to generate frames
            # We'll use the stored actions to replay
            frames_cache = {}  # step_number -> frame_data

            if env:
                try:
                    logger.info(f"Generating frames for {len(trajectory['steps'][:max_steps])} steps using stored observations")

                    # Use the stored observations to set environment state and render
                    successful_renders = 0
                    failed_renders = 0

                    for i, step_info in enumerate(trajectory['steps'][:max_steps]):
                        step_num = step_info['step']
                        obs = np.array(step_info['observation'])
                        action = step_info['action']

                        # Set the environment to this state and render
                        try:
                            # Reset environment once at the start
                            if i == 0:
                                env.env.reset()

                            # For CartPole and similar classical control environments,
                            # we can set the state directly
                            if hasattr(env.env, 'unwrapped'):
                                unwrapped = env.env.unwrapped
                                # CartPole: state is [x, x_dot, theta, theta_dot]
                                if hasattr(unwrapped, 'state') and len(obs) == 4:
                                    unwrapped.state = obs.copy()
                                    logger.debug(f"Step {step_num}: Set state directly for rendering")

                            # Render frame for this observation
                            frame = env.env.render()
                            if frame is not None and isinstance(frame, np.ndarray):
                                # Draw action overlay on frame
                                try:
                                    env_id = env.env_id if hasattr(env, 'env_id') else 'unknown'
                                    frame = draw_action_on_frame(frame, action, env_id, opacity=0.9)
                                    logger.debug(f"Step {step_num}: Drew action {action} overlay on frame")
                                except Exception as overlay_error:
                                    logger.warning(f"Step {step_num}: Failed to draw action overlay: {overlay_error}")

                                frame_base64 = encode_image_to_jpeg_base64(frame, quality=80)
                                frames_cache[step_num] = frame_base64
                                successful_renders += 1
                                if i % 10 == 0:  # Log every 10 steps to reduce spam
                                    logger.info(f"Step {step_num}: Rendered frame successfully, shape: {frame.shape}")
                            else:
                                logger.warning(f"Step {step_num}: env.render() returned {type(frame)} instead of numpy array")
                                frames_cache[step_num] = None
                                failed_renders += 1
                        except Exception as render_error:
                            logger.warning(f"Could not render frame for step {step_num}: {render_error}")
                            frames_cache[step_num] = None
                            failed_renders += 1

                    logger.info(f"Frame generation complete: {successful_renders} successful, {failed_renders} failed, total cached: {len(frames_cache)}")

                    # If many frames failed, log warning about potential state-setting issue
                    if failed_renders > successful_renders:
                        logger.warning(f"More frames failed than succeeded - environment may not support state setting")
                        logger.warning(f"This environment: {env.env_id} - Only {successful_renders}/{len(trajectory['steps'][:max_steps])} frames generated")

                except Exception as replay_error:
                    logger.error(f"Error generating frames: {replay_error}", exc_info=True)
                    frames_cache = {}
            else:
                logger.warning("No environment available, skipping frame generation")

            # Process stored trajectory and add explanations + frames
            steps_data = []
            cumulative_reward = 0.0

            for step_info in trajectory['steps'][:max_steps]:
                try:
                    obs_array = np.array(step_info['observation'])
                    action = step_info['action']
                    reward = step_info['reward']
                    step_num = step_info['step']
                    cumulative_reward += reward

                    # Generate explanation for this step's action
                    explanation = self.explain_action(session_id, obs_array, action)

                    # Create enhanced step data with frame
                    step_data = {
                        'step': step_num,
                        'observation': self._format_observation(obs_array),
                        'action': int(action) if isinstance(action, (int, np.integer)) else action,
                        'reward': float(reward),
                        'total_reward': cumulative_reward,
                        'done': step_info.get('done', False),
                        'truncated': step_info.get('truncated', False),
                        'explanation': explanation if explanation else {},
                        'frame': frames_cache.get(step_num)  # Add cached frame
                    }

                    steps_data.append(step_data)

                except Exception as step_error:
                    logger.warning(f"Error processing step {step_info.get('step', 'unknown')}: {step_error}")
                    continue

            # Get total number of episodes from latest trajectory
            total_episodes = 1  # Default to 1
            try:
                if callback.latest_trajectory and callback.latest_trajectory.get('episode_id') is not None:
                    # episode_id is typically 0-indexed, so add 1 for total count
                    total_episodes = callback.latest_trajectory['episode_id'] + 1
                elif hasattr(callback, 'episode_count'):
                    total_episodes = callback.episode_count
            except Exception as e:
                logger.warning(f"Could not determine total episodes: {e}. Using default value of 1")

            # Get environment configuration for observation and action space metadata
            session = self.rl_manager.active_sessions[session_id]
            try:
                env_config = get_environment_config(session.environment_id)
                if not env_config:
                    logger.warning(f"Environment config not found for environment_id: {session.environment_id}")
            except Exception as config_error:
                logger.error(f"Error loading environment config for environment_id {session.environment_id}: {config_error}")
                env_config = None

            # Extract observation and action space configs
            observation_space_config = None
            action_space_config = None
            if env_config:
                observation_space_config = env_config.get('observation_space')
                action_space_config = env_config.get('action_space')
                logger.info(f"Loaded environment config for {session.environment_id}")
            else:
                logger.warning(f"Could not load environment config for {session.environment_id}")

            episode_data = {
                'episode_id': trajectory['episode_id'],
                'total_steps': len(steps_data),
                'total_reward': trajectory['total_reward'],
                'total_episodes': total_episodes,
                'steps': steps_data,
                'observation_space': observation_space_config,
                'action_space': action_space_config
            }

            # Cache the episode data for quick frame lookup
            self.cached_episode_data[session_id] = episode_data

            return episode_data

        except Exception as e:
            logger.error(f"Error replaying episode for session {session_id}: {e}")
            return None

    def _get_episode_number(self, session: Any, episode_selection: str) -> int:
        """
        Get the actual episode number based on the selection criteria.

        Args:
            session: Training session
            episode_selection: 'best', 'worst', 'latest', 'random', or a specific episode number

        Returns:
            The actual episode number
        """
        # If episode_selection is already a number, return it
        try:
            return int(episode_selection)
        except (ValueError, TypeError):
            pass

        # Get episode rewards from performance tracker
        if session.performance_tracker and hasattr(session.performance_tracker, 'episode_rewards'):
            episode_rewards = session.performance_tracker.episode_rewards

            if not episode_rewards:
                return 1  # Default to episode 1 if no data

            total_episodes = len(episode_rewards)

            if episode_selection == 'best':
                # Find episode with highest reward
                best_episode_idx = episode_rewards.index(max(episode_rewards))
                return best_episode_idx + 1  # 1-indexed

            elif episode_selection == 'worst':
                # Find episode with lowest reward
                worst_episode_idx = episode_rewards.index(min(episode_rewards))
                return worst_episode_idx + 1  # 1-indexed

            elif episode_selection == 'latest':
                return total_episodes

            elif episode_selection == 'random':
                import random
                return random.randint(1, total_episodes)

        # Default fallback
        return 1

    def explain_action(self, session_id: str, observation: np.ndarray,
                      action: Any = None) -> Dict[str, Any]:
        """
        Generate explanation for why the agent chose a particular action.

        Args:
            session_id: Training session ID
            observation: Current observation from environment
            action: Action taken (if None, will predict action)

        Returns:
            Dictionary containing action explanation with Q-values, confidence, reasoning
        """
        try:
            if session_id not in self.rl_manager.active_sessions:
                logger.error(f"Session {session_id} not found")
                return {}

            session = self.rl_manager.active_sessions[session_id]
            algorithm = session.algorithm_name

            # Get the trained model
            model = self.rl_manager.algorithm_manager.get_model(session_id)
            if not model:
                logger.error(f"No trained model found for session {session_id}")
                return {}

            # Predict action if not provided
            if action is None:
                action, _ = model.predict(observation, deterministic=True)

            # Generate explanation based on algorithm type
            if algorithm in ['DQN', 'DDQN']:
                return self._explain_dqn_action(model, observation, action, session_id)
            elif algorithm in ['PPO', 'A2C']:
                return self._explain_policy_gradient_action(model, observation, action, session_id)
            elif algorithm == 'SAC':
                return self._explain_sac_action(model, observation, action, session_id)
            else:
                # Generic explanation
                return self._explain_generic_action(model, observation, action, session_id)

        except Exception as e:
            logger.error(f"Error explaining action for session {session_id}: {e}")
            return {}

    def _explain_dqn_action(self, model, observation: np.ndarray, action: Any, session_id: str) -> Dict[str, Any]:
        """Generate explanation for DQN-based algorithms."""
        try:
            # Get Q-values for all actions
            q_values = model.q_net(model.policy.obs_to_tensor(observation)[0])
            q_values_np = q_values.detach().cpu().numpy().flatten()

            # Get action names (for discrete actions)
            action_names = self._get_action_names(len(q_values_np), session_id)

            # Rank actions by Q-value
            ranked_indices = np.argsort(q_values_np)[::-1]

            # Build top 3 actions
            top_3_actions = []
            total_q = np.sum(np.exp(q_values_np))

            for rank, idx in enumerate(ranked_indices[:3], 1):
                q_val = float(q_values_np[idx])
                confidence = float(np.exp(q_val) / total_q) if total_q > 0 else 0.0

                top_3_actions.append({
                    'rank': rank,
                    'action': int(idx),
                    'action_name': action_names.get(int(idx), f'Action {idx}'),
                    'q_value': q_val,
                    'confidence': confidence,
                    'percentage': int(confidence * 100)
                })

            chosen_action_idx = int(action) if isinstance(action, (int, np.integer)) else action
            chosen_q_value = float(q_values_np[chosen_action_idx])

            # Generate reasoning
            reasoning = self._generate_reasoning(observation, chosen_action_idx, action_names, q_values_np)

            return {
                'algorithm': 'DQN',
                'chosen_action': chosen_action_idx,
                'chosen_action_name': action_names.get(chosen_action_idx, f'Action {chosen_action_idx}'),
                'confidence_score': float(top_3_actions[0]['confidence']) if top_3_actions else 0.0,
                'top_3_actions': top_3_actions,
                'reasoning': reasoning,
                'all_values': q_values_np.tolist(),
                'confidence_heatmap': self._generate_confidence_heatmap(observation)
            }

        except Exception as e:
            logger.error(f"Error explaining DQN action: {e}")
            return {}

    def _explain_policy_gradient_action(self, model, observation: np.ndarray, action: Any, session_id: str) -> Dict[str, Any]:
        """Generate explanation for policy gradient algorithms (PPO, A2C)."""
        try:
            # Get action probabilities
            obs_tensor = model.policy.obs_to_tensor(observation)[0]
            distribution = model.policy.get_distribution(obs_tensor)
            action_probs = distribution.distribution.probs.detach().cpu().numpy().flatten()

            # Get action names
            action_names = self._get_action_names(len(action_probs), session_id)

            # Rank actions by probability
            ranked_indices = np.argsort(action_probs)[::-1]

            # Build top 3 actions
            top_3_actions = []
            for rank, idx in enumerate(ranked_indices[:3], 1):
                prob = float(action_probs[idx])

                top_3_actions.append({
                    'rank': rank,
                    'action': int(idx),
                    'action_name': action_names.get(int(idx), f'Action {idx}'),
                    'q_value': prob,  # Using probability as value
                    'confidence': prob,
                    'percentage': int(prob * 100)
                })

            chosen_action_idx = int(action) if isinstance(action, (int, np.integer)) else action

            # Generate reasoning
            reasoning = self._generate_reasoning(observation, chosen_action_idx, action_names, action_probs)

            return {
                'algorithm': 'PPO',
                'chosen_action': chosen_action_idx,
                'chosen_action_name': action_names.get(chosen_action_idx, f'Action {chosen_action_idx}'),
                'confidence_score': float(action_probs[chosen_action_idx]),
                'top_3_actions': top_3_actions,
                'reasoning': reasoning,
                'all_values': action_probs.tolist(),
                'confidence_heatmap': self._generate_confidence_heatmap(observation)
            }

        except Exception as e:
            logger.error(f"Error explaining policy gradient action: {e}")
            return {}

    def _explain_sac_action(self, model, observation: np.ndarray, action: Any, session_id: str) -> Dict[str, Any]:
        """Generate explanation for SAC algorithm."""
        # SAC is for continuous actions, so explanation is different
        return self._explain_generic_action(model, observation, action, session_id)

    def _explain_generic_action(self, model, observation: np.ndarray, action: Any, session_id: str) -> Dict[str, Any]:
        """Generate generic explanation when specific algorithm handler not available."""
        return {
            'algorithm': 'Generic',
            'chosen_action': int(action) if isinstance(action, (int, np.integer)) else action,
            'chosen_action_name': f'Action {action}',
            'confidence_score': 0.8,
            'reasoning': 'Action selected by trained policy based on current observation.',
            'all_values': [],
            'confidence_heatmap': []
        }

    def _format_observation(self, obs: np.ndarray) -> Dict[str, float]:
        """Format observation into a readable dictionary."""
        if isinstance(obs, np.ndarray):
            # For CartPole-like environments
            if len(obs) == 4:
                return {
                    'cart_position': float(obs[0]),
                    'cart_velocity': float(obs[1]),
                    'pole_angle': float(obs[2]),
                    'pole_angular_velocity': float(obs[3])
                }
            else:
                # Generic format
                return {f'obs_{i}': float(val) for i, val in enumerate(obs)}
        return {}

    def _get_action_names(self, num_actions: int, session_id: str = None) -> Dict[int, str]:
        """Get human-readable action names from environment config."""
        # Try to get action names from environment config
        if session_id and session_id in self.rl_manager.active_sessions:
            try:
                session = self.rl_manager.active_sessions[session_id]
                env_config = get_environment_config(session.environment_id)

                if env_config and 'action_space' in env_config:
                    action_space = env_config['action_space']
                    if 'actions' in action_space:
                        # Build action names dict from config
                        action_names = {}
                        for action_def in action_space['actions']:
                            action_id = action_def.get('id')
                            action_name = action_def.get('name', f'Action {action_id}')
                            if action_id is not None:
                                action_names[action_id] = action_name

                        if action_names:
                            logger.info(f"Loaded {len(action_names)} action names from environment config for {session.environment_id}")
                            return action_names
            except Exception as e:
                logger.warning(f"Could not load action names from config: {e}")

        # Fallback to generic action names
        logger.info(f"Using generic action names for {num_actions} actions")
        return {i: f'Action {i}' for i in range(num_actions)}

    def _generate_reasoning(self, observation: np.ndarray, action: int,
                           action_names: Dict[int, str], values: np.ndarray) -> str:
        """Generate human-readable reasoning for action choice."""
        obs_dict = self._format_observation(observation)
        action_name = action_names.get(action, f'Action {action}')

        # Create context-aware reasoning
        reasoning_parts = [
            f"Chose '{action_name}' (action {action})",
            f"with value {values[action]:.3f}."
        ]

        # Add observation context
        if obs_dict:
            obs_str = ", ".join([f"{k}={v:.3f}" for k, v in obs_dict.items()])
            reasoning_parts.append(f"Current state: {obs_str}.")

        # Add comparative reasoning
        best_alternative_idx = np.argsort(values)[::-1][1] if len(values) > 1 else None
        if best_alternative_idx is not None:
            best_alt_name = action_names.get(best_alternative_idx, f'Action {best_alternative_idx}')
            value_diff = values[action] - values[best_alternative_idx]
            reasoning_parts.append(
                f"This action is preferred over '{best_alt_name}' by {value_diff:.3f}."
            )

        return " ".join(reasoning_parts)

    def _generate_confidence_heatmap(self, observation: np.ndarray, size: int = 4) -> List[List[float]]:
        """Generate a confidence heatmap for visualization."""
        # Simple heatmap generation based on observation
        # This is a placeholder - in a real implementation, this would be more sophisticated
        heatmap = []

        # Ensure observation has enough elements for heatmap generation
        if not isinstance(observation, np.ndarray) or len(observation) < 2:
            # Return empty heatmap if observation is invalid
            return [[0.5 for _ in range(size)] for _ in range(size)]

        for i in range(size):
            row = []
            for j in range(size):
                # Generate semi-random confidence values
                value = (np.sin(observation[0] * (i + 1)) + np.cos(observation[1] * (j + 1))) / 2 + 0.5
                value = float(np.clip(value, 0, 1))
                row.append(value)
            heatmap.append(row)
        return heatmap

    def get_step_frame(self, session_id: str, episode_id: int, step: int) -> Optional[Dict[str, Any]]:
        """
        Get a rendered frame for a specific step from cached episode data.

        Args:
            session_id: Training session ID
            episode_id: Episode ID
            step: Step number (1-indexed)

        Returns:
            Dictionary with frame data and step information
        """
        try:
            logger.info(f"get_step_frame called for session={session_id}, episode={episode_id}, step={step}")

            # First try to use cached episode data (much faster)
            if session_id in self.cached_episode_data:
                logger.info(f"Found cached episode data for session {session_id}")
                episode_data = self.cached_episode_data[session_id]
                steps = episode_data.get('steps', [])

                logger.info(f"Cached episode has {len(steps)} steps")

                # Find the step (convert from 1-indexed to 0-indexed)
                step_index = step - 1
                if step_index < 0 or step_index >= len(steps):
                    logger.warning(f"Step {step} out of range for session {session_id}. Available steps: 1-{len(steps)}")
                    return {
                        'error': True,
                        'message': f'Step {step} is out of range. Available steps: 1-{len(steps)}',
                        'max_steps': len(steps),
                        'requested_step': step
                    }

                step_data = steps[step_index]

                frame_value = step_data.get('frame')
                if frame_value is None:
                    logger.warning(f"Frame for step {step} is None (not generated)")
                else:
                    logger.info(f"Frame for step {step} found, size: {len(frame_value) if frame_value else 0} bytes")

                # Return the cached frame data
                return {
                    'frame': frame_value,
                    'step': step,
                    'episode': episode_id,
                    'reward': step_data.get('reward', 0.0),
                    'total_reward': step_data.get('total_reward', 0.0),
                    'action': step_data.get('action', 0),
                    'done': step_data.get('done', False)
                }

            # Fallback: if no cached data, log warning
            logger.warning(f"No cached episode data found for session {session_id}. Frame not available.")
            return {
                'frame': None,
                'step': step,
                'episode': episode_id,
                'reward': 0.0,
                'total_reward': 0.0,
                'action': 0,
                'done': False,
                'message': 'Frame not available - episode data not cached'
            }

        except Exception as e:
            logger.error(f"Error getting step frame for session {session_id}: {e}")
            return None
