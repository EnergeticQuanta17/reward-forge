"""
Explainable AI Handler for RL Playground
Provides action explanations, feature attributions, pivotal moment detection,
and counterfactual "What-If" interventions for trained RL agents.
"""

import logging
import math
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import gymnasium as gym
import torch
from training.config_loader import get_environment_config
from utils.action_overlay import draw_action_on_frame
from utils.serialization import encode_image_to_jpeg_base64

logger = logging.getLogger(__name__)


class ExplainableAIHandler:
    """Handler for generating explanations of RL agent decisions."""

    def __init__(self, rl_manager):
        """Initialize the Explainable AI Handler."""
        self.rl_manager = rl_manager
        self.cached_episode_data = {}  # session_id -> episode_data with frames
        logger.info("ExplainableAIHandler initialized")

    def get_episode_data(self, session_id: str, episode_selection: str = 'best') -> Optional[Dict[str, Any]]:
        """Get episode replay data with observations and actions."""
        try:
            if session_id not in self.rl_manager.active_sessions:
                logger.error(f"Session {session_id} not found")
                return None

            session = self.rl_manager.active_sessions[session_id]
            training_data = self.rl_manager.algorithm_manager.session_training_data.get(session_id)
            if not training_data:
                logger.warning(f"No training data found for session {session_id}")
                return None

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

            if selection == 'best':
                episode_idx = int(np.argmax(episode_rewards))
            elif selection == 'latest':
                episode_idx = len(episode_rewards) - 1
            elif selection == 'random':
                episode_idx = int(np.random.randint(0, len(episode_rewards)))
            else:
                try:
                    episode_idx = int(selection)
                    if episode_idx < 0 or episode_idx >= len(episode_rewards):
                        episode_idx = len(episode_rewards) - 1
                except ValueError:
                    episode_idx = len(episode_rewards) - 1

            episode_reward = episode_rewards[episode_idx]
            episode_length = episode_lengths[episode_idx] if episode_idx < len(episode_lengths) else 0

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
        """
        try:
            if session_id not in self.rl_manager.active_sessions:
                logger.error(f"Session {session_id} not found in active sessions")
                return None

            callback = self.rl_manager.algorithm_manager.get_training_callback(session_id)
            if not callback:
                logger.error(f"No callback found for session {session_id}")
                return None

            trajectory = None
            if hasattr(callback, 'get_best_trajectory') and episode_selection == 'best':
                trajectory = callback.get_best_trajectory()
            elif hasattr(callback, 'get_worst_trajectory') and episode_selection == 'worst':
                trajectory = callback.get_worst_trajectory()
            elif hasattr(callback, 'get_latest_trajectory') and episode_selection in ['latest', 'current']:
                trajectory = callback.get_latest_trajectory()
            elif hasattr(callback, 'get_episode_trajectory'):
                try:
                    episode_num = int(episode_selection)
                    trajectory = callback.get_episode_trajectory(episode_num)
                except ValueError:
                    pass

            if not trajectory and callback.latest_trajectory:
                trajectory = callback.latest_trajectory

            if not trajectory:
                logger.warning(f"No trajectory found for session {session_id}, selection: {episode_selection}")
                return None

            env = self.rl_manager.environment_manager.get_environment(session_id)
            frames_cache = {}

            if env and hasattr(env, 'env') and env.env:
                try:
                    for i, step_info in enumerate(trajectory['steps'][:max_steps]):
                        step_num = step_info['step']
                        obs = np.array(step_info['observation'])
                        action = step_info['action']

                        try:
                            if i == 0:
                                env.env.reset()

                            if hasattr(env.env, 'unwrapped'):
                                unwrapped = env.env.unwrapped
                                if hasattr(unwrapped, 'state') and len(obs) == 4:
                                    unwrapped.state = obs.copy()

                            frame = env.env.render()
                            if frame is not None and isinstance(frame, np.ndarray):
                                env_id = env.env_id if hasattr(env, 'env_id') else 'unknown'
                                frame = draw_action_on_frame(frame, action, env_id, opacity=0.9)
                                frame_base64 = encode_image_to_jpeg_base64(frame, quality=80)
                                frames_cache[step_num] = frame_base64
                            else:
                                frames_cache[step_num] = None
                        except Exception:
                            frames_cache[step_num] = None
                except Exception as replay_error:
                    logger.error(f"Error generating frames: {replay_error}")
                    frames_cache = {}

            steps_data = []
            cumulative_reward = 0.0

            for step_info in trajectory['steps'][:max_steps]:
                try:
                    obs_array = np.array(step_info['observation'], dtype=np.float32)
                    action = step_info['action']
                    reward = step_info['reward']
                    step_num = step_info['step']
                    cumulative_reward += reward

                    explanation = self.explain_action(session_id, obs_array, action)

                    step_data = {
                        'step': step_num,
                        'observation': self._format_observation(obs_array),
                        'action': int(action) if isinstance(action, (int, np.integer)) else action,
                        'reward': float(reward),
                        'total_reward': cumulative_reward,
                        'done': step_info.get('done', False),
                        'truncated': step_info.get('truncated', False),
                        'explanation': explanation if explanation else {},
                        'frame': frames_cache.get(step_num)
                    }
                    steps_data.append(step_data)
                except Exception as step_error:
                    logger.warning(f"Error processing step {step_info.get('step', 'unknown')}: {step_error}")
                    continue

            total_episodes = 1
            if callback.latest_trajectory and callback.latest_trajectory.get('episode_id') is not None:
                total_episodes = callback.latest_trajectory['episode_id'] + 1

            session = self.rl_manager.active_sessions[session_id]
            env_config = None
            try:
                env_config = get_environment_config(session.environment_id)
            except Exception:
                pass

            observation_space_config = env_config.get('observation_space') if env_config else None
            action_space_config = env_config.get('action_space') if env_config else None

            episode_data = {
                'episode_id': trajectory.get('episode_id', 0),
                'total_steps': len(steps_data),
                'total_reward': float(trajectory.get('total_reward', cumulative_reward)),
                'total_episodes': total_episodes,
                'steps': steps_data,
                'observation_space': observation_space_config,
                'action_space': action_space_config
            }

            self.cached_episode_data[session_id] = episode_data
            return episode_data

        except Exception as e:
            logger.error(f"Error replaying episode for session {session_id}: {e}")
            return None

    def explain_action(self, session_id: str, observation: np.ndarray, action: Any = None) -> Dict[str, Any]:
        """Generate full explanation for why the agent chose a particular action."""
        try:
            if session_id not in self.rl_manager.active_sessions:
                logger.error(f"Session {session_id} not found")
                return {}

            session = self.rl_manager.active_sessions[session_id]
            algorithm = session.algorithm_name

            model = self.rl_manager.algorithm_manager.get_model(session_id)
            if not model:
                return {}

            if action is None:
                action, _ = model.predict(observation, deterministic=True)

            if algorithm in ['DQN', 'DDQN']:
                return self._explain_dqn_action(model, observation, action, session_id)
            elif algorithm in ['PPO', 'A2C']:
                return self._explain_policy_gradient_action(model, observation, action, session_id)
            else:
                return self._explain_generic_action(model, observation, action, session_id)

        except Exception as e:
            logger.error(f"Error explaining action for session {session_id}: {e}")
            return {}

    def _compute_feature_attributions(self, model, observation: np.ndarray, chosen_action: int,
                                      algorithm: str, session_id: str = None) -> List[Dict[str, Any]]:
        """Compute magnitude-weighted finite differences (epsilon 0.01), not SHAP."""
        dim_names = self._get_observation_names(len(observation), session_id)
        attributions = []
        sensitivities = []

        eps = 0.01
        base_obs = np.array(observation, dtype=np.float32)

        try:
            # Finite difference perturbation for attribution
            for i in range(len(base_obs)):
                obs_plus = base_obs.copy()
                obs_minus = base_obs.copy()
                obs_plus[i] += eps
                obs_minus[i] -= eps

                if algorithm in ['DQN', 'DDQN'] and hasattr(model, 'q_net'):
                    t_plus = model.policy.obs_to_tensor(obs_plus)[0]
                    t_minus = model.policy.obs_to_tensor(obs_minus)[0]
                    q_plus = model.q_net(t_plus).detach().cpu().numpy().flatten()
                    q_minus = model.q_net(t_minus).detach().cpu().numpy().flatten()
                    sens = abs(q_plus[chosen_action] - q_minus[chosen_action]) / (2 * eps)
                elif hasattr(model, 'policy') and hasattr(model.policy, 'get_distribution'):
                    t_plus = model.policy.obs_to_tensor(obs_plus)[0]
                    t_minus = model.policy.obs_to_tensor(obs_minus)[0]
                    p_plus = model.policy.get_distribution(t_plus).distribution.probs.detach().cpu().numpy().flatten()
                    p_minus = model.policy.get_distribution(t_minus).distribution.probs.detach().cpu().numpy().flatten()
                    sens = abs(p_plus[chosen_action] - p_minus[chosen_action]) / (2 * eps)
                else:
                    return []

                # Weight sensitivity by feature magnitude
                weighted_sens = float(sens * (abs(base_obs[i]) + 0.05))
                sensitivities.append(weighted_sens)

        except Exception as e:
            logger.debug(f"Feature sensitivity unavailable: {e}")
            return []

        total_sens = sum(sensitivities)
        percentages = [int((s / total_sens) * 100) if total_sens > 0 else 0 for s in sensitivities]

        # Normalize percentages to sum to 100
        diff = 100 - sum(percentages)
        if percentages and total_sens > 0:
            percentages[int(np.argmax(percentages))] += diff

        for idx, (val, pct) in enumerate(zip(base_obs, percentages)):
            name = dim_names.get(idx, f"State Feature {idx}")
            impact = "dominant_driver" if pct >= 40 else "neutral"
            attributions.append({
                "index": idx,
                "name": name,
                "value": round(float(val), 4),
                "importance_pct": pct,
                "impact": impact
            })

        return attributions

    def _detect_pivotal_moment(self, values: np.ndarray, chosen_action: int,
                              confidence: float, attributions: List[Dict[str, Any]]) -> Tuple[bool, str, float]:
        """Detect if the step represents a pivotal or critical decision point."""
        entropy = round(-sum(p * math.log(max(1e-6, p)) for p in values if p > 0), 3) if np.all(values >= 0) and abs(sum(values) - 1.0) < 0.1 else 0.5

        is_pivotal = False
        pivotal_type = "neutral"

        max_attr = max((a["importance_pct"] for a in attributions), default=0)

        if max_attr >= 50:
            is_pivotal = True
            pivotal_type = "critical_recovery"
        elif confidence < 0.60:
            is_pivotal = True
            pivotal_type = "high_uncertainty"
        elif confidence >= 0.90:
            is_pivotal = True
            pivotal_type = "optimal_execution"

        return is_pivotal, pivotal_type, entropy

    def _explain_dqn_action(self, model, observation: np.ndarray, action: Any, session_id: str) -> Dict[str, Any]:
        """Generate explanation for DQN-based algorithms."""
        try:
            q_values = model.q_net(model.policy.obs_to_tensor(observation)[0])
            q_values_np = q_values.detach().cpu().numpy().flatten()
            action_names = self._get_action_names(len(q_values_np), session_id)

            ranked_indices = np.argsort(q_values_np)[::-1]
            top_3_actions = []
            exp_q = np.exp(q_values_np - np.max(q_values_np))
            probs = exp_q / np.sum(exp_q)

            for rank, idx in enumerate(ranked_indices[:3], 1):
                q_val = float(q_values_np[idx])
                confidence = float(probs[idx])
                top_3_actions.append({
                    'rank': rank,
                    'action': int(idx),
                    'action_name': action_names.get(int(idx), f'Action {idx}'),
                    'q_value': round(q_val, 2),
                    'confidence': round(confidence, 3),
                    'percentage': int(confidence * 100)
                })

            chosen_action_idx = int(np.asarray(action).item())
            attributions = self._compute_feature_attributions(model, observation, chosen_action_idx, "DQN", session_id)
            is_pivotal, pivotal_type, entropy = self._detect_pivotal_moment(probs, chosen_action_idx, float(probs[chosen_action_idx]), attributions)
            reasoning = self._generate_reasoning(observation, chosen_action_idx, action_names, q_values_np, attributions)

            return {
                'algorithm': 'DQN',
                'chosen_action': chosen_action_idx,
                'chosen_action_name': action_names.get(chosen_action_idx, f'Action {chosen_action_idx}'),
                'confidence_score': float(probs[chosen_action_idx]),
                'confidence_semantics': 'softmax_q_score_not_calibrated',
                'top_3_actions': top_3_actions,
                'reasoning': reasoning,
                'all_values': [round(float(v), 2) for v in q_values_np.tolist()],
                'confidence_heatmap': [probs.tolist()],
                'feature_attributions': attributions,
                'is_pivotal': is_pivotal,
                'pivotal_type': pivotal_type,
                'entropy': entropy,
            }

        except Exception as e:
            logger.error(f"Error explaining DQN action: {e}")
            return {}

    def _explain_policy_gradient_action(self, model, observation: np.ndarray, action: Any, session_id: str) -> Dict[str, Any]:
        """Generate explanation for policy gradient algorithms (PPO, A2C)."""
        try:
            obs_tensor = model.policy.obs_to_tensor(observation)[0]
            distribution = model.policy.get_distribution(obs_tensor)
            action_probs = distribution.distribution.probs.detach().cpu().numpy().flatten()
            action_names = self._get_action_names(len(action_probs), session_id)

            ranked_indices = np.argsort(action_probs)[::-1]
            top_3_actions = []
            for rank, idx in enumerate(ranked_indices[:3], 1):
                prob = float(action_probs[idx])
                top_3_actions.append({
                    'rank': rank,
                    'action': int(idx),
                    'action_name': action_names.get(int(idx), f'Action {idx}'),
                    'q_value': round(prob, 3),
                    'confidence': round(prob, 3),
                    'percentage': int(prob * 100)
                })

            chosen_action_idx = int(np.asarray(action).item())
            attributions = self._compute_feature_attributions(model, observation, chosen_action_idx, "PPO", session_id)
            is_pivotal, pivotal_type, entropy = self._detect_pivotal_moment(action_probs, chosen_action_idx, float(action_probs[chosen_action_idx]), attributions)
            reasoning = self._generate_reasoning(observation, chosen_action_idx, action_names, action_probs, attributions)

            return {
                'algorithm': 'PPO',
                'chosen_action': chosen_action_idx,
                'chosen_action_name': action_names.get(chosen_action_idx, f'Action {chosen_action_idx}'),
                'confidence_score': round(float(action_probs[chosen_action_idx]), 3),
                'confidence_semantics': 'policy_action_probability_not_calibrated',
                'top_3_actions': top_3_actions,
                'reasoning': reasoning,
                'all_values': [round(float(v), 3) for v in action_probs.tolist()],
                'confidence_heatmap': [action_probs.tolist()],
                'feature_attributions': attributions,
                'is_pivotal': is_pivotal,
                'pivotal_type': pivotal_type,
                'entropy': entropy,
            }

        except Exception as e:
            logger.error(f"Error explaining policy gradient action: {e}")
            return self._explain_generic_action(model, observation, action, session_id)

    def _explain_generic_action(self, model, observation: np.ndarray, action: Any, session_id: str) -> Dict[str, Any]:
        """Generate generic explanation."""
        return {
            'algorithm': 'Generic',
            'chosen_action': int(action) if isinstance(action, (int, np.integer)) else action,
            'chosen_action_name': f'Action {action}',
            'confidence_score': None,
            'confidence_semantics': 'unavailable',
            'top_3_actions': [],
            'reasoning': 'Action selected by policy based on state observations.',
            'all_values': [],
            'confidence_heatmap': [],
            'feature_attributions': [],
            'is_pivotal': False,
            'pivotal_type': 'neutral',
            'entropy': None
        }

    def evaluate_counterfactual(self, session_id: str, observation_input: Any, original_action: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluates a counterfactual (perturbed) observation vector using the session's trained model.
        """
        # Convert observation input to ndarray
        if isinstance(observation_input, dict):
            # Sort or extract values
            obs_array = np.array(list(observation_input.values()), dtype=np.float32)
        elif isinstance(observation_input, (list, tuple)):
            obs_array = np.array(observation_input, dtype=np.float32)
        else:
            raise ValueError('Observation must be a numeric dictionary or sequence')

        explanation = self.explain_action(session_id, obs_array)
        if not explanation:
            raise ValueError('Trained model explanation unavailable for this session')

        chosen_action = explanation.get('chosen_action', 0)
        chosen_name = explanation.get('chosen_action_name', f'Action {chosen_action}')
        confidence = explanation.get('confidence_score')
        score_text = f"action score {confidence:.1%}" if confidence is not None else 'action score unavailable'
        top_actions = explanation.get('top_3_actions', [])

        decision_shifted = (original_action is not None) and (chosen_action != original_action)
        if decision_shifted:
            shift_explanation = (
                f"Observation perturbation shifted the model's selected action to '{chosen_name}' "
                f"({score_text})."
            )
        else:
            shift_explanation = (
                f"Agent maintained decision '{chosen_name}' under this perturbation ({score_text})."
            )

        return {
            'chosen_action': chosen_action,
            'chosen_action_name': chosen_name,
            'confidence_score': confidence,
            'confidence_semantics': explanation.get('confidence_semantics', 'unavailable'),
            'top_3_actions': top_actions,
            'decision_shifted': decision_shifted,
            'shift_explanation': shift_explanation,
            'feature_attributions': explanation.get('feature_attributions', []),
        }

    def _get_observation_names(self, num_dims: int, session_id: str = None) -> Dict[int, str]:
        """Get human readable sensor names for observation dimensions."""
        if session_id and session_id in self.rl_manager.active_sessions:
            try:
                session = self.rl_manager.active_sessions[session_id]
                env_config = get_environment_config(session.environment_id)
                if env_config and 'observation_space' in env_config:
                    obs_cfg = env_config['observation_space']
                    if 'observations' in obs_cfg:
                        return {o.get('index', i): o.get('name', f'State {i}') for i, o in enumerate(obs_cfg['observations'])}
            except Exception:
                pass

        if num_dims == 4:
            return {0: "Cart Position", 1: "Cart Velocity", 2: "Pole Angle", 3: "Pole Angular Velocity"}
        elif num_dims == 3:
            return {0: "Cos(θ)", 1: "Sin(θ)", 2: "Angular Velocity"}
        elif num_dims == 5:
            return {0: "Cash Balance", 1: "Asset Holding", 2: "Current Price", 3: "Momentum", 4: "Volatility"}
        elif num_dims == 2:
            return {0: "X Coordinate", 1: "Y Coordinate"}
        return {i: f"Sensor Dim {i}" for i in range(num_dims)}

    def _format_observation(self, obs: np.ndarray) -> Dict[str, float]:
        """Format observation into a readable dictionary."""
        if isinstance(obs, np.ndarray):
            if len(obs) == 4:
                return {
                    'Cart Position': float(obs[0]),
                    'Cart Velocity': float(obs[1]),
                    'Pole Angle': float(obs[2]),
                    'Pole Angular Velocity': float(obs[3])
                }
            return {f'Sensor {i}': float(val) for i, val in enumerate(obs)}
        return {}

    def _get_action_names(self, num_actions: int, session_id: str = None) -> Dict[int, str]:
        """Get human-readable action names from environment config."""
        if session_id and session_id in self.rl_manager.active_sessions:
            try:
                session = self.rl_manager.active_sessions[session_id]
                env_config = get_environment_config(session.environment_id)
                if env_config and 'action_space' in env_config:
                    action_space = env_config['action_space']
                    if 'actions' in action_space:
                        return {a.get('id', i): a.get('name', f'Action {i}') for i, a in enumerate(action_space['actions'])}
            except Exception:
                pass

        if num_actions == 2:
            return {0: 'Push Cart Left', 1: 'Push Cart Right'}
        elif num_actions == 4:
            return {0: 'Up', 1: 'Right', 2: 'Down', 3: 'Left'}
        elif num_actions == 3:
            return {0: 'Hold', 1: 'Buy', 2: 'Sell'}
        return {i: f'Action {i}' for i in range(num_actions)}

    def _generate_reasoning(self, observation: np.ndarray, action: int,
                           action_names: Dict[int, str], values: np.ndarray,
                           attributions: List[Dict[str, Any]] = None) -> str:
        """Generate context-rich reasoning for action choice."""
        action_name = action_names.get(action, f'Action {action}')
        dominant_str = ""
        if attributions and max(a.get("importance_pct", 0) for a in attributions) > 0:
            dominant = max(attributions, key=lambda a: a.get("importance_pct", 0))
            dominant_str = f" {dominant['name']} had the largest measured sensitivity share ({dominant['importance_pct']}% of normalized sensitivity)."

        return f"Agent selected '{action_name}' to optimize expected future reward.{dominant_str}"
