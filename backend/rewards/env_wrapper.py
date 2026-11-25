"""
Custom Reward Wrapper for Gymnasium Environments

This wrapper allows applying custom reward policies to existing environments,
enabling reward shaping based on user-defined rules.
"""

import gymnasium as gym
import numpy as np
import logging
from typing import Dict, Any, List, Optional, Tuple
from rewards.policy_manager import RewardPolicy, RewardRule

from .expression import evaluate_expression
from .derived_info import add_derived_info, _env_id
from .state_schema import get_schema

logger = logging.getLogger(__name__)


class CustomRewardWrapper(gym.Wrapper):
    """
    Wrapper that applies custom reward rules on top of environment's default rewards.

    This wrapper intercepts the step() function and modifies rewards based on
    user-defined rules that monitor observations and apply bonuses/penalties.
    """

    def __init__(self, env: gym.Env, reward_policy: RewardPolicy, observation_names: List[str]):
        """
        Initialize the custom reward wrapper.

        Args:
            env: The Gymnasium environment to wrap
            reward_policy: The reward policy to apply
            observation_names: List of observation names in order (from env config)
        """
        super().__init__(env)
        self.reward_policy = reward_policy
        self.observation_names = observation_names

        # Create mapping from observation name to index
        self.observation_index_map = {name: i for i, name in enumerate(observation_names)}

        # Track previous observations for delta calculations
        self.prev_observation = None

        # Named state variables (state["torso_z"] ...) for envs that declare a schema
        self.state_schema = get_schema(_env_id(env))

        # Statistics
        self.total_custom_reward = 0.0
        self.total_original_reward = 0.0
        self.rule_activation_counts = {rule.id: 0 for rule in reward_policy.rules}
        self.term_totals: Dict[str, float] = {rule.id: 0.0 for rule in reward_policy.rules}
        self.term_errors: Dict[str, int] = {rule.id: 0 for rule in reward_policy.rules}
        self.step_count: int = 0
        self.fitness_step_values: List[float] = []

        logger.info(f"CustomRewardWrapper initialized with policy '{reward_policy.name}' ({len(reward_policy.rules)} rules, mode={getattr(reward_policy, 'base_reward_mode', 'add')})")

    def reset(self, **kwargs):
        """Reset the environment and tracking variables."""
        observation, info = self.env.reset(**kwargs)
        self.prev_observation = observation
        self.total_custom_reward = 0.0
        self.total_original_reward = 0.0
        self.rule_activation_counts = {rule.id: 0 for rule in self.reward_policy.rules}
        self.term_totals = {rule.id: 0.0 for rule in self.reward_policy.rules}
        self.term_errors = {rule.id: 0 for rule in self.reward_policy.rules}
        self.step_count = 0
        self.fitness_step_values = []
        return observation, info

    def step(self, action):
        """
        Step the environment and apply custom reward rules.

        Args:
            action: The action to take

        Returns:
            observation, reward, terminated, truncated, info
        """
        self.step_count += 1
        observation, original_reward, terminated, truncated, info = self.env.step(action)
        if not isinstance(info, dict):
            info = {}
        add_derived_info(self.env, info)

        terms_breakdown: Dict[str, float] = {}
        custom_reward = self._calculate_custom_reward(
            observation, action, original_reward, info, self.step_count, terms_breakdown
        )

        base_mode = getattr(self.reward_policy, "base_reward_mode", "add")
        if base_mode == "replace":
            total_reward = custom_reward
        else:
            total_reward = original_reward + custom_reward

        self.total_original_reward += original_reward
        self.total_custom_reward += custom_reward

        info['reward_breakdown'] = {
            'original_reward': float(original_reward),
            'custom_reward': float(custom_reward),
            'total_reward': float(total_reward),
            'rule_activations': self.rule_activation_counts.copy(),
            'terms': terms_breakdown.copy(),
        }

        # Track fitness step value if fitness_spec is provided in metadata
        fitness_spec = (getattr(self.reward_policy, "metadata", None) or {}).get("fitness_spec")
        if fitness_spec and isinstance(fitness_spec, dict) and "per_step_expression" in fitness_spec:
            try:
                context = {
                    "obs": np.asarray(observation).reshape(-1),
                    "prev_obs": np.asarray(self.prev_observation if self.prev_observation is not None else observation).reshape(-1),
                    "action": np.asarray(action if action is not None else 0).reshape(-1),
                    "original_reward": float(original_reward),
                    "info": info,
                    "t": float(self.step_count),
                    "state": self._state(observation, info),
                }
                step_fit = evaluate_expression(fitness_spec["per_step_expression"], context)
                self.fitness_step_values.append(step_fit)
            except Exception:
                pass

        if terminated or truncated:
            term_totals_by_name = {}
            for rule in self.reward_policy.rules:
                key = rule.name if rule.name else rule.id
                term_totals_by_name[key] = float(self.term_totals.get(rule.id, 0.0))
            info['episode_reward_terms'] = term_totals_by_name
            info['term_errors'] = self.term_errors.copy()

            if self.fitness_step_values and fitness_spec:
                agg = fitness_spec.get("aggregate", "mean")
                if agg == "mean":
                    info['episode_fitness'] = float(np.mean(self.fitness_step_values))
                elif agg == "max":
                    info['episode_fitness'] = float(np.max(self.fitness_step_values))
                elif agg == "min":
                    info['episode_fitness'] = float(np.min(self.fitness_step_values))
                elif agg == "sum":
                    info['episode_fitness'] = float(np.sum(self.fitness_step_values))
                elif agg == "final":
                    info['episode_fitness'] = float(self.fitness_step_values[-1])
                else:
                    info['episode_fitness'] = float(np.mean(self.fitness_step_values))

        self.prev_observation = observation
        return observation, total_reward, terminated, truncated, info

    def _state(self, observation, info) -> Dict[str, Any]:
        """Named state variables for this step ({} when the env has no schema)."""
        if self.state_schema is None:
            return {}
        return self.state_schema.extract(observation, info if isinstance(info, dict) else {})

    def _calculate_custom_reward(
        self,
        observation: np.ndarray,
        action=None,
        original_reward=0.0,
        info=None,
        t: int = 0,
        terms_breakdown: Optional[Dict[str, float]] = None,
    ) -> float:
        """
        Calculate custom reward based on rules.

        Args:
            observation: Current observation

        Returns:
            Custom reward value
        """
        if terms_breakdown is None:
            terms_breakdown = {}
        custom_reward = 0.0

        for rule in self.reward_policy.rules:
            term_name = rule.name if rule.name else rule.id
            if rule.condition == "Expression":
                try:
                    val = evaluate_expression(rule.expression, {
                        "obs": np.asarray(observation).reshape(-1),
                        "prev_obs": np.asarray(self.prev_observation if self.prev_observation is not None else observation).reshape(-1),
                        "action": np.asarray(action if action is not None else 0).reshape(-1),
                        "original_reward": float(original_reward),
                        "info": info if isinstance(info, dict) else {},
                        "t": float(t),
                        "state": self._state(observation, info),
                    })
                    contribution = rule.reward * val
                    if not np.isfinite(contribution):
                        raise ValueError("Custom reward must be finite")
                    custom_reward += contribution
                    self.rule_activation_counts[rule.id] += int(contribution != 0)
                    self.term_totals[rule.id] = self.term_totals.get(rule.id, 0.0) + contribution
                    terms_breakdown[term_name] = contribution
                except Exception as exc:
                    self.term_errors[rule.id] = self.term_errors.get(rule.id, 0) + 1
                    terms_breakdown[term_name] = 0.0
                    logger.warning("Custom reward '%s' skipped: %s", rule.name, exc)
                continue
            if self._evaluate_rule(rule, observation):
                custom_reward += rule.reward
                self.rule_activation_counts[rule.id] += 1
                self.term_totals[rule.id] = self.term_totals.get(rule.id, 0.0) + rule.reward
                terms_breakdown[term_name] = rule.reward
            else:
                terms_breakdown[term_name] = 0.0

        return custom_reward

    def _evaluate_rule(self, rule: RewardRule, observation: np.ndarray) -> bool:
        """
        Evaluate if a rule's condition is met.

        Args:
            rule: The rule to evaluate
            observation: Current observation

        Returns:
            True if rule condition is met, False otherwise
        """
        try:
            # Get observation index
            obs_index = self.observation_index_map.get(rule.observation)
            if obs_index is None:
                logger.warning(f"Observation '{rule.observation}' not found in observation space")
                return False

            # Handle multi-dimensional observation spaces
            if isinstance(obs_index, int):
                current_value = observation[obs_index]
            else:
                # For complex observation spaces, this might need adjustment
                current_value = observation[obs_index]

            # Evaluate condition
            if rule.condition == "Increases":
                if self.prev_observation is not None:
                    prev_value = self.prev_observation[obs_index]
                    return current_value > prev_value
                return False  # Can't evaluate on first step

            elif rule.condition == "Decreases":
                if self.prev_observation is not None:
                    prev_value = self.prev_observation[obs_index]
                    return current_value < prev_value
                return False

            elif rule.condition == "Goes Above":
                if rule.threshold is not None:
                    return current_value > rule.threshold
                return False

            elif rule.condition == "Goes Below":
                if rule.threshold is not None:
                    return current_value < rule.threshold
                return False

            elif rule.condition == "Stays Stable":
                if self.prev_observation is not None:
                    prev_value = self.prev_observation[obs_index]
                    # Define "stable" as change less than 1% of absolute value or 0.01
                    threshold = max(abs(prev_value) * 0.01, 0.01)
                    return abs(current_value - prev_value) < threshold
                return False

            else:
                logger.warning(f"Unknown condition: {rule.condition}")
                return False

        except Exception as e:
            logger.error(f"Error evaluating rule {rule.id}: {e}")
            return False

    def get_reward_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about reward modifications.

        Returns:
            Dictionary with reward statistics
        """
        return {
            'total_original_reward': self.total_original_reward,
            'total_custom_reward': self.total_custom_reward,
            'total_combined_reward': self.total_original_reward + self.total_custom_reward,
            'base_reward_mode': getattr(self.reward_policy, "base_reward_mode", "add"),
            'custom_reward_percentage': (
                100.0 * self.total_custom_reward / (self.total_original_reward + self.total_custom_reward)
                if (self.total_original_reward + self.total_custom_reward) != 0 else 0.0
            ),
            'rule_activation_counts': self.rule_activation_counts,
            'term_totals': self.term_totals.copy(),
            'policy_name': self.reward_policy.name,
            'policy_id': self.reward_policy.id
        }


def wrap_environment_with_custom_reward(
    env: gym.Env,
    reward_policy: RewardPolicy,
    env_config: Dict[str, Any]
) -> CustomRewardWrapper:
    """
    Wrap an environment with a custom reward policy.

    Args:
        env: The Gymnasium environment to wrap
        reward_policy: The reward policy to apply
        env_config: The environment configuration (for observation names)

    Returns:
        Wrapped environment with custom rewards
    """
    # Extract observation names from environment config
    observation_space = env_config.get("observation_space", {})
    observations = observation_space.get("observations", [])

    # Create ordered list of observation names
    observation_names = []
    for obs in sorted(observations, key=lambda x: x.get("index", 0)):
        observation_names.append(obs.get("name", f"obs_{obs.get('index', 0)}"))

    # If no observations found, create generic names based on observation space shape
    if not observation_names and hasattr(env.observation_space, 'shape'):
        obs_dim = env.observation_space.shape[0] if env.observation_space.shape else 0
        observation_names = [f"observation_{i}" for i in range(obs_dim)]

    logger.info(f"Wrapping environment with custom reward policy: {reward_policy.name}")
    logger.info(f"Observation names: {observation_names}")

    return CustomRewardWrapper(env, reward_policy, observation_names)
