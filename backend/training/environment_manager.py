import gymnasium as gym
import numpy as np
import warnings
import os
from typing import Dict, Any, List, Optional, Tuple
import logging

# Force headless operation to prevent GUI initialization on background threads
os.environ['SDL_VIDEODRIVER'] = 'dummy'
# Suppress pygame import and initialization
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

# Suppress pygame and other dependency warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
warnings.filterwarnings("ignore", message=".*pygame.*", category=UserWarning)

from training.algorithm_configs import ENVIRONMENT_CATEGORIES
from training.config_loader import get_config_manager
from utils.serialization import (
    serialize_env_state,
    get_action_space_info,
    get_observation_space_info,
    encode_image_to_base64
)
from multiagent.environment_wrapper import (
    UnifiedEnvironmentWrapper,
    SingleAgentWrapper,
    is_multi_agent_env,
    get_multi_agent_env_info
)

logger = logging.getLogger(__name__)


class FlattenTupleObservationWrapper(gym.ObservationWrapper):
    """
    Wrapper to flatten Tuple observation spaces into MultiDiscrete spaces.
    This is needed for environments like Blackjack-v1 that have Tuple(Discrete, Discrete, Discrete)
    observation spaces, which are not supported by some algorithms like DQN.
    """

    def __init__(self, env):
        super().__init__(env)

        # Check if observation space is a Tuple of Discrete spaces
        if isinstance(env.observation_space, gym.spaces.Tuple):
            # Check if all elements are Discrete
            if all(isinstance(space, gym.spaces.Discrete) for space in env.observation_space.spaces):
                # Create MultiDiscrete space with the same dimensions
                nvec = [space.n for space in env.observation_space.spaces]
                self.observation_space = gym.spaces.MultiDiscrete(nvec)
                logger.info(f"Wrapped Tuple observation space {env.observation_space} -> MultiDiscrete({nvec})")
            else:
                raise ValueError(f"Cannot flatten Tuple observation space with non-Discrete elements: {env.observation_space}")
        else:
            # Not a Tuple space, keep original
            self.observation_space = env.observation_space

    def observation(self, obs):
        """Convert tuple observation to numpy array."""
        if isinstance(obs, tuple):
            # Convert tuple to numpy array
            return np.array(obs, dtype=np.int64)
        return obs

class EnvironmentWrapper:
    """Wrapper for Gymnasium environments with WebSocket streaming capabilities."""
    
    def __init__(self, env_id: str, **kwargs):
        self.env_id = env_id
        self.env = None
        self.last_observation = None
        self.last_action = None
        self.episode_step = 0
        self.episode_reward = 0.0
        self.kwargs = kwargs

        # Always create environment with render_mode for explainability features
        # Use rgb_array for training (works headlessly and allows frame capture)
        if 'render_mode' not in self.kwargs:
            self.kwargs['render_mode'] = 'rgb_array'

        # Create environment
        self._create_environment()
    
    def _create_environment(self):
        """Create the gymnasium environment."""
        try:
            self.env = gym.make(self.env_id, **self.kwargs)

            # Check if environment has Tuple observation space and wrap it if needed
            if isinstance(self.env.observation_space, gym.spaces.Tuple):
                # Check if all elements are Discrete
                if all(isinstance(space, gym.spaces.Discrete) for space in self.env.observation_space.spaces):
                    logger.info(f"Detected Tuple observation space for {self.env_id}, applying FlattenTupleObservationWrapper")
                    self.env = FlattenTupleObservationWrapper(self.env)

            logger.info(f"Created environment: {self.env_id}")
        except Exception as e:
            # Get all available environment IDs
            try:
                all_gym_envs = [env_spec.id for env_spec in gym.envs.registry.values()]
                configured_envs = []
                for category_data in ENVIRONMENT_CATEGORIES.values():
                    for env_info in category_data["environments"]:
                        configured_envs.append(env_info["id"])

                logger.error(f"Failed to create environment {self.env_id}: {e}")
                logger.error(f"Configured environments: {sorted(configured_envs)}")
                logger.error(f"All available Gymnasium environments: {sorted(all_gym_envs)}")
            except Exception as list_error:
                logger.error(f"Failed to create environment {self.env_id}: {e}")
                logger.error(f"Could not list available environments: {list_error}")
            raise
    
    def create_render_environment(self):
        """Create a version of the environment with rgb_array render mode for demos."""
        try:
            # Force truly headless operation for pygame-based environments
            # Save original environment variables
            old_display = os.environ.get('DISPLAY')
            old_sdl_videodriver = os.environ.get('SDL_VIDEODRIVER')
            old_sdl_audiodriver = os.environ.get('SDL_AUDIODRIVER')

            try:
                # Set aggressive headless mode
                if old_display:
                    os.environ.pop('DISPLAY', None)
                os.environ['SDL_VIDEODRIVER'] = 'dummy'
                os.environ['SDL_AUDIODRIVER'] = 'dummy'

                # Gym creates its renderer lazily. Eager pygame.init() on a training
                # worker initializes SDL on the wrong macOS thread and traps at exit.

                # Create environment with rgb_array render mode
                render_kwargs = self.kwargs.copy()
                render_kwargs['render_mode'] = 'rgb_array'

                render_env = gym.make(self.env_id, **render_kwargs)

                # Apply FlattenTupleObservationWrapper if needed
                if isinstance(render_env.observation_space, gym.spaces.Tuple):
                    if all(isinstance(space, gym.spaces.Discrete) for space in render_env.observation_space.spaces):
                        logger.info(f"Applying FlattenTupleObservationWrapper to render environment {self.env_id}")
                        render_env = FlattenTupleObservationWrapper(render_env)

                logger.info(f"Created headless render environment: {self.env_id} with render_mode=rgb_array")
                return render_env

            finally:
                # Restore original environment variables
                if old_display:
                    os.environ['DISPLAY'] = old_display
                elif 'DISPLAY' in os.environ:
                    os.environ.pop('DISPLAY', None)

                if old_sdl_videodriver:
                    os.environ['SDL_VIDEODRIVER'] = old_sdl_videodriver
                else:
                    os.environ['SDL_VIDEODRIVER'] = 'dummy'  # Keep dummy

                if old_sdl_audiodriver:
                    os.environ['SDL_AUDIODRIVER'] = old_sdl_audiodriver

        except Exception as e:
            logger.error(f"Failed to create render environment {self.env_id}: {e}")
            # Fallback: create environment without render mode to avoid GUI issues
            try:
                fallback_env = gym.make(self.env_id, **self.kwargs)

                # Apply FlattenTupleObservationWrapper if needed
                if isinstance(fallback_env.observation_space, gym.spaces.Tuple):
                    if all(isinstance(space, gym.spaces.Discrete) for space in fallback_env.observation_space.spaces):
                        logger.info(f"Applying FlattenTupleObservationWrapper to fallback environment {self.env_id}")
                        fallback_env = FlattenTupleObservationWrapper(fallback_env)

                logger.warning(f"Using fallback environment without rendering for {self.env_id}")
                return fallback_env
            except Exception as fallback_error:
                logger.error(f"Fallback environment creation also failed: {fallback_error}")
                return self.env
    
    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """Reset the environment and return initial state."""
        try:
            if seed is not None:
                observation, info = self.env.reset(seed=seed)
            else:
                observation, info = self.env.reset()
            
            self.last_observation = observation
            self.last_action = None
            self.episode_step = 0
            self.episode_reward = 0.0
            
            return serialize_env_state(
                observation=observation,
                action=None,
                reward=0.0,
                terminated=False,
                truncated=False,
                info=info
            )
        except Exception as e:
            logger.error(f"Failed to reset environment {self.env_id}: {e}")
            raise
    
    def step(self, action: Any) -> Dict[str, Any]:
        """Take a step in the environment."""
        try:
            observation, reward, terminated, truncated, info = self.env.step(action)
            
            self.last_observation = observation
            self.last_action = action
            self.episode_step += 1
            self.episode_reward += reward
            
            return serialize_env_state(
                observation=observation,
                action=action,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info
            )
        except Exception as e:
            logger.error(f"Failed to step environment {self.env_id}: {e}")
            raise
    
    def render(self) -> Optional[str]:
        """Render the environment and return base64 encoded image."""
        try:
            # Try to render if the environment supports it
            if hasattr(self.env, 'render') and hasattr(self.env, 'metadata'):
                render_modes = self.env.metadata.get('render_modes', [])
                
                if 'rgb_array' in render_modes:
                    try:
                        frame = self.env.render()
                        if frame is not None and isinstance(frame, np.ndarray):
                            return encode_image_to_base64(frame)
                    except Exception as render_error:
                        logger.warning(f"RGB array rendering failed for {self.env_id}: {render_error}")
            
            logger.debug(f"Render not available for {self.env_id}")
            return None
            
        except Exception as e:
            logger.error(f"Failed to render environment {self.env_id}: {e}")
            return None
    
    def close(self):
        """Close the environment."""
        if self.env:
            self.env.close()
            logger.info(f"Closed environment: {self.env_id}")
    
    def get_spaces_info(self) -> Dict[str, Any]:
        """Get information about action and observation spaces."""
        return {
            "action_space": get_action_space_info(self.env.action_space),
            "observation_space": get_observation_space_info(self.env.observation_space)
        }
    
    def sample_action(self) -> Any:
        """Sample a random action from the action space."""
        return self.env.action_space.sample()
    
    def get_current_state(self) -> Dict[str, Any]:
        """Get current environment state."""
        return {
            "env_id": self.env_id,
            "episode_step": self.episode_step,
            "episode_reward": self.episode_reward,
            "last_observation": self.last_observation,
            "last_action": self.last_action
        }

class MultiAgentEnvironmentCompatibilityWrapper:
    """
    Compatibility wrapper that makes a multi-agent UnifiedEnvironmentWrapper
    look like a single-agent EnvironmentWrapper for backward compatibility.

    This allows multi-agent environments to work with existing training code
    that expects the EnvironmentWrapper interface.
    """

    def __init__(self, env_id: str, unified_env: UnifiedEnvironmentWrapper, **kwargs):
        self.env_id = env_id
        self.unified_env = unified_env
        self.kwargs = kwargs
        self.episode_step = 0
        self.episode_reward = 0.0
        self.last_observation = None
        self.last_action = None

        # For compatibility, expose the underlying environment
        self.env = unified_env

    def reset(self, seed: Optional[int] = None):
        """Reset environment."""
        obs_dict, info_dict = self.unified_env.reset(seed=seed)
        self.episode_step = 0
        self.episode_reward = 0.0
        self.last_observation = obs_dict
        return obs_dict, info_dict

    def step(self, actions):
        """
        Take a step in the environment.

        For multi-agent environments, actions should be a dict {agent_id: action}.
        For single-agent compatibility, if actions is not a dict, wrap it.
        """
        if not isinstance(actions, dict):
            # Single action provided for backward compatibility
            # Wrap it for the first agent
            agent_id = self.unified_env.agent_ids[0]
            actions = {agent_id: actions}

        obs_dict, reward_dict, done_dict, truncated_dict, info_dict = self.unified_env.step(actions)

        self.episode_step += 1
        self.last_observation = obs_dict
        self.last_action = actions

        # Sum rewards across all agents for compatibility
        total_reward = sum(reward_dict.values())
        self.episode_reward += total_reward

        # Check if all agents are done
        all_done = all(done_dict.values())
        all_truncated = all(truncated_dict.values())

        return obs_dict, total_reward, all_done, all_truncated, info_dict

    def render(self):
        """Render environment."""
        return self.unified_env.render()

    def close(self):
        """Close environment."""
        self.unified_env.close()

    def get_state(self):
        """Get current state information."""
        return {
            "env_id": self.env_id,
            "episode_step": self.episode_step,
            "episode_reward": self.episode_reward,
            "last_observation": self.last_observation,
            "last_action": self.last_action,
            "num_agents": self.unified_env.num_agents,
            "is_multi_agent": True
        }


class EnvironmentManager:
    """Manages multiple environments and provides environment registry."""

    def __init__(self):
        self.active_environments: Dict[str, EnvironmentWrapper] = {}

        # Register PettingZoo environments in the global registry
        self._register_multi_agent_environments()

        self.environment_registry = self._build_environment_registry()

        # Register custom plugin environments from disk
        try:
            from training.plugin_manager import plugin_manager
            plugin_manager.load_all_persisted_plugins(self)
        except Exception as e:
            logger.warning(f"Could not load custom environment plugins: {e}")

    def _register_multi_agent_environments(self):
        """Register multi-agent environments (PettingZoo, etc.) in the global registry."""
        try:
            from multiagent.pettingzoo_adapter import register_pettingzoo_environments
            register_pettingzoo_environments()
            logger.info("Registered PettingZoo multi-agent environments")
        except ImportError as e:
            logger.warning(f"PettingZoo not available, skipping multi-agent environment registration: {e}")
        except Exception as e:
            logger.error(f"Failed to register multi-agent environments: {e}")
    
    def _build_environment_registry(self) -> List[Dict[str, Any]]:
        """Build registry of available environments using dynamic configuration."""
        registry = []
        
        try:
            config_manager = get_config_manager()
            environments = config_manager.list_environments()
            
            for env_config in environments:
                env_id = env_config['id']

                # Check if this is a multi-agent environment
                is_multi_agent = is_multi_agent_env(env_id)

                # For multi-agent environments, skip gym.make() test
                # For single-agent, verify it's available in Gymnasium
                available = True
                error_msg = None

                if env_config.get('gpu'):
                    # GPU (mjx) env: not a Gymnasium env; available iff the JAX venv exists.
                    from training.backends.brax_mjx import jax_venv_available
                    if not jax_venv_available():
                        available = False
                        error_msg = "JAX GPU venv (backend/venv-jax) not found; see SETUP.md"
                elif not is_multi_agent:
                    try:
                        test_env = gym.make(env_id)
                        test_env.close()
                    except Exception as e:
                        logger.warning(f"Single-agent environment {env_id} not available: {e}")
                        available = False
                        error_msg = str(e)

                # Use configuration data instead of hardcoded values
                registry_entry = {
                    "id": env_id,
                    "name": env_config.get('name', env_id),
                    "description": env_config.get('description', ''),
                    "category": env_config.get('category', 'unknown'),
                    "category_id": env_config.get('category', 'unknown'),
                    "difficulty": env_config.get('difficulty', 'Unknown'),
                    "tags": env_config.get('tags', []),
                    "max_episode_steps": env_config.get('max_episode_steps', 1000),
                    "available": available,
                    "config": env_config,  # Include full config for detailed access
                    "multi_agent": env_config.get('multi_agent', {}),  # Include multi-agent metadata
                    "backend": env_config.get('backend', 'sb3'),
                    "gpu": bool(env_config.get('gpu', False)),
                }

                if error_msg:
                    registry_entry["error"] = error_msg

                # Add action and observation space info from config
                if 'action_space' in env_config:
                    action_space_config = env_config['action_space']
                    registry_entry["action_space"] = f"{action_space_config.get('type', 'Unknown')}"
                    if 'n' in action_space_config:
                        registry_entry["action_space"] += f"({action_space_config['n']})"
                    elif 'shape' in action_space_config:
                        registry_entry["action_space"] += f"({action_space_config['shape']})"

                if 'observation_space' in env_config:
                    obs_space_config = env_config['observation_space']
                    registry_entry["observation_space"] = f"{obs_space_config.get('type', 'Unknown')}"
                    if 'n' in obs_space_config:
                        registry_entry["observation_space"] += f"({obs_space_config['n']})"
                    elif 'shape' in obs_space_config:
                        registry_entry["observation_space"] += f"({obs_space_config['shape']})"

                registry.append(registry_entry)
        
        except Exception as e:
            logger.error(f"Failed to build environment registry from dynamic configs: {e}")
            # Fallback to hardcoded configurations
            logger.info("Falling back to hardcoded environment configurations")
            return self._build_fallback_registry()
        
        return registry
    
    def _build_fallback_registry(self) -> List[Dict[str, Any]]:
        """Fallback method using hardcoded configurations."""
        registry = []
        
        for category_id, category_data in ENVIRONMENT_CATEGORIES.items():
            for env_info in category_data["environments"]:
                # Verify environment is available
                try:
                    test_env = gym.make(env_info["id"])
                    test_env.close()
                    
                    registry.append({
                        "id": env_info["id"],
                        "name": env_info["name"],
                        "description": env_info["description"],
                        "category": category_data["name"],
                        "category_id": category_id,
                        "difficulty": env_info["difficulty"],
                        "action_space": env_info["action_space"],
                        "observation_space": env_info["observation_space"],
                        "max_episode_steps": env_info["max_episode_steps"],
                        "available": True
                    })
                except Exception as e:
                    logger.warning(f"Environment {env_info['id']} not available: {e}")
                    registry.append({
                        **env_info,
                        "category": category_data["name"],
                        "category_id": category_id,
                        "available": False,
                        "error": str(e)
                    })
        
        return registry
    
    def get_available_environments(self) -> List[Dict[str, Any]]:
        """Get list of all available environments."""
        return [env for env in self.environment_registry if env.get("available", False)]
    
    def get_environment_categories(self) -> Dict[str, Any]:
        """Get environment categories with their environments using dynamic configuration."""
        try:
            config_manager = get_config_manager()
            categories = config_manager.get_environment_categories()
        except Exception as e:
            logger.error(f"Failed to get dynamic environment categories: {e}")
            # Fallback to original implementation
            categories = {}
            for env in self.environment_registry:
                category_id = env["category_id"]
                if category_id not in categories:
                    categories[category_id] = {
                        "name": env["category"],
                        "environments": []
                    }
                categories[category_id]["environments"].append(env)

        # Merge in any dynamically registered custom plugin environments
        custom_envs = [env for env in self.environment_registry if env.get("category_id") == "custom_plugins"]
        if custom_envs:
            if "custom_plugins" not in categories:
                categories["custom_plugins"] = {
                    "name": "Custom Plugins",
                    "environments": []
                }
            for ce in custom_envs:
                if not any(e.get("id") == ce.get("id") for e in categories["custom_plugins"]["environments"]):
                    categories["custom_plugins"]["environments"].append(ce)

        return categories
    
    def create_environment(self, session_id: str, env_id: str, **kwargs) -> EnvironmentWrapper:
        """
        Create a new environment instance (single-agent or multi-agent).

        This method automatically detects whether the environment is single-agent
        (Gymnasium) or multi-agent (PettingZoo) and creates the appropriate wrapper.
        """
        # Close existing environment if any
        self.close_environment(session_id)

        try:
            # Check if this is a multi-agent environment
            if is_multi_agent_env(env_id):
                # Create multi-agent environment using unified interface
                logger.info(f"Creating multi-agent environment {env_id} for session {session_id}")

                # Set render_mode if not specified
                if 'render_mode' not in kwargs:
                    kwargs['render_mode'] = 'rgb_array'

                unified_env = self.create_unified_environment(env_id, mode='multi-agent', **kwargs)

                # For compatibility with existing code, wrap the unified environment
                # in a compatibility wrapper that mimics EnvironmentWrapper interface
                env_wrapper = MultiAgentEnvironmentCompatibilityWrapper(env_id, unified_env, **kwargs)
                self.active_environments[session_id] = env_wrapper
                logger.info(f"Created multi-agent environment {env_id} for session {session_id}")
                return env_wrapper
            else:
                # Create single-agent Gymnasium environment (original behavior)
                env_wrapper = EnvironmentWrapper(env_id, **kwargs)
                self.active_environments[session_id] = env_wrapper
                logger.info(f"Created single-agent environment {env_id} for session {session_id}")
                return env_wrapper

        except Exception as e:
            # Get all available environment IDs for debugging
            try:
                all_gym_envs = [env_spec.id for env_spec in gym.envs.registry.values()]
                configured_envs = []
                for category_data in ENVIRONMENT_CATEGORIES.values():
                    for env_info in category_data["environments"]:
                        configured_envs.append(env_info["id"])

                logger.error(f"Failed to create environment {env_id} for session {session_id}: {e}")
                logger.error(f"Configured environments: {sorted(configured_envs)}")
                logger.error(f"All available Gymnasium environments (first 50): {sorted(all_gym_envs)[:50]}")
                if len(all_gym_envs) > 50:
                    logger.error(f"Total available environments: {len(all_gym_envs)} (showing first 50)")

                # Check if requested environment is in the registry but not available
                matching_envs = [env for env in all_gym_envs if env_id.lower() in env.lower() or env.lower() in env_id.lower()]
                if matching_envs:
                    logger.error(f"Similar environments found: {matching_envs[:10]}")

                # Check if it's a multi-agent environment
                if is_multi_agent_env(env_id):
                    logger.error(f"This is a multi-agent environment. Make sure PettingZoo is installed: pip install pettingzoo[mpe]")

            except Exception as list_error:
                logger.error(f"Failed to create environment {env_id} for session {session_id}: {e}")
                logger.error(f"Could not list available environments: {list_error}")
            raise
    
    def get_environment(self, session_id: str) -> Optional[EnvironmentWrapper]:
        """Get environment for a session."""
        return self.active_environments.get(session_id)
    
    def close_environment(self, session_id: str):
        """Close environment for a session."""
        if session_id in self.active_environments:
            self.active_environments[session_id].close()
            del self.active_environments[session_id]
            logger.info(f"Closed environment for session {session_id}")
    
    def close_all_environments(self):
        """Close all active environments."""
        for session_id in list(self.active_environments.keys()):
            self.close_environment(session_id)
        logger.info("Closed all environments")
    
    def reset_environment(self, session_id: str, seed: Optional[int] = None) -> Dict[str, Any]:
        """Reset environment for a session."""
        env = self.get_environment(session_id)
        if not env:
            raise ValueError(f"No environment found for session {session_id}")
        
        return env.reset(seed=seed)
    
    def step_environment(self, session_id: str, action: Any) -> Dict[str, Any]:
        """Take a step in environment for a session."""
        env = self.get_environment(session_id)
        if not env:
            raise ValueError(f"No environment found for session {session_id}")
        
        return env.step(action)
    
    def render_environment(self, session_id: str) -> Optional[str]:
        """Render environment for a session."""
        env = self.get_environment(session_id)
        if not env:
            raise ValueError(f"No environment found for session {session_id}")
        
        return env.render()
    
    def get_environment_info(self, env_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about an environment."""
        for env in self.environment_registry:
            if env["id"] == env_id:
                # Add runtime information
                try:
                    test_env = gym.make(env_id)
                    spaces_info = {
                        "action_space": get_action_space_info(test_env.action_space),
                        "observation_space": get_observation_space_info(test_env.observation_space)
                    }
                    test_env.close()
                    
                    return {
                        **env,
                        **spaces_info
                    }
                except Exception as e:
                    logger.error(f"Failed to get info for {env_id}: {e}")
                    return env
        
        return None
    
    def validate_action(self, session_id: str, action: Any) -> Tuple[bool, str]:
        """Validate if an action is valid for the environment."""
        env = self.get_environment(session_id)
        if not env:
            return False, f"No environment found for session {session_id}"
        
        try:
            # Check if action is in action space
            if hasattr(env.env.action_space, 'contains'):
                if not env.env.action_space.contains(action):
                    return False, f"Action {action} not in action space {env.env.action_space}"
            
            return True, "Valid action"
        except Exception as e:
            return False, f"Action validation error: {e}"
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get statistics about active sessions."""
        return {
            "active_sessions": len(self.active_environments),
            "environments_in_use": {
                session_id: env.env_id
                for session_id, env in self.active_environments.items()
            },
            "total_available_environments": len(self.get_available_environments())
        }

    def create_unified_environment(
        self,
        env_id: str,
        mode: str = 'auto',  # 'auto', 'single-agent', 'multi-agent'
        **kwargs
    ) -> UnifiedEnvironmentWrapper:
        """
        Create a unified environment wrapper (for both single and multi-agent).

        This is the new interface for environment creation that supports both
        single-agent and multi-agent environments transparently.

        Args:
            env_id: Environment identifier
            mode: 'auto' (detect automatically), 'single-agent', or 'multi-agent'
            **kwargs: Additional arguments to pass to environment constructor

        Returns:
            UnifiedEnvironmentWrapper instance
        """
        # Detect if this is a multi-agent environment
        is_ma = is_multi_agent_env(env_id)

        if mode == 'auto':
            mode = 'multi-agent' if is_ma else 'single-agent'

        if mode == 'single-agent' or not is_ma:
            # Create Gymnasium environment and wrap it
            gym_env = gym.make(env_id, **kwargs)

            # Apply FlattenTupleObservationWrapper if needed
            if isinstance(gym_env.observation_space, gym.spaces.Tuple):
                if all(isinstance(space, gym.spaces.Discrete) for space in gym_env.observation_space.spaces):
                    logger.info(f"Applying FlattenTupleObservationWrapper to {env_id}")
                    gym_env = FlattenTupleObservationWrapper(gym_env)

            # Wrap in unified interface
            unified_env = SingleAgentWrapper(gym_env)
            logger.info(f"Created single-agent unified environment: {env_id}")
            return unified_env

        else:
            # Multi-agent environment (Stage 2+)
            try:
                from multiagent.pettingzoo_adapter import create_pettingzoo_env

                # Set render_mode if not specified
                if 'render_mode' not in kwargs:
                    kwargs['render_mode'] = 'rgb_array'

                unified_env = create_pettingzoo_env(env_id, **kwargs)
                logger.info(f"Created multi-agent unified environment: {env_id}")
                return unified_env

            except ImportError:
                raise NotImplementedError(
                    f"Multi-agent environment {env_id} requires PettingZoo. "
                    f"Install with: pip install pettingzoo[mpe]"
                )
            except Exception as e:
                logger.error(f"Failed to create multi-agent environment {env_id}: {e}")
                raise

    def is_multi_agent_environment(self, env_id: str) -> bool:
        """
        Check if environment is multi-agent.

        Args:
            env_id: Environment identifier

        Returns:
            True if multi-agent environment
        """
        return is_multi_agent_env(env_id)
