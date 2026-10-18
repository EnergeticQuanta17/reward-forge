import json
import numpy as np
import gymnasium as gym
from typing import Any, Dict, Union, List
import base64
import io
from PIL import Image
import logging
from datetime import datetime
import math
import os

logger = logging.getLogger(__name__)

def sanitize_float_value(value: Any) -> Any:
    """
    Sanitize special float values (Infinity, -Infinity, NaN) to JSON-compatible values.

    Args:
        value: Any value that might contain special floats

    Returns:
        Sanitized value where:
        - Infinity becomes None
        - -Infinity becomes None
        - NaN becomes None
        - Other values remain unchanged
    """
    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return None
    elif isinstance(value, (np.floating, np.integer)):
        # Handle numpy numeric types
        float_val = float(value)
        if math.isinf(float_val) or math.isnan(float_val):
            return None
        return float_val
    elif isinstance(value, dict):
        # Recursively sanitize dictionary values
        return {k: sanitize_float_value(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        # Recursively sanitize list/tuple items
        sanitized = [sanitize_float_value(item) for item in value]
        return sanitized if isinstance(value, list) else tuple(sanitized)

    return value

def sanitize_data_for_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitize all numeric fields in a dictionary to ensure JSON compatibility.
    Handles nested dictionaries and lists.

    Args:
        data: Dictionary that may contain Infinity, -Infinity, or NaN values

    Returns:
        Dictionary with all special float values replaced with None
    """
    return {k: sanitize_float_value(v) for k, v in data.items()}

def create_training_start_success(session_id: str, environment: str, algorithm: str, hyperparameters: Dict[str, Any]) -> str:
    """Create training start success message."""
    return create_websocket_message("training_start_success", {
        "session_id": session_id,
        "environment": environment,
        "algorithm": algorithm,
        "hyperparameters": hyperparameters
    })

def create_training_update(session_id: str = None, episode: int = None, total_episodes: int = None, 
                          current_reward: float = None, average_reward: float = None, best_reward: float = None,
                          loss: float = None, epsilon: float = None, progress_percentage: float = 0.0,
                          elapsed_time_seconds: int = 0, estimated_time_remaining_seconds: int = 0,
                          enhanced_data: Dict[str, Any] = None) -> str:
    """Create enhanced training progress update message with comprehensive metrics."""
    
    # If enhanced_data is provided, use it directly (new format)
    if enhanced_data:
        # Ensure session_id is included
        if session_id:
            enhanced_data["session_id"] = session_id
        
        return create_websocket_message("training_update", enhanced_data)
    
    # Legacy format for backward compatibility
    data = {
        "session_id": session_id,
        "episode": episode,
        "total_episodes": total_episodes,
        "current_reward": current_reward,
        "average_reward": average_reward,
        "best_reward": best_reward,
        "progress_percentage": progress_percentage,
        "elapsed_time_seconds": elapsed_time_seconds,
        "estimated_time_remaining_seconds": estimated_time_remaining_seconds
    }
    
    # Add optional fields if provided
    if loss is not None:
        data["loss"] = loss
    if epsilon is not None:
        data["epsilon"] = epsilon
        
    return create_websocket_message("training_update", data)

def create_training_complete(session_id: str, total_episodes: int, final_average_reward: float,
                           best_reward: float, total_training_time_seconds: int,
                           model_path: str = None, training_summary: Dict[str, Any] = None) -> str:
    """Create training completion message."""
    data = {
        "session_id": session_id,
        "total_episodes": total_episodes,
        "final_average_reward": final_average_reward,
        "best_reward": best_reward,
        "total_training_time_seconds": total_training_time_seconds
    }
    
    if model_path:
        data["model_path"] = model_path
    if training_summary:
        data["training_summary"] = training_summary
        
    return create_websocket_message("training_complete", data)

def create_error_message(session_id: str, error_code: str, message: str, 
                        details: str = None, retry_possible: bool = False) -> str:
    """Create error message."""
    data = {
        "session_id": session_id,
        "error_code": error_code,
        "message": message,
        "retry_possible": retry_possible
    }
    
    if details:
        data["details"] = details
        
    return create_websocket_message("error", data)

def create_training_stopped(session_id: str, reason: str, episodes_completed: int,
                          last_reward: float, can_resume: bool = False) -> str:
    """Create training stopped message."""
    return create_websocket_message("training_stopped", {
        "session_id": session_id,
        "reason": reason,
        "episodes_completed": episodes_completed,
        "last_reward": last_reward,
        "can_resume": can_resume
    })

def create_demo_frame(session_id: str, frame_data: str, episode: int,
                     step: int, reward: float, total_reward: float,
                     done: bool = False, extra_data: Dict[str, Any] = None,
                     run_id: str = None, run_index: int = None,
                     total_runs: int = None) -> str:
    """Create demo frame message for streaming trained agent."""
    data = {
        "session_id": session_id,
        "frame": frame_data,  # Can be None if no frame rendering
        "episode": episode,
        "step": step,
        "reward": reward,
        "total_reward": total_reward,
        "done": done
    }

    if run_id is not None:
        data["run_id"] = run_id
    if run_index is not None:
        data["run_index"] = run_index
    if total_runs is not None:
        data["total_runs"] = total_runs

    # Add extra data if provided
    if extra_data:
        data.update(extra_data)

    # A demo run is a fresh environment rollout.  Its terminal length is not
    # known while it is running, and must never be populated from metadata for
    # the historical training episode chosen as context.
    data.pop("total_steps", None)
    if done:
        data["total_steps"] = step

    # Log demo frame creation with frame data info
    if frame_data is not None:
        frame_size = len(frame_data)
        logger.debug(f"Creating demo_frame WebSocket message - Session: {session_id}, Episode: {episode}, Step: {step}, Frame size: {frame_size} bytes, Reward: {reward:.3f}")
    else:
        logger.debug(f"Creating demo_frame WebSocket message - Session: {session_id}, Episode: {episode}, Step: {step}, Frame: None, Reward: {reward:.3f}")
        
    return create_websocket_message("demo_frame", data)

def create_demo_started(session_id: str, run_id: str, run_index: int,
                       total_runs: int, selected_episode: Union[str, int] = 'latest',
                       source_training_episode: int = None,
                       source_training_episode_reward: float = None) -> str:
    """Create the single start event for one fresh demo rollout.

    ``source_training_episode`` is provenance only.  It deliberately has no
    step length because the rollout being streamed has its own live length.
    """
    data = {
        "session_id": session_id,
        "run_id": run_id,
        "run_index": run_index,
        "total_runs": total_runs,
        "selected_episode": selected_episode
    }

    if source_training_episode is not None:
        data["source_training_episode"] = source_training_episode
    if source_training_episode_reward is not None:
        data["source_training_episode_reward"] = source_training_episode_reward

    return create_websocket_message("demo_started", data)

def create_demo_completed(session_id: str, run_id: str, total_episodes: int,
                         average_reward: float, best_reward: float,
                         episode_rewards: List[float] = None,
                         selected_episode: Union[str, int] = None,
                         training_comparison: Dict[str, Any] = None,
                         outcome: str = None,
                         outcome_reason: str = None,
                         video_path: str = None) -> str:
    """Create demo completed message with enhanced statistics."""
    data = {
        "session_id": session_id,
        "run_id": run_id,
        "total_episodes": total_episodes,
        "average_reward": average_reward,
        "best_reward": best_reward,
        "total_reward": episode_rewards[-1] if episode_rewards else average_reward,
        # The client adds the configured /videos mount to this basename.
        # Paths are intentionally not serialized to avoid duplicate mount segments.
        "video_path": os.path.basename(video_path) if video_path else None,
    }
    
    if episode_rewards:
        data["episode_rewards"] = episode_rewards
    
    if selected_episode is not None:
        data["selected_episode"] = selected_episode
    
    if training_comparison:
        data["training_comparison"] = training_comparison

    if outcome:
        data["outcome"] = outcome
    if outcome_reason:
        data["outcome_reason"] = outcome_reason
    
    return create_websocket_message("demo_completed", data)

def create_chart_config_response(session_id: str, chart_type: str, config: Dict[str, Any]) -> str:
    """Create chart configuration response message."""
    return create_websocket_message("chart_config_response", {
        "session_id": session_id,
        "chart_type": chart_type,
        "config": config
    })

def create_training_export_message(session_id: str, export_data: Dict[str, Any], 
                                  filename: str = None) -> str:
    """Create training data export message."""
    data = {
        "session_id": session_id,
        "export_data": export_data
    }
    
    if filename:
        data["filename"] = filename
        data["download_url"] = f"/api/download/{filename}"
    
    return create_websocket_message("training_export", data)

def parse_chart_config_request(message_data: Dict[str, Any]) -> Dict[str, Any]:
    """Parse chart configuration request from frontend."""
    return {
        "session_id": message_data.get("session_id"),
        "chart_type": message_data.get("chart_type", "rewards"),
        "window_size": message_data.get("window_size", 100),
        "aggregation": message_data.get("aggregation", "moving_average"),
        "update_frequency": message_data.get("update_frequency", "episode")
    }

def create_enhanced_training_update(session_id: str, metrics: Dict[str, Any]) -> str:
    """Create enhanced training update with comprehensive metrics according to BACKEND_DATA_REQUIREMENTS.md"""
    
    # Base required fields
    enhanced_data = {
        "session_id": session_id,
        "episode": metrics.get("episode", 0),
        "total_episodes": metrics.get("total_episodes", 0),
        "current_reward": metrics.get("current_reward", 0.0),
        "average_reward": metrics.get("average_reward", 0.0),
        "best_reward": metrics.get("best_reward", 0.0),
        "progress_percentage": metrics.get("progress_percentage", 0.0),
        "elapsed_time_seconds": metrics.get("elapsed_time_seconds", 0),
        "estimated_time_remaining_seconds": metrics.get("estimated_time_remaining_seconds", 0),
        
        # Enhanced metrics for comprehensive visualization
        "cumulative_reward": metrics.get("cumulative_reward", 0.0),
        "moving_average_reward": metrics.get("moving_average_reward", 0.0),
        "episode_length": metrics.get("episode_length", 0),
        "exploration_steps": metrics.get("exploration_steps"),
        "action_selection_provenance": metrics.get("action_selection_provenance", "unobserved"),
        "exploitation_steps": metrics.get("exploitation_steps"),
        
        # Episodes per second metrics
        "episodes_per_second_current": metrics.get("episodes_per_second_current", 0.0),
        "episodes_per_second_average": metrics.get("episodes_per_second_average", 0.0),
        "last_episode_duration_seconds": metrics.get("last_episode_duration_seconds", 0.0),
    }
    
    # Learning metrics
    if "loss" in metrics and metrics["loss"] is not None:
        enhanced_data["loss"] = metrics["loss"]
    if "epsilon" in metrics and metrics["epsilon"] is not None:
        enhanced_data["epsilon"] = metrics["epsilon"]
    if "learning_rate" in metrics and metrics["learning_rate"] is not None:
        enhanced_data["learning_rate"] = metrics["learning_rate"]
    if "gradient_norm" in metrics and metrics["gradient_norm"] is not None:
        enhanced_data["gradient_norm"] = metrics["gradient_norm"]
    
    # Algorithm-specific metrics
    if "q_values" in metrics and metrics["q_values"] is not None:
        enhanced_data["q_values"] = metrics["q_values"]
    
    if "policy_entropy" in metrics and metrics["policy_entropy"] is not None:
        enhanced_data["policy_entropy"] = metrics["policy_entropy"]
    
    if "actor_loss" in metrics and metrics["actor_loss"] is not None:
        enhanced_data["actor_loss"] = metrics["actor_loss"]
    
    if "critic_loss" in metrics and metrics["critic_loss"] is not None:
        enhanced_data["critic_loss"] = metrics["critic_loss"]
    
    if "value_function_loss" in metrics and metrics["value_function_loss"] is not None:
        enhanced_data["value_function_loss"] = metrics["value_function_loss"]
    
    return create_websocket_message("training_update", enhanced_data)

def serialize_observation(observation: Any) -> Union[list, dict, int, float]:
    """Convert gym observations to JSON-serializable format."""
    if isinstance(observation, np.ndarray):
        return observation.tolist()
    elif isinstance(observation, (int, float, bool)):
        return observation
    elif isinstance(observation, tuple):
        return [serialize_observation(obs) for obs in observation]
    elif isinstance(observation, dict):
        return {key: serialize_observation(value) for key, value in observation.items()}
    else:
        # Fallback for other types
        try:
            return float(observation)
        except (ValueError, TypeError):
            return str(observation)

def serialize_action(action: Any) -> Union[int, float, list]:
    """Convert actions to JSON-serializable format."""
    if isinstance(action, np.ndarray):
        if action.shape == ():
            return action.item()
        return action.tolist()
    elif isinstance(action, (int, float, bool)):
        return action
    else:
        try:
            return float(action)
        except (ValueError, TypeError):
            return str(action)

def serialize_info(info: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize info dictionary to JSON-compatible format."""
    serialized = {}
    for key, value in info.items():
        if isinstance(value, np.ndarray):
            serialized[key] = value.tolist()
        elif isinstance(value, (int, float, bool, str)):
            serialized[key] = value
        elif isinstance(value, dict):
            serialized[key] = serialize_info(value)
        else:
            try:
                serialized[key] = float(value)
            except (ValueError, TypeError):
                serialized[key] = str(value)
    return serialized

def serialize_env_state(observation: Any, action: Any, reward: float, 
                       terminated: bool, truncated: bool, info: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize complete environment state for WebSocket transmission."""
    return {
        "observation": serialize_observation(observation),
        "action": serialize_action(action) if action is not None else None,
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "done": bool(terminated or truncated),
        "info": serialize_info(info),
        "timestamp": datetime.utcnow().isoformat()
    }

def encode_image_to_base64(image: np.ndarray) -> str:
    """Convert numpy image array to base64 string for WebSocket transmission."""
    try:
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # Handle different image shapes
        if len(image.shape) == 3 and image.shape[2] == 3:
            # RGB image
            pil_image = Image.fromarray(image, 'RGB')
        elif len(image.shape) == 3 and image.shape[2] == 4:
            # RGBA image
            pil_image = Image.fromarray(image, 'RGBA')
        elif len(image.shape) == 2:
            # Grayscale image
            pil_image = Image.fromarray(image, 'L')
        else:
            # Try to handle as RGB
            pil_image = Image.fromarray(image)
        
        # Convert to bytes
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        buffer.seek(0)
        
        # Encode to base64
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f"data:image/png;base64,{image_base64}"
    
    except Exception as e:
        logger.error(f"Error encoding image to base64: {e}")
        return ""

def encode_image_to_jpeg_base64(image: np.ndarray, quality: int = 85) -> str:
    """Convert numpy image array to JPEG base64 string for streaming."""
    try:
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # Log original image shape
        logger.debug(f"Encoding image to JPEG base64 - Original shape: {image.shape}, dtype: {image.dtype}")
        
        # Handle different image shapes
        if len(image.shape) == 3 and image.shape[2] == 3:
            # RGB image
            pil_image = Image.fromarray(image, 'RGB')
        elif len(image.shape) == 3 and image.shape[2] == 4:
            # RGBA image - convert to RGB for JPEG
            pil_image = Image.fromarray(image, 'RGBA').convert('RGB')
        elif len(image.shape) == 2:
            # Grayscale image - convert to RGB for consistency
            pil_image = Image.fromarray(image, 'L').convert('RGB')
        else:
            # Try to handle as RGB
            pil_image = Image.fromarray(image).convert('RGB')
        
        # Convert to JPEG bytes
        buffer = io.BytesIO()
        pil_image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        
        # Encode to base64
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        encoded_size = len(image_base64)
        
        logger.debug(f"Image encoded to JPEG base64 - Final size: {encoded_size} bytes, Quality: {quality}")
        
        return f"data:image/jpeg;base64,{image_base64}"
    
    except Exception as e:
        logger.error(f"Error encoding image to JPEG base64: {e}")
        return ""

def validate_hyperparameters(algorithm: str, hyperparams: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize hyperparameters for an algorithm."""
    from training.algorithm_configs import ALGORITHM_CONFIGS, PARAMETER_ALIASES
    
    if algorithm not in ALGORITHM_CONFIGS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    defaults = ALGORITHM_CONFIGS[algorithm].copy()
    validated = {}
    
    # Remove non-hyperparameter fields
    non_param_fields = ['description', 'action_space_type']
    for field in non_param_fields:
        defaults.pop(field, None)
    
    # Apply parameter aliases first
    normalized_hyperparams = {}
    aliases = PARAMETER_ALIASES.get(algorithm, {})
    
    for param, value in hyperparams.items():
        # Check if this parameter has an alias mapping
        if param in aliases:
            actual_param = aliases[param]
            normalized_hyperparams[actual_param] = value
            logger.info(f"Mapped parameter alias '{param}' to '{actual_param}' for algorithm {algorithm}")
        else:
            normalized_hyperparams[param] = value
    
    # Validate and convert each parameter
    for param, value in normalized_hyperparams.items():
        if param == 'seed':
            # SB3 accepts a seed even though it is absent from algorithm presets.
            if value is None:
                validated[param] = None
                continue
            try:
                seed = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError('seed must be an integer in [0, 2**32) or None') from exc
            if isinstance(value, (bool, np.bool_)) or (not isinstance(value, str) and seed != value) or not 0 <= seed < 2**32:
                raise ValueError('seed must be an integer in [0, 2**32) or None')
            validated[param] = seed
        elif param in defaults:
            default_value = defaults[param]
            
            # Type conversion based on default value type
            if isinstance(default_value, bool):
                validated[param] = bool(value)
            elif isinstance(default_value, int):
                validated[param] = int(value)
            elif isinstance(default_value, float):
                validated[param] = float(value)
            elif isinstance(default_value, str):
                validated[param] = str(value)
            else:
                # Keep as is for complex types
                validated[param] = value
        else:
            logger.warning(f"Unknown parameter {param} for algorithm {algorithm}")
    
    # Fill in missing parameters with defaults
    for param, default_value in defaults.items():
        if param not in validated:
            validated[param] = default_value
    
    return validated

def get_action_space_info(action_space: gym.Space) -> Dict[str, Any]:
    """Extract information about the action space."""
    info = {
        "type": type(action_space).__name__,
        "shape": getattr(action_space, 'shape', None),
        "n": getattr(action_space, 'n', None),
        "low": None,
        "high": None,
        "dtype": str(getattr(action_space, 'dtype', None))
    }
    
    if hasattr(action_space, 'low'):
        info["low"] = serialize_observation(action_space.low)
    if hasattr(action_space, 'high'):
        info["high"] = serialize_observation(action_space.high)
    
    return info

def get_observation_space_info(observation_space: gym.Space) -> Dict[str, Any]:
    """Extract information about the observation space."""
    info = {
        "type": type(observation_space).__name__,
        "shape": getattr(observation_space, 'shape', None),
        "n": getattr(observation_space, 'n', None),
        "low": None,
        "high": None,
        "dtype": str(getattr(observation_space, 'dtype', None))
    }
    
    if hasattr(observation_space, 'low'):
        info["low"] = serialize_observation(observation_space.low)
    if hasattr(observation_space, 'high'):
        info["high"] = serialize_observation(observation_space.high)
    
    return info

def calculate_success_rate(rewards: list, threshold: float = 0.0) -> float:
    """Calculate success rate based on reward threshold."""
    if not rewards:
        return 0.0
    
    successful_episodes = sum(1 for reward in rewards if reward >= threshold)
    return successful_episodes / len(rewards)

def create_websocket_message(message_type: str, data: Dict[str, Any],
                           session_id: str = None) -> str:
    """Create standardized WebSocket message with sanitized data."""
    # Sanitize data to handle Infinity, -Infinity, and NaN values
    sanitized_data = sanitize_data_for_json(data)

    message = {
        "type": message_type,
        "timestamp": datetime.utcnow().isoformat(),
        "data": sanitized_data
    }

    if session_id:
        message["session_id"] = session_id

    return json.dumps(message)

def parse_websocket_message(message: str) -> Dict[str, Any]:
    """Parse incoming WebSocket message."""
    try:
        data = json.loads(message)
        return data
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse WebSocket message: {e}")
        raise ValueError(f"Invalid JSON message: {e}")

class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy arrays."""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)
