import logging
from typing import Dict, Any

import numpy as np

from utils.serialization import create_websocket_message
from utils.redis_utils import redis_manager
from app import state

logger = logging.getLogger(__name__)


def handle_received_session_id(session_id: str):
    if not redis_manager.session_id_exists(session_id):
        redis_manager.add_session_id(session_id)
        print(f"\033[32mNew session_id created: {session_id}\033[0m")


async def handle_get_explainable_episode_data(connection_id: str, data: Dict[str, Any]):
    """Handle request for explainable episode data."""
    try:
        session_id = data.get("session_id")
        episode_selection = data.get("episode_selection", "best")

        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        episode_data = state.explainable_ai_handler.replay_episode_with_explanations(
            session_id, episode_selection
        )

        if episode_data:
            response = create_websocket_message("explainable_episode_data", {
                "session_id": session_id,
                "episode_data": episode_data
            })
        else:
            response = create_websocket_message("error", {
                "message": "Could not retrieve episode data. Make sure the model has been trained."
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get explainable episode data: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get explainable episode data: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_explain_action(connection_id: str, data: Dict[str, Any]):
    """Handle request for action explanation."""
    try:
        session_id = data.get("session_id")
        observation = data.get("observation")
        action = data.get("action")

        if not session_id or observation is None:
            raise ValueError("Missing session_id or observation")

        handle_received_session_id(session_id)

        if isinstance(observation, list):
            observation = np.array(observation)

        explanation = state.explainable_ai_handler.explain_action(
            session_id, observation, action
        )

        if not explanation:
            response = create_websocket_message("error", {
                "message": "Could not generate explanation for the given observation and action."
            })
        else:
            response = create_websocket_message("explainable_action_explanation", {
                "session_id": session_id,
                "explanation": explanation,
                "observation": state.explainable_ai_handler._format_observation(observation)
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to explain action: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to explain action: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_get_step_frame(connection_id: str, data: Dict[str, Any]):
    """Handle request for a specific step's frame."""
    try:
        session_id = data.get("session_id")
        episode_id = data.get("episode_id", 0)
        step = data.get("step", 1)

        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        frame_data = state.explainable_ai_handler.get_step_frame(
            session_id, episode_id, step
        )

        if frame_data and not frame_data.get('error'):
            response = create_websocket_message("step_frame", frame_data)
        elif frame_data and frame_data.get('error'):
            response = create_websocket_message("error", {
                "message": frame_data.get('message', f"Could not retrieve frame for step {step}"),
                "max_steps": frame_data.get('max_steps'),
                "requested_step": frame_data.get('requested_step')
            })
        else:
            response = create_websocket_message("error", {
                "message": f"Could not retrieve frame for step {step}"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get step frame: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get step frame: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
