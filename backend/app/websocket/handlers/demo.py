import logging
from datetime import datetime
from typing import Dict, Any

from utils.serialization import create_websocket_message, create_demo_frame
from utils.redis_utils import redis_manager
from app import state

logger = logging.getLogger(__name__)


def handle_received_session_id(session_id: str):
    if not redis_manager.session_id_exists(session_id):
        redis_manager.add_session_id(session_id)
        print(f"\033[32mNew session_id created: {session_id}\033[0m")


async def handle_run_demo(connection_id: str, data: Dict[str, Any]):
    """Handle run demo request with episode selection support."""
    try:
        session_id = data.get("session_id")
        episodes = data.get("episodes", 3)
        fps = data.get("fps", 10.0)
        episode_selection = data.get("episode_selection", "latest")

        if not session_id:
            raise ValueError("Missing session_id")

        try:
            episodes = int(episodes)
            if episodes <= 0 or isinstance(data.get("episodes"), bool):
                raise ValueError("episodes must be a positive integer")
        except (ValueError, TypeError):
            raise ValueError("episodes must be a positive integer")

        try:
            fps = float(fps)
            if fps <= 0 or fps > 60:
                raise ValueError("fps must be between 1 and 60")
        except (ValueError, TypeError):
            raise ValueError("fps must be between 1 and 60")

        handle_received_session_id(session_id)

        async def demo_websocket_handler(message: str):
            await state.manager.send_message(connection_id, message)

        success = await state.rl_manager.run_demo(
            session_id,
            demo_websocket_handler,
            episodes,
            fps,
            episode_selection=episode_selection
        )

        if not success:
            response = create_websocket_message("error", {
                "message": "Failed to start demo"
            })
            await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to run demo: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_pause_demo(connection_id: str, data: Dict[str, Any]):
    """Handle pause demo request."""
    try:
        session_id = data.get("session_id")

        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        success = state.rl_manager.pause_demo(session_id)

        if success:
            response = create_websocket_message("demo_paused", {
                "session_id": session_id,
                "paused_at": datetime.utcnow().isoformat()
            })
        else:
            response = create_websocket_message("error", {
                "message": "Failed to pause demo or demo not active"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to pause demo: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_resume_demo(connection_id: str, data: Dict[str, Any]):
    """Handle resume demo request."""
    try:
        session_id = data.get("session_id")

        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        success = state.rl_manager.resume_demo(session_id)

        if success:
            response = create_websocket_message("demo_resumed", {
                "session_id": session_id,
                "resumed_at": datetime.utcnow().isoformat()
            })
        else:
            response = create_websocket_message("error", {
                "message": "Failed to resume demo or demo not paused"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to resume demo: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_stop_demo(connection_id: str, data: Dict[str, Any]):
    """Handle stop demo request."""
    try:
        session_id = data.get("session_id")

        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        success = state.rl_manager.stop_demo(session_id)

        if success:
            response = create_websocket_message("demo_stopped", {
                "session_id": session_id,
                "stopped_at": datetime.utcnow().isoformat(),
                "reason": "user_requested"
            })
        else:
            response = create_websocket_message("error", {
                "message": "Failed to stop demo or demo not active"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to stop demo: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_change_demo_speed(connection_id: str, data: Dict[str, Any]):
    """Handle change demo speed request."""
    try:
        session_id = data.get("session_id")
        speed = data.get("speed", 1.0)

        if not session_id:
            raise ValueError("Missing session_id")

        # Coerce and validate.  A speed of 0 used to reach
        # `frame_interval / current_speed` in the demo loop and raise
        # ZeroDivisionError, killing the demo thread; a negative speed
        # made time.sleep() raise ValueError; a non-numeric value raised
        # TypeError.  Reject those up front instead of crashing playback.
        try:
            speed = float(speed)
        except (TypeError, ValueError):
            raise ValueError("speed must be a number")
        if not (0 < speed <= 16):
            raise ValueError("speed must be a positive number (e.g. 0.25–16)")

        handle_received_session_id(session_id)

        success = state.rl_manager.change_demo_speed(session_id, speed)

        if success:
            response = create_websocket_message("demo_speed_changed", {
                "session_id": session_id,
                "new_speed": speed,
                "fps": 10.0 * speed
            })
        else:
            response = create_websocket_message("error", {
                "message": "Failed to change demo speed or demo not active"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to change demo speed: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_seek_to_step(connection_id: str, data: Dict[str, Any]):
    """Handle seek to step request for timeline scrubbing."""
    try:
        from rendering.frame_cache import get_frame_cache

        session_id = data.get("session_id")
        target_step = data.get("step")

        if not session_id or target_step is None:
            raise ValueError("Missing session_id or step")

        handle_received_session_id(session_id)

        frame_cache = get_frame_cache()
        cached_frame = frame_cache.get_frame(session_id, target_step)

        if cached_frame:
            frame_message = create_demo_frame(
                session_id=session_id,
                frame_data=cached_frame.frame_data,
                episode=cached_frame.episode,
                step=cached_frame.step,
                reward=cached_frame.reward,
                total_reward=cached_frame.total_reward,
                done=cached_frame.done,
                extra_data={"seeked": True}
            )
            await state.manager.send_message(connection_id, frame_message)
            logger.info(f"Seeked to step {target_step} for session {session_id}")
        else:
            nearest = frame_cache.get_nearest_frame(session_id, target_step)

            if nearest:
                actual_step, cached_frame = nearest

                frame_message = create_demo_frame(
                    session_id=session_id,
                    frame_data=cached_frame.frame_data,
                    episode=cached_frame.episode,
                    step=cached_frame.step,
                    reward=cached_frame.reward,
                    total_reward=cached_frame.total_reward,
                    done=cached_frame.done,
                    extra_data={"seeked": True, "nearest_to": target_step}
                )
                await state.manager.send_message(connection_id, frame_message)
                logger.info(f"Seeked to nearest step {actual_step} (target was {target_step}) for session {session_id}")
            else:
                error_response = create_websocket_message("error", {
                    "message": f"No cached frames available for seeking. Step {target_step} not found."
                })
                await state.manager.send_message(connection_id, error_response)
                logger.warning(f"No frames available for seeking in session {session_id}")

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to seek to step: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
        logger.error(f"Error seeking to step: {e}")
