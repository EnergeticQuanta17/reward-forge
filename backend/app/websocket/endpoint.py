import asyncio
import json
import logging
import threading
from typing import Dict, Any, Callable

from fastapi import WebSocket, WebSocketDisconnect

from utils.serialization import parse_websocket_message, create_websocket_message
from app import state
from app.security import WS_READONLY_TYPES, readonly_enabled, token_ok
from app.websocket.handlers import (
    config_queries,
    training,
    demo,
    model_io,
    xrl as xrl_handlers,
    jobs as jobs_handlers,
    reward,
    system,
)

logger = logging.getLogger(__name__)

# Message type → handler function
message_handlers: Dict[str, Callable] = {
    "initialize_session": training.handle_initialize_session,
    "get_environments": config_queries.handle_get_environments,
    "get_algorithms": config_queries.handle_get_algorithms,
    "get_environment_details": config_queries.handle_get_environment_details,
    "get_algorithm_details": config_queries.handle_get_algorithm_details,
    "validate_hyperparameters": config_queries.handle_validate_hyperparameters,
    "get_config_statistics": config_queries.handle_get_config_statistics,
    "create_session": training.handle_create_session,
    "start_training": training.handle_start_training,
    "stop_training": training.handle_stop_training,
    "pause_training": training.handle_pause_training,
    "resume_training": training.handle_resume_training,
    "get_session_status": training.handle_get_session_status,
    "list_sessions": training.handle_list_sessions,
    "save_model": model_io.handle_save_model,
    "save_model_package": model_io.handle_save_model_package,
    "load_model": model_io.handle_load_model,
    "load_model_package": model_io.handle_load_model_package,
    "get_system_status": system.handle_get_system_status,
    "chart_config_request": system.handle_chart_config_request,
    "export_data_request": system.handle_export_data_request,
    "run_demo": demo.handle_run_demo,
    "pause_demo": demo.handle_pause_demo,
    "resume_demo": demo.handle_resume_demo,
    "stop_demo": demo.handle_stop_demo,
    "change_demo_speed": demo.handle_change_demo_speed,
    "seek_to_step": demo.handle_seek_to_step,
    "get_explainable_episode_data": xrl_handlers.handle_get_explainable_episode_data,
    "explain_action": xrl_handlers.handle_explain_action,
    "get_step_frame": xrl_handlers.handle_get_step_frame,
    "create_job": jobs_handlers.handle_create_job,
    "start_watching_job": jobs_handlers.handle_start_watching_job,
    "stop_watching_job": jobs_handlers.handle_stop_watching_job,
    "save_reward_policy": reward.handle_save_reward_policy,
    "load_reward_policy": reward.handle_load_reward_policy,
    "list_reward_policies": reward.handle_list_reward_policies,
    "delete_reward_policy": reward.handle_delete_reward_policy,
    "get_reward_templates": reward.handle_get_reward_templates,
    "load_reward_template": reward.handle_load_reward_template,
}


async def websocket_endpoint(websocket: WebSocket):
    # Token may be given as ?token=... on connect, or via a first {"type":"auth"} message.
    authed = token_ok(websocket.query_params.get("token"))
    connection_id = await state.manager.connect(websocket)

    try:
        while True:
            message = await websocket.receive_text()
            logger.info(f"\033[31mReceived message: {message}\033[0m")

            try:
                data = parse_websocket_message(message)
                message_type = data.get("type")
                message_data = data.get("data", {})

                if message_type == "auth":
                    authed = token_ok((message_data or {}).get("token"))
                    await state.manager.send_message(connection_id, create_websocket_message(
                        "auth_result", {"authenticated": authed or not readonly_enabled()}))
                elif (readonly_enabled() and not authed
                        and message_type not in WS_READONLY_TYPES):
                    await state.manager.send_message(connection_id, create_websocket_message("error", {
                        "message": "Read-only public deployment: owner token required for this action.",
                        "code": "read_only",
                    }))
                elif message_type in message_handlers:
                    await message_handlers[message_type](connection_id, message_data)
                else:
                    error_response = create_websocket_message("error", {
                        "message": f"Unknown message type: {message_type}"
                    })
                    await state.manager.send_message(connection_id, error_response)

            except Exception as e:
                logger.error(f"Error processing message: {e}")
                error_response = create_websocket_message("error", {
                    "message": f"Error processing message: {str(e)}"
                })
                await state.manager.send_message(connection_id, error_response)

    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected: {connection_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        state.manager.disconnect(connection_id)


async def broadcast_job_message(message: str):
    """Broadcast message to all connected WebSocket clients."""
    for connection_id in list(state.manager.active_connections.keys()):
        try:
            await state.manager.send_message(connection_id, message)
        except Exception as e:
            logger.error(f"Error broadcasting to {connection_id}: {e}")


def start_redis_pubsub_listener(loop: asyncio.AbstractEventLoop) -> threading.Thread:
    """Start Redis pub/sub listener in a background thread and return the thread."""

    def _listen():
        pubsub = state.redis_conn.pubsub()
        pubsub.subscribe('job_queue:events')
        logger.info("Redis pub/sub listener started")

        for message in pubsub.listen():
            if message['type'] == 'message':
                try:
                    event = json.loads(message['data'])
                    event_type = event.get('type')
                    job_id = event.get('job_id')
                    data = event.get('data', {})

                    logger.debug(f"Received job event: {event_type} for job {job_id}")

                    if event_type == 'job_started':
                        asyncio.run_coroutine_threadsafe(
                            state.job_queue_manager.on_training_started(job_id, data.get('session_id')),
                            loop
                        )
                    elif event_type == 'job_updated':
                        if state.job_queue_manager and job_id in state.job_queue_manager.jobs:
                            metrics = data.get('metrics', {})
                            asyncio.run_coroutine_threadsafe(
                                state.job_queue_manager.on_training_update(job_id, metrics),
                                loop
                            )
                    elif event_type == 'job_completed':
                        final_metrics = data.get('final_metrics', {})
                        video_path = data.get('video_path')
                        metrics_path = data.get('metrics_path')
                        asyncio.run_coroutine_threadsafe(
                            state.job_queue_manager.on_training_completed(job_id, final_metrics, video_path, metrics_path),
                            loop
                        )
                    elif event_type == 'job_failed':
                        error = data.get('error', 'Unknown error')
                        asyncio.run_coroutine_threadsafe(
                            state.job_queue_manager.on_training_failed(job_id, error),
                            loop
                        )
                except Exception as e:
                    logger.error(f"Error processing Redis pub/sub message: {e}")

    thread = threading.Thread(target=_listen, daemon=True)
    thread.start()
    return thread
