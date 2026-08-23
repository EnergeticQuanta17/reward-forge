import logging
from typing import Dict, Any

from utils.serialization import create_websocket_message
from jobs.models import CreateJobRequest
from app import state

logger = logging.getLogger(__name__)


async def broadcast_job_message(message: str):
    """Broadcast message to all connected WebSocket clients."""
    for connection_id in list(state.manager.active_connections.keys()):
        try:
            await state.manager.send_message(connection_id, message)
        except Exception as e:
            logger.error(f"Error broadcasting to {connection_id}: {e}")


async def handle_create_job(connection_id: str, data: Dict[str, Any]):
    """Handle create job request via WebSocket."""
    try:
        job_request = CreateJobRequest(**data)
        job = state.job_queue_manager.create_job(job_request)

        await broadcast_job_message(create_websocket_message('job_created', job.to_dict()))

    except Exception as e:
        logger.error(f"Error creating job: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to create job: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_start_watching_job(connection_id: str, data: Dict[str, Any]):
    """Handle start watching job request (for streaming mode switch)."""
    try:
        job_id = data.get('job_id')
        if not job_id:
            raise ValueError("Missing job_id")

        job = state.job_queue_manager.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        state.job_queue_manager.start_watching_job(job_id, connection_id)

        # Send explicit ack
        await state.manager.send_message(connection_id, create_websocket_message('job_watch_started', {
            'job_id': job_id,
            'watching': True
        }))

        if job.sessionId:
            try:
                state.rl_manager.get_session_status(job.sessionId)
                await state.manager.send_message(connection_id, create_websocket_message('training_update', {
                    'session_id': job.sessionId,
                    'job_id': job_id,
                    'episode': job.currentEpisode,
                    'average_reward': job.averageReward,
                    'best_reward': job.bestReward,
                    'elapsed_time_seconds': job.timeElapsed,
                    'estimated_time_remaining_seconds': job.estimatedTimeRemaining
                }))
            except Exception as e:
                logger.warning(f"Could not get session status for job {job_id}: {e}")

        logger.info(f"Connection {connection_id} started watching job {job_id}")

    except Exception as e:
        logger.error(f"Error starting watch for job: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to start watching job: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_stop_watching_job(connection_id: str, data: Dict[str, Any]):
    """Handle stop watching job request (switch back to lightweight mode)."""
    try:
        job_id = data.get('job_id')
        if not job_id:
            raise ValueError("Missing job_id")

        job = state.job_queue_manager.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        state.job_queue_manager.stop_watching_job(job_id, connection_id)

        # Send explicit ack
        await state.manager.send_message(connection_id, create_websocket_message('job_watch_stopped', {
            'job_id': job_id,
            'watching': False
        }))

        logger.info(f"Connection {connection_id} stopped watching job {job_id}")

    except Exception as e:
        logger.error(f"Error stopping watch for job: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to stop watching job: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
