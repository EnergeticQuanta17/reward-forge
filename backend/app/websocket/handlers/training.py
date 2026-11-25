import json
import logging
from typing import Dict, Any

from utils.serialization import (
    create_websocket_message,
    create_training_start_success,
    create_error_message,
)
from utils.redis_utils import redis_manager
from app import state

logger = logging.getLogger(__name__)


def handle_received_session_id(session_id: str):
    """Check if session_id is new and print in green if so."""
    if not redis_manager.session_id_exists(session_id):
        redis_manager.add_session_id(session_id)
        print(f"\033[32mNew session_id created: {session_id}\033[0m")


async def handle_initialize_session(connection_id: str, data: Dict[str, Any]):
    """Handle session initialization from frontend."""
    try:
        session_id = data.get("session_id")

        if not session_id:
            logger.warning("No session_id provided in initialize_session")
            response = create_websocket_message("session_initialized", {
                "success": False,
                "message": "No session_id provided"
            })
            await state.manager.send_message(connection_id, response)
            return

        handle_received_session_id(session_id)
        state.manager.associate_session(session_id, connection_id)

        summary = state.rl_manager.get_session_summary(session_id)
        session_exists = summary is not None
        session_status = summary.get("state", "inactive") if summary else "inactive"

        logger.info(f"Session initialization: {session_id}, exists: {session_exists}, status: {session_status}")

        response = create_websocket_message("session_initialized", {
            "session_id": session_id,
            "session_exists": session_exists,
            "status": session_status,
            "success": True
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to initialize session: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to initialize session: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_create_session(connection_id: str, data: Dict[str, Any]):
    """Handle create training session request."""
    try:
        required_fields = ["environment_id", "algorithm_name", "total_timesteps"]
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")

        # Validate total_timesteps is a positive integer
        try:
            total_timesteps = int(data["total_timesteps"])
            if total_timesteps <= 0 or isinstance(data["total_timesteps"], bool):
                raise ValueError("total_timesteps must be a positive integer")
        except (ValueError, TypeError):
            raise ValueError("total_timesteps must be a positive integer")

        frontend_session_id = data.get("session_id")

        # Respect an explicit episodes value (including 0) rather than the
        # falsy-`or` shortcut that silently swapped 0 for max_episodes.
        _ep = data.get("episodes")
        _max_ep = _ep if _ep is not None else data.get("max_episodes")
        if _max_ep is not None:
            try:
                _max_ep = int(_max_ep)
                if _max_ep <= 0 or isinstance(_ep if _ep is not None else data.get("max_episodes"), bool):
                    raise ValueError("max_episodes must be a positive integer")
            except (ValueError, TypeError):
                raise ValueError("max_episodes must be a positive integer")

        session_id = await state.rl_manager.create_session(
            environment_id=data["environment_id"],
            algorithm_name=data["algorithm_name"],
            hyperparameters=data.get("hyperparameters") or {},
            total_timesteps=total_timesteps,
            max_episodes=_max_ep,
            session_id=frontend_session_id
        )

        state.manager.associate_session(session_id, connection_id)

        response = create_websocket_message("session_created", {
            "session_id": session_id,
            "status": state.rl_manager.get_session_status(session_id)
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to create session: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


def _gpu_default_timesteps(environment_id: str) -> int:
    from training.config_loader import get_config_manager
    cfg = get_config_manager().get_environment(environment_id) or {}
    if not isinstance(cfg, dict):
        cfg = getattr(cfg, "__dict__", {}) or {}
    return int((cfg.get("gpu_backend") or {}).get("default_num_timesteps") or 5_000_000)


async def _start_gpu_training(connection_id, data, session_id, environment_id, algorithm_name, hyperparameters):
    """GPU (Brax-*/Playground-*) envs never run in-process: queue an RQ job for the mjx backend and stream it."""
    import uuid
    from jobs.models import CreateJobRequest
    total = data.get("total_timesteps")
    total = int(total) if total else _gpu_default_timesteps(environment_id)
    session_id = session_id or f"gpu-{uuid.uuid4().hex[:12]}"
    hp = dict(hyperparameters or {})
    req = CreateJobRequest(name=f"{environment_id} (dashboard)", environment=environment_id,
                           algorithm=algorithm_name or "PPO", episodes=int(data.get("episodes") or data.get("max_episodes") or 1),
                           hyperparameters=hp, totalTimesteps=total, seed=data.get("seed"),
                           rewardPolicyId=data.get("reward_policy_id"), tags={"session_id": session_id})
    job = state.job_queue_manager.create_job(req)
    state.job_queue_manager.start_watching_job(job.id, connection_id)
    state.manager.associate_session(session_id, connection_id)
    await state.manager.send_message(connection_id, create_websocket_message("training_start_success", {
        "session_id": session_id, "environment": environment_id, "algorithm": algorithm_name or "PPO",
        "hyperparameters": hp, "job_id": job.id, "backend": "mjx", "total_timesteps": total}))


async def handle_start_training(connection_id: str, data: Dict[str, Any]):
    """Handle start training request."""
    logger.info(f"Received start_training request from connection_id={connection_id} with data={data}")

    session_id = data.get("session_id")
    environment_id = data.get("environment") or data.get("environment_id")
    algorithm_name = data.get("algorithm") or data.get("algorithm_name")
    hyperparameters = data.get("hyperparameters") or {}
    auto_demo = data.get("auto_demo", True)

    if not isinstance(auto_demo, bool):
        error_response = create_error_message(
            session_id=session_id or "unknown",
            error_code="INVALID_AUTO_DEMO",
            message="auto_demo must be a boolean",
        )
        await state.manager.send_message(connection_id, error_response)
        return
    success_threshold = data.get("success_threshold")

    if success_threshold is not None:
        try:
            success_threshold = float(success_threshold)
        except (ValueError, TypeError):
            logger.warning(f"Invalid success_threshold value: {success_threshold}, ignoring")
            success_threshold = None

    # Respect an explicitly-provided episode count, including 0.
    # `data.get("episodes") or ...` used to treat 0 as falsy and silently
    # substitute the max_episodes default (10), so a client/jober asking
    # for 0 episodes would unexpectedly run 10.  Use an explicit None
    # check instead.
    episodes_val = data.get("episodes")
    if episodes_val is None:
        episodes_val = data.get("max_episodes", 10)
    max_episodes = episodes_val

    try:
        if session_id:
            handle_received_session_id(session_id)

        from training.trainer_backends import is_gpu_env
        if is_gpu_env(environment_id):
            await _start_gpu_training(connection_id, data, session_id, environment_id, algorithm_name, hyperparameters)
            return

        session_exists_in_rl_manager = session_id and state.rl_manager.session_exists(session_id)

        need_new_session = False
        if session_exists_in_rl_manager:
            existing_session = state.rl_manager.get_session_status(session_id)
            if isinstance(existing_session, dict):
                existing_env = existing_session.get('environment_id')
                existing_algo = existing_session.get('algorithm_name')

                if (environment_id and environment_id != existing_env) or (algorithm_name and algorithm_name != existing_algo):
                    logger.info(f"Session {session_id} environment/algorithm changed: env {existing_env}->{environment_id}, algo {existing_algo}->{algorithm_name}")
                    logger.info(f"Creating new session for changed configuration")
                    need_new_session = True
                    try:
                        state.rl_manager.delete_session(session_id)
                        logger.info(f"Deleted old session {session_id}")
                    except Exception as cleanup_error:
                        logger.warning(f"Could not cleanup old session {session_id}: {cleanup_error}")
                    session_exists_in_rl_manager = False

        if not session_id or not session_exists_in_rl_manager or need_new_session:
            if session_id and not session_exists_in_rl_manager:
                logger.info(f"Session {session_id} exists in Redis but not in RL manager, creating session from request data")
            else:
                logger.info("No session_id provided, attempting to create session from request data")

            total_timesteps = data.get("total_timesteps")

            if total_timesteps is None:
                total_timesteps = 20000

            if not environment_id or not algorithm_name:
                logger.error(f"Missing required fields for session creation: environment_id={environment_id}, algorithm_name={algorithm_name}")
                raise ValueError("Missing required fields (environment, algorithm) to create session")

            reward_policy_id = data.get("reward_policy_id")

            logger.info(f"Creating session with environment_id={environment_id}, algorithm_name={algorithm_name}, max_episodes={max_episodes}, reward_policy_id={reward_policy_id}")
            session_id = await state.rl_manager.create_session(
                environment_id=environment_id,
                algorithm_name=algorithm_name,
                hyperparameters=hyperparameters,
                total_timesteps=total_timesteps,
                max_episodes=max_episodes,
                session_id=session_id,
                reward_policy_id=reward_policy_id,
                success_threshold=success_threshold
            )
            logger.info(f"Successfully created session {session_id}")

        state.manager.associate_session(session_id, connection_id)
        logger.info(f"Associated session {session_id} with connection {connection_id}")

        async def websocket_handler(message: str):
            try:
                message_data = json.loads(message)
                message_type = message_data.get("type")
                if message_type != "demo_frame":
                    logger.info(f"WebSocket handler sending message(type=\033[32m{message_type}\033[0m) for session_id={session_id}: {message}")
            except (json.JSONDecodeError, KeyError):
                logger.info(f"WebSocket handler sending message for session_id={session_id}: {message}")
            await state.manager.send_message(connection_id, message)

        logger.info(f"Calling rl_manager.start_training for session_id={session_id} with max_episodes={max_episodes}")

        if not state.rl_manager.session_exists(session_id):
            logger.error(f"CRITICAL ERROR: Session {session_id} still doesn't exist after creation attempt")
            raise ValueError(f"Failed to create or find session {session_id}")

        success = await state.rl_manager.start_training(
            session_id, websocket_handler, max_episodes=max_episodes, auto_demo=auto_demo
        )
        logger.info(f"rl_manager.start_training returned {success} for session_id={session_id}")

        if success:
            try:
                session = state.rl_manager.get_session_status(session_id)
                logger.info(f"Got session status: {session}")

                if isinstance(session, dict):
                    env_id = session.get('environment_id', environment_id or 'unknown')
                    algo_name = session.get('algorithm_name', algorithm_name or 'unknown')
                    hyper_params = session.get('hyperparameters', hyperparameters or {})
                else:
                    logger.warning(f"Session status returned non-dict: {type(session)}")
                    env_id = environment_id or 'unknown'
                    algo_name = algorithm_name or 'unknown'
                    hyper_params = hyperparameters or {}

                response = create_training_start_success(
                    session_id=session_id,
                    environment=env_id,
                    algorithm=algo_name,
                    hyperparameters=hyper_params
                )
                logger.info(f"Sending training_start_success for session_id={session_id}")

            except Exception as session_error:
                logger.error(f"Error getting session status: {session_error}")
                response = create_training_start_success(
                    session_id=session_id,
                    environment=environment_id or 'unknown',
                    algorithm=algorithm_name or 'unknown',
                    hyperparameters=hyperparameters or {}
                )
        else:
            response = create_error_message(
                session_id=session_id,
                error_code="TRAINING_START_FAILED",
                message="Failed to start training"
            )
            logger.error(f"Failed to start training for session_id={session_id}")

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Exception in handle_start_training: {e}")

        error_session_id = session_id if session_id else "unknown"

        if "not found" in str(e).lower():
            error_code = "SESSION_NOT_FOUND"
            message = f"Session {error_session_id} could not be found or created"
            retry_possible = True
        elif "required fields" in str(e).lower():
            error_code = "MISSING_PARAMETERS"
            message = "Missing required parameters for session creation"
            retry_possible = True
        else:
            error_code = "TRAINING_SETUP_ERROR"
            message = f"Failed to start training: {str(e)}"
            retry_possible = True

        error_response = create_error_message(
            session_id=error_session_id,
            error_code=error_code,
            message=message,
            details=str(e),
            retry_possible=retry_possible
        )
        await state.manager.send_message(connection_id, error_response)


async def handle_stop_training(connection_id: str, data: Dict[str, Any]):
    """Handle stop training request."""
    try:
        session_id = data.get("session_id")
        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        success = state.rl_manager.stop_training(session_id)

        response = create_websocket_message("training_stop_success", {
            "session_id": session_id,
            "stopped": success
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to stop training: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_pause_training(connection_id: str, data: Dict[str, Any]):
    """Handle pause training request."""
    try:
        session_id = data.get("session_id")
        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        success = state.rl_manager.pause_training(session_id)

        response = create_websocket_message("training_pause_success", {
            "session_id": session_id,
            "paused": success
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to pause training: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_resume_training(connection_id: str, data: Dict[str, Any]):
    """Handle resume training request."""
    try:
        session_id = data.get("session_id")
        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        success = state.rl_manager.resume_training(session_id)

        response = create_websocket_message("training_resume_success", {
            "session_id": session_id,
            "resumed": success
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to resume training: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_get_session_status(connection_id: str, data: Dict[str, Any]):
    """Handle get session status request."""
    try:
        session_id = data.get("session_id")
        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        status = state.rl_manager.get_session_status(session_id)

        response = create_websocket_message("session_status", {
            "session_id": session_id,
            "status": status
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to get session status: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_list_sessions(connection_id: str, data: Dict[str, Any]):
    """Handle list sessions request."""
    try:
        sessions = state.rl_manager.list_sessions()

        response = create_websocket_message("sessions_list", {
            "sessions": sessions
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to list sessions: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
