import os
import warnings

# Force headless operation before any imports that might trigger pygame
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
# Disable any X11 display to prevent GUI initialization
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']

import asyncio
import json
import logging
from typing import Dict, Any, Set
from datetime import datetime
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uuid

# Suppress pygame pkg_resources deprecation warning
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)

from rl_manager import RLManager
from config import ALLOWED_ORIGINS, ALLOWED_ORIGIN_REGEX, WEBSOCKET_HOST, WEBSOCKET_PORT, MAX_CONCURRENT_SESSIONS, VIDEO_SAVE_PATH
from utils.monitoring import setup_logging
from utils.serialization import (
    parse_websocket_message, create_websocket_message,
    create_training_start_success, create_error_message
)
from utils.redis_utils import redis_manager
from utils.xrl_mock import list_episodes as xrl_list_episodes, generate_episode as xrl_generate_episode
from models.xrl import EpisodeData, EpisodeSummary, TimelineStep
from config_loader import get_config_manager
from explainable_ai_handler import ExplainableAIHandler
from redis import Redis
from job_models import Job, CreateJobRequest, JobStatus, JobPriority
from job_queue_manager import JobQueueManager
import threading
from reward_policy_manager import get_reward_policy_manager, RewardPolicy, RewardRule
from reward_templates import create_template, get_available_templates


# Setup logging with detailed format (file, line, function)
def setup_detailed_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | %(funcName)s | %(message)s',
    )

setup_detailed_logging()
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RL Playground Backend",
    description="Reinforcement Learning Training Backend with WebSocket Support",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Create directories for static files if they don't exist
print("VIDEO SAVE_PATH:", VIDEO_SAVE_PATH)
os.makedirs(VIDEO_SAVE_PATH, exist_ok=True)
os.makedirs("./metrics", exist_ok=True)

# Mount static files for video and metrics serving
app.mount("/videos", StaticFiles(directory=VIDEO_SAVE_PATH), name="videos")
app.mount("/metrics", StaticFiles(directory="./metrics"), name="metrics")

# Initialize RL Manager
rl_manager = RLManager(max_concurrent_sessions=MAX_CONCURRENT_SESSIONS)

# Initialize Explainable AI Handler
explainable_ai_handler = ExplainableAIHandler(rl_manager)

# Initialize Redis connection for job queue
redis_conn = Redis(host='localhost', port=6379, db=0, decode_responses=False)

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.session_connections: Dict[str, str] = {}  # session_id -> connection_id
    
    async def connect(self, websocket: WebSocket) -> str:
        await websocket.accept()
        connection_id = str(uuid.uuid4())
        self.active_connections[connection_id] = websocket
        logger.info(f"\033[32mWebSocket connected: {connection_id}\033[0m")
        return connection_id
    
    def disconnect(self, connection_id: str):
        if connection_id in self.active_connections:
            del self.active_connections[connection_id]
        
        # Remove session association
        session_to_remove = None
        for session_id, conn_id in self.session_connections.items():
            if conn_id == connection_id:
                session_to_remove = session_id
                break
        
        if session_to_remove:
            del self.session_connections[session_to_remove]
            rl_manager.unregister_websocket_handler(session_to_remove)
        
        logger.info(f"WebSocket disconnected: {connection_id}")
    
    async def send_message(self, connection_id: str, message: str):
        if connection_id in self.active_connections:
            websocket = self.active_connections[connection_id]
            # Only log if message does not contain "demo_frame"
            # try:
            #     message_data = json.loads(message)
            #     message_type = message_data.get("type")
            #     if message_type != "demo_frame":
            #         logger.info(f"\033[31mSending message to {connection_id}: {message}\033[0m")
            # except Exception:
            #     # If parsing fails, log anyway
            #     logger.info(f"\033[31mSending message to {connection_id}: {message}\033[0m")
            await websocket.send_text(message)
    
    def associate_session(self, session_id: str, connection_id: str):
        self.session_connections[session_id] = connection_id

manager = ConnectionManager()

# Broadcast callback for job queue manager
async def broadcast_job_message(message: str):
    '''Broadcast message to all connected WebSocket clients.'''
    for connection_id in list(manager.active_connections.keys()):
        try:
            await manager.send_message(connection_id, message)
        except Exception as e:
            logger.error(f"Error broadcasting to {connection_id}: {e}")

# Initialize Job Queue Manager
job_queue_manager = JobQueueManager(
    rl_manager=rl_manager,
    redis_conn=redis_conn,
    max_concurrent=3,  # Default max concurrent jobs
    broadcast_callback=broadcast_job_message
)

logger.info("Job Queue Manager initialized")

# Redis pub/sub listener for job events from workers
def redis_pubsub_listener(loop):
    '''Listen for job events published by RQ workers and broadcast via WebSocket.'''
    pubsub = redis_conn.pubsub()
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

                # Handle different event types
                if event_type == 'job_started':
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_started(job_id, data.get('session_id')),
                        loop
                    )
                elif event_type == 'job_updated':
                    metrics = data.get('metrics', {})
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_update(job_id, metrics),
                        loop
                    )
                elif event_type == 'job_completed':
                    final_metrics = data.get('final_metrics', {})
                    video_path = data.get('video_path')
                    metrics_path = data.get('metrics_path')
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_completed(job_id, final_metrics, video_path, metrics_path),
                        loop
                    )
                elif event_type == 'job_failed':
                    error = data.get('error', 'Unknown error')
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_failed(job_id, error),
                        loop
                    )
            except Exception as e:
                logger.error(f"Error processing Redis pub/sub message: {e}")


# Helper function to handle session_id received from websocket
def handle_received_session_id(session_id: str):
    """Check if session_id is new and print in green if so."""
    if not redis_manager.session_id_exists(session_id):
        redis_manager.add_session_id(session_id)
        print(f"\033[32mNew session_id created: {session_id}\033[0m")

# WebSocket message handlers
class MessageHandler:
    
    @staticmethod
    async def handle_get_environments(connection_id: str, data: Dict[str, Any]):
        """Handle get environments request with dynamic configuration loading."""
        try:
            config_manager = get_config_manager()
            
            # Get filters from request data
            category_filter = data.get("category")
            tags_filter = data.get("tags")
            difficulty_filter = data.get("difficulty")
            search_query = data.get("search")
            
            # Get filtered environments
            if search_query:
                environments = config_manager.search_environments(search_query)
            else:
                environments = config_manager.list_environments(
                    category=category_filter,
                    tags=tags_filter,
                    difficulty=difficulty_filter
                )
            
            # Get categories with environment counts
            categories = config_manager.get_environment_categories()
            
            # Get statistics
            stats = config_manager.get_statistics()
            
            response = create_websocket_message("environments_list", {
                "environments": environments,
                "categories": categories,
                "statistics": stats['environments'],
                "total_count": len(environments),
                "filters_applied": {
                    "category": category_filter,
                    "tags": tags_filter,
                    "difficulty": difficulty_filter,
                    "search": search_query
                }
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            logger.error(f"Failed to get environments: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get environments: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_get_algorithms(connection_id: str, data: Dict[str, Any]):
        """Handle get algorithms request with dynamic configuration loading."""
        try:
            config_manager = get_config_manager()
            
            # Get filters from request data
            category_filter = data.get("category")
            action_space_filter = data.get("action_space_type")
            tags_filter = data.get("tags")
            search_query = data.get("search")
            environment_id = data.get("environment_id")  # For compatibility filtering
            
            # Get filtered algorithms
            if search_query:
                algorithms = config_manager.search_algorithms(search_query)
            elif environment_id:
                algorithms = config_manager.get_compatible_algorithms(environment_id)
            else:
                algorithms = config_manager.list_algorithms(
                    category=category_filter,
                    action_space_type=action_space_filter,
                    tags=tags_filter
                )
            
            # Get statistics
            stats = config_manager.get_statistics()
            
            response = create_websocket_message("algorithms_list", {
                "algorithms": algorithms,
                "statistics": stats['algorithms'],
                "total_count": len(algorithms),
                "filters_applied": {
                    "category": category_filter,
                    "action_space_type": action_space_filter,
                    "tags": tags_filter,
                    "search": search_query,
                    "environment_id": environment_id
                }
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            logger.error(f"Failed to get algorithms: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get algorithms: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_create_session(connection_id: str, data: Dict[str, Any]):
        """Handle create training session request."""
        try:
            required_fields = ["environment_id", "algorithm_name", "total_timesteps"]
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"Missing required field: {field}")
            
            # Get session_id from data if provided, otherwise let create_session generate one
            frontend_session_id = data.get("session_id")
            
            session_id = await rl_manager.create_session(
                environment_id=data["environment_id"],
                algorithm_name=data["algorithm_name"],
                hyperparameters=data.get("hyperparameters", {}),
                total_timesteps=data["total_timesteps"],
                max_episodes=data.get("episodes") or data.get("max_episodes"),
                session_id=frontend_session_id
            )
            
            # Associate session with connection
            manager.associate_session(session_id, connection_id)
            
            response = create_websocket_message("session_created", {
                "session_id": session_id,
                "status": rl_manager.get_session_status(session_id)
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to create session: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_start_training(connection_id: str, data: Dict[str, Any]):
        """Handle start training request."""
        logger.info(f"Received start_training request from connection_id={connection_id} with data={data}")
        
        # Initialize variables to avoid reference errors later
        session_id = data.get("session_id")
        environment_id = data.get("environment") or data.get("environment_id")
        algorithm_name = data.get("algorithm") or data.get("algorithm_name")
        hyperparameters = data.get("hyperparameters", {})
        success_threshold = data.get("success_threshold")
        
        # Convert success_threshold to float if present
        if success_threshold is not None:
            try:
                success_threshold = float(success_threshold)
            except (ValueError, TypeError):
                logger.warning(f"Invalid success_threshold value: {success_threshold}, ignoring")
                success_threshold = None

        # Initialize max_episodes early so it's available for both new and existing sessions
        max_episodes = data.get("episodes") or data.get("max_episodes", 10)

        try:
            # Check if session_id is provided and handle it
            if session_id:
                handle_received_session_id(session_id)

            # Check if session exists in RL manager (even if session_id is provided)
            session_exists_in_rl_manager = session_id and rl_manager.session_exists(session_id)

            # If session exists, check if environment or algorithm has changed
            need_new_session = False
            if session_exists_in_rl_manager:
                existing_session = rl_manager.get_session_status(session_id)
                if isinstance(existing_session, dict):
                    existing_env = existing_session.get('environment_id')
                    existing_algo = existing_session.get('algorithm_name')

                    # If environment or algorithm changed, we need a new session
                    if (environment_id and environment_id != existing_env) or (algorithm_name and algorithm_name != existing_algo):
                        logger.info(f"Session {session_id} environment/algorithm changed: env {existing_env}->{environment_id}, algo {existing_algo}->{algorithm_name}")
                        logger.info(f"Creating new session for changed configuration")
                        need_new_session = True
                        # Clean up old session
                        try:
                            rl_manager.delete_session(session_id)
                            logger.info(f"Deleted old session {session_id}")
                        except Exception as cleanup_error:
                            logger.warning(f"Could not cleanup old session {session_id}: {cleanup_error}")
                        session_exists_in_rl_manager = False  # Treat as if session doesn't exist

            # If no session_id provided OR session doesn't exist in RL manager OR environment/algorithm changed, create session from provided data
            if not session_id or not session_exists_in_rl_manager or need_new_session:
                if session_id and not session_exists_in_rl_manager:
                    logger.info(f"Session {session_id} exists in Redis but not in RL manager, creating session from request data")
                else:
                    logger.info("No session_id provided, attempting to create session from request data")

                # Get total_timesteps for new session creation
                total_timesteps = data.get("total_timesteps")
                
                # If no timesteps specified, use default
                if total_timesteps is None:
                    total_timesteps = 20000  # Will be overridden if max_episodes is used
                
                if not environment_id or not algorithm_name:
                    logger.error(f"Missing required fields for session creation: environment_id={environment_id}, algorithm_name={algorithm_name}")
                    raise ValueError("Missing required fields (environment, algorithm) to create session")
                
                # Get reward_policy_id if provided
                reward_policy_id = data.get("reward_policy_id")

                logger.info(f"Creating session with environment_id={environment_id}, algorithm_name={algorithm_name}, max_episodes={max_episodes}, reward_policy_id={reward_policy_id}")
                session_id = await rl_manager.create_session(
                    environment_id=environment_id,
                    algorithm_name=algorithm_name,
                    hyperparameters=hyperparameters,
                    total_timesteps=total_timesteps,
                    max_episodes=max_episodes,
                    session_id=session_id,  # Pass the frontend session_id (could be None)
                    reward_policy_id=reward_policy_id,  # Pass custom reward policy ID
                    success_threshold=success_threshold
                )
                logger.info(f"Successfully created session {session_id}")
            
            # Associate session with connection (for both new and existing sessions)
            manager.associate_session(session_id, connection_id)
            logger.info(f"Associated session {session_id} with connection {connection_id}")

            # Create WebSocket handler for this session
            async def websocket_handler(message: str):
                # Parse message to check type and suppress logging for demo_frame messages
                try:
                    message_data = json.loads(message)
                    message_type = message_data.get("type")
                    if message_type != "demo_frame":
                        logger.info(f"WebSocket handler sending message(type=\033[32m{message_type}\033[0m) for session_id={session_id}: {message}")
                except (json.JSONDecodeError, KeyError):
                    # If parsing fails, log the message anyway
                    logger.info(f"WebSocket handler sending message for session_id={session_id}: {message}")
                await manager.send_message(connection_id, message)

            logger.info(f"Calling rl_manager.start_training for session_id={session_id} with max_episodes={max_episodes}")

            # Double-check session exists before starting training
            if not rl_manager.session_exists(session_id):
                logger.error(f"CRITICAL ERROR: Session {session_id} still doesn't exist after creation attempt")
                raise ValueError(f"Failed to create or find session {session_id}")

            success = await rl_manager.start_training(session_id, websocket_handler, max_episodes=max_episodes)
            logger.info(f"rl_manager.start_training returned {success} for session_id={session_id}")

            if success:
                # Get session details for response
                try:
                    session = rl_manager.get_session_status(session_id)
                    logger.info(f"Got session status: {session}")
                    
                    # Handle case where session might not be a dict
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
                    # Fallback response with available data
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

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Exception in handle_start_training: {e}")
            
            # Get the session_id for error reporting if available
            error_session_id = session_id if 'session_id' in locals() else "unknown"
            
            # Provide more specific error messaging based on the error type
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
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_stop_training(connection_id: str, data: Dict[str, Any]):
        """Handle stop training request."""
        try:
            session_id = data.get("session_id")
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            success = rl_manager.stop_training(session_id)
            
            response = create_websocket_message("training_stop_success", {
                "session_id": session_id,
                "stopped": success
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to stop training: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_pause_training(connection_id: str, data: Dict[str, Any]):
        """Handle pause training request."""
        try:
            session_id = data.get("session_id")
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            success = rl_manager.pause_training(session_id)
            
            response = create_websocket_message("training_pause_success", {
                "session_id": session_id,
                "paused": success
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to pause training: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_resume_training(connection_id: str, data: Dict[str, Any]):
        """Handle resume training request."""
        try:
            session_id = data.get("session_id")
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            success = rl_manager.resume_training(session_id)
            
            response = create_websocket_message("training_resume_success", {
                "session_id": session_id,
                "resumed": success
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to resume training: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_get_session_status(connection_id: str, data: Dict[str, Any]):
        """Handle get session status request."""
        try:
            session_id = data.get("session_id")
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            status = rl_manager.get_session_status(session_id)
            
            response = create_websocket_message("session_status", {
                "session_id": session_id,
                "status": status
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to get session status: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_save_model(connection_id: str, data: Dict[str, Any]):
        """Handle save model request."""
        try:
            session_id = data.get("session_id")
            model_name = data.get("model_name")
            
            if not session_id or not model_name:
                raise ValueError("Missing session_id or model_name")
            
            handle_received_session_id(session_id)
            
            filepath = rl_manager.save_model(session_id, model_name)
            
            response = create_websocket_message("model_saved", {
                "session_id": session_id,
                "model_name": model_name,
                "filepath": filepath
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to save model: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_save_model_package(connection_id: str, data: Dict[str, Any]):
        """Handle save model package request."""
        try:
            session_id = data.get("session_id")
            model_name = data.get("model_name")
            
            if not session_id or not model_name:
                raise ValueError("Missing session_id or model_name")
            
            handle_received_session_id(session_id)
            
            zip_filepath = rl_manager.save_model_package(session_id, model_name)
            
            # Read the ZIP file and encode as base64 for transmission
            import base64
            with open(zip_filepath, "rb") as f:
                zip_data = base64.b64encode(f.read()).decode('utf-8')
            
            response = create_websocket_message("model_package_saved", {
                "session_id": session_id,
                "model_name": model_name,
                "zip_filepath": zip_filepath,
                "zip_filename": os.path.basename(zip_filepath),
                "zip_data": zip_data
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to save model package: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_load_model_package(connection_id: str, data: Dict[str, Any]):
        """Handle load model package request."""
        try:
            filename = data.get("filename")
            zip_data = data.get("zip_data")
            
            if not filename or not zip_data:
                raise ValueError("Missing filename or zip_data")
            
            # Decode base64 data
            import base64
            zip_bytes = base64.b64decode(zip_data)
            
            # Save uploaded file temporarily
            temp_zip_path = f"./models/uploaded_{filename}"
            os.makedirs("./models", exist_ok=True)
            
            with open(temp_zip_path, "wb") as f:
                f.write(zip_bytes)
            
            # Load the model package
            session_id = rl_manager.load_model_package(temp_zip_path)
            
            response = create_websocket_message("model_loaded", {
                "session_id": session_id,
                "filename": filename,
                "config": rl_manager.get_model_config(session_id)
            })
            
            await manager.send_message(connection_id, response)
            
            # Clean up temporary file
            try:
                os.remove(temp_zip_path)
            except:
                pass
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to load model package: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_load_model(connection_id: str, data: Dict[str, Any]):
        """Handle load model request."""
        try:
            filepath = data.get("filepath")
            environment_id = data.get("environment_id")
            
            if not filepath or not environment_id:
                raise ValueError("Missing filepath or environment_id")
            
            session_id = rl_manager.load_model(filepath, environment_id)
            
            # Associate session with connection
            manager.associate_session(session_id, connection_id)
            
            response = create_websocket_message("model_loaded", {
                "session_id": session_id,
                "filepath": filepath,
                "environment_id": environment_id
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to load model: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_list_sessions(connection_id: str, data: Dict[str, Any]):
        """Handle list sessions request."""
        try:
            sessions = rl_manager.list_sessions()
            
            response = create_websocket_message("sessions_list", {
                "sessions": sessions
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to list sessions: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_get_system_status(connection_id: str, data: Dict[str, Any]):
        """Handle get system status request."""
        try:
            status = rl_manager.get_system_status()
            
            response = create_websocket_message("system_status", {
                "status": status
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to get system status: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_run_demo(connection_id: str, data: Dict[str, Any]):
        """Handle run demo request with episode selection support."""
        try:
            session_id = data.get("session_id")
            episodes = data.get("episodes", 3)
            fps = data.get("fps", 10.0)
            episode_selection = data.get("episode_selection", "latest")
            
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            # Create WebSocket handler for demo updates
            async def demo_websocket_handler(message: str):
                await manager.send_message(connection_id, message)
            
            success = await rl_manager.run_demo(
                session_id, 
                demo_websocket_handler, 
                episodes, 
                fps,
                episode_selection=episode_selection
            )
            
            if success:
                response = create_websocket_message("demo_start_success", {
                    "session_id": session_id,
                    "episodes": episodes,
                    "fps": fps,
                    "episode_selection": episode_selection
                })
            else:
                response = create_websocket_message("error", {
                    "message": "Failed to start demo"
                })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to run demo: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_pause_demo(connection_id: str, data: Dict[str, Any]):
        """Handle pause demo request."""
        try:
            session_id = data.get("session_id")
            
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            success = rl_manager.pause_demo(session_id)
            
            if success:
                response = create_websocket_message("demo_paused", {
                    "session_id": session_id,
                    "paused_at": datetime.utcnow().isoformat()
                })
            else:
                response = create_websocket_message("error", {
                    "message": "Failed to pause demo or demo not active"
                })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to pause demo: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_resume_demo(connection_id: str, data: Dict[str, Any]):
        """Handle resume demo request."""
        try:
            session_id = data.get("session_id")
            
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            success = rl_manager.resume_demo(session_id)
            
            if success:
                response = create_websocket_message("demo_resumed", {
                    "session_id": session_id,
                    "resumed_at": datetime.utcnow().isoformat()
                })
            else:
                response = create_websocket_message("error", {
                    "message": "Failed to resume demo or demo not paused"
                })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to resume demo: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_stop_demo(connection_id: str, data: Dict[str, Any]):
        """Handle stop demo request."""
        try:
            session_id = data.get("session_id")
            
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            success = rl_manager.stop_demo(session_id)
            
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
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to stop demo: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_change_demo_speed(connection_id: str, data: Dict[str, Any]):
        """Handle change demo speed request."""
        try:
            session_id = data.get("session_id")
            speed = data.get("speed", 1.0)
            
            if not session_id:
                raise ValueError("Missing session_id")
            
            handle_received_session_id(session_id)
            
            success = rl_manager.change_demo_speed(session_id, speed)
            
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
            
            await manager.send_message(connection_id, response)

        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to change demo speed: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_seek_to_step(connection_id: str, data: Dict[str, Any]):
        """Handle seek to step request for timeline scrubbing."""
        try:
            from frame_cache import get_frame_cache
            from utils.serialization import create_demo_frame

            session_id = data.get("session_id")
            target_step = data.get("step")

            if not session_id or target_step is None:
                raise ValueError("Missing session_id or step")

            handle_received_session_id(session_id)

            # Get frame from cache
            frame_cache = get_frame_cache()
            cached_frame = frame_cache.get_frame(session_id, target_step)

            if cached_frame:
                # Send cached frame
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
                await manager.send_message(connection_id, frame_message)

                logger.info(f"Seeked to step {target_step} for session {session_id}")
            else:
                # Try to find nearest frame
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
                    await manager.send_message(connection_id, frame_message)

                    logger.info(f"Seeked to nearest step {actual_step} (target was {target_step}) for session {session_id}")
                else:
                    # No frames cached
                    error_response = create_websocket_message("error", {
                        "message": f"No cached frames available for seeking. Step {target_step} not found."
                    })
                    await manager.send_message(connection_id, error_response)
                    logger.warning(f"No frames available for seeking in session {session_id}")

        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to seek to step: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
            logger.error(f"Error seeking to step: {e}")

    @staticmethod
    async def handle_chart_config_request(connection_id: str, data: Dict[str, Any]):
        """Handle chart configuration request."""
        try:
            session_id = data.get("session_id")
            chart_type = data.get("chart_type")
            config_params = data.get("config", {})
            
            if not session_id or not chart_type:
                raise ValueError("Missing session_id or chart_type")
            
            handle_received_session_id(session_id)
            
            # Get chart configuration from RL manager
            chart_config = rl_manager.handle_chart_config_request(
                session_id, chart_type, config_params
            )
            
            response = create_websocket_message("chart_config_response", {
                "session_id": session_id,
                "chart_type": chart_type,
                "config": chart_config
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            error_response = create_websocket_message("error", {
                "message": f"Failed to get chart configuration: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_get_environment_details(connection_id: str, data: Dict[str, Any]):
        """Handle request for detailed environment information."""
        try:
            env_id = data.get("environment_id")
            if not env_id:
                raise ValueError("Missing environment_id")
            
            config_manager = get_config_manager()
            env_config = config_manager.get_environment(env_id)
            
            if not env_config:
                raise ValueError(f"Environment {env_id} not found")
            
            # Get compatible algorithms
            compatible_algorithms = config_manager.get_compatible_algorithms(env_id)
            
            response = create_websocket_message("environment_details", {
                "environment": env_config,
                "compatible_algorithms": compatible_algorithms
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            logger.error(f"Failed to get environment details: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get environment details: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_get_algorithm_details(connection_id: str, data: Dict[str, Any]):
        """Handle request for detailed algorithm information."""
        try:
            algo_id = data.get("algorithm_id")
            env_id = data.get("environment_id")  # Optional, for hyperparameter recommendations
            
            if not algo_id:
                raise ValueError("Missing algorithm_id")
            
            config_manager = get_config_manager()
            algo_config = config_manager.get_algorithm(algo_id)
            
            if not algo_config:
                raise ValueError(f"Algorithm {algo_id} not found")
            
            # Get recommended hyperparameters if environment is specified
            recommended_hyperparams = {}
            if env_id:
                recommended_hyperparams = config_manager.get_recommended_hyperparameters(algo_id, env_id)
            
            response = create_websocket_message("algorithm_details", {
                "algorithm": algo_config,
                "recommended_hyperparameters": recommended_hyperparams,
                "environment_id": env_id
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            logger.error(f"Failed to get algorithm details: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get algorithm details: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_validate_hyperparameters(connection_id: str, data: Dict[str, Any]):
        """Handle hyperparameter validation request."""
        try:
            algo_id = data.get("algorithm_id")
            hyperparams = data.get("hyperparameters", {})
            
            if not algo_id:
                raise ValueError("Missing algorithm_id")
            
            config_manager = get_config_manager()
            validation_result = config_manager.validate_hyperparameters(algo_id, hyperparams)
            
            response = create_websocket_message("hyperparameter_validation", {
                "algorithm_id": algo_id,
                "is_valid": validation_result.is_valid,
                "errors": validation_result.errors,
                "warnings": validation_result.warnings,
                "validated_hyperparameters": hyperparams
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            logger.error(f"Failed to validate hyperparameters: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to validate hyperparameters: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)
    
    @staticmethod
    async def handle_get_config_statistics(connection_id: str, data: Dict[str, Any]):
        """Handle request for configuration statistics."""
        try:
            config_manager = get_config_manager()
            stats = config_manager.get_statistics()
            
            response = create_websocket_message("config_statistics", {
                "statistics": stats,
                "timestamp": datetime.utcnow().isoformat()
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            logger.error(f"Failed to get config statistics: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get config statistics: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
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
                await manager.send_message(connection_id, response)
                return
            
            # Handle the received session ID
            handle_received_session_id(session_id)
            
            # Associate session with connection
            manager.associate_session(session_id, connection_id)
            
            # Check if session exists in RL manager
            session_exists = rl_manager.session_exists(session_id)
            session_status = rl_manager.get_session_status(session_id) if session_exists else "inactive"
            
            logger.info(f"Session initialization: {session_id}, exists: {session_exists}, status: {session_status}")
            
            response = create_websocket_message("session_initialized", {
                "session_id": session_id,
                "session_exists": session_exists,
                "status": session_status,
                "success": True
            })
            
            await manager.send_message(connection_id, response)
            
        except Exception as e:
            logger.error(f"Failed to initialize session: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to initialize session: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_export_data_request(connection_id: str, data: Dict[str, Any]):
        """Handle request for exporting training data."""
        try:
            session_id = data.get("session_id")
            export_format = data.get("format", "json")  # json, csv, pickle
            data_types = data.get("data_types", ["training_metrics", "model_params"])

            if not session_id:
                raise ValueError("Missing session_id")

            handle_received_session_id(session_id)

            # Export data from RL manager
            export_data = rl_manager.export_training_data(
                session_id, export_format
            )

            response = create_websocket_message("export_data_response", {
                "session_id": session_id,
                "format": export_format,
                "data_types": data_types,
                "export_data": export_data,
                "timestamp": datetime.utcnow().isoformat()
            })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to export data: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to export data: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_get_explainable_episode_data(connection_id: str, data: Dict[str, Any]):
        """Handle request for explainable episode data."""
        try:
            session_id = data.get("session_id")
            episode_selection = data.get("episode_selection", "best")

            if not session_id:
                raise ValueError("Missing session_id")

            handle_received_session_id(session_id)

            # Get episode replay data with explanations
            episode_data = explainable_ai_handler.replay_episode_with_explanations(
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

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to get explainable episode data: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get explainable episode data: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_explain_action(connection_id: str, data: Dict[str, Any]):
        """Handle request for action explanation."""
        try:
            session_id = data.get("session_id")
            observation = data.get("observation")
            action = data.get("action")

            if not session_id or observation is None:
                raise ValueError("Missing session_id or observation")

            handle_received_session_id(session_id)

            # Convert observation to numpy array if needed
            import numpy as np
            if isinstance(observation, list):
                observation = np.array(observation)

            # Get action explanation
            explanation = explainable_ai_handler.explain_action(
                session_id, observation, action
            )

            response = create_websocket_message("explainable_action_explanation", {
                "session_id": session_id,
                "explanation": explanation,
                "observation": explainable_ai_handler._format_observation(observation)
            })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to explain action: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to explain action: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_get_step_frame(connection_id: str, data: Dict[str, Any]):
        """Handle request for a specific step's frame."""
        try:
            session_id = data.get("session_id")
            episode_id = data.get("episode_id", 0)
            step = data.get("step", 1)

            if not session_id:
                raise ValueError("Missing session_id")

            handle_received_session_id(session_id)

            # Get frame for the specific step
            frame_data = explainable_ai_handler.get_step_frame(
                session_id, episode_id, step
            )

            if frame_data and not frame_data.get('error'):
                response = create_websocket_message("step_frame", frame_data)
            elif frame_data and frame_data.get('error'):
                # Frame data contains error information
                response = create_websocket_message("error", {
                    "message": frame_data.get('message', f"Could not retrieve frame for step {step}"),
                    "max_steps": frame_data.get('max_steps'),
                    "requested_step": frame_data.get('requested_step')
                })
            else:
                response = create_websocket_message("error", {
                    "message": f"Could not retrieve frame for step {step}"
                })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to get step frame: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get step frame: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_create_job(connection_id: str, data: Dict[str, Any]):
        '''Handle create job request via WebSocket.'''
        try:
            job_request = CreateJobRequest(**data)
            job = job_queue_manager.create_job(job_request)

            # Broadcast to all clients
            await broadcast_job_message(create_websocket_message('job_created', job.to_dict()))

        except Exception as e:
            logger.error(f"Error creating job: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to create job: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_start_watching_job(connection_id: str, data: Dict[str, Any]):
        '''Handle start watching job request (for streaming mode switch).'''
        try:
            job_id = data.get('job_id')
            if not job_id:
                raise ValueError("Missing job_id")

            job_queue_manager.start_watching_job(job_id, connection_id)

            # Immediately send current job state
            job = job_queue_manager.get_job(job_id)
            if job and job.sessionId:
                try:
                    session_status = rl_manager.get_session_status(job.sessionId)
                    # Send full update
                    await manager.send_message(connection_id, create_websocket_message('training_update', {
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
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_stop_watching_job(connection_id: str, data: Dict[str, Any]):
        '''Handle stop watching job request (switch back to lightweight mode).'''
        try:
            job_id = data.get('job_id')
            if not job_id:
                raise ValueError("Missing job_id")

            job_queue_manager.stop_watching_job(job_id, connection_id)
            logger.info(f"Connection {connection_id} stopped watching job {job_id}")

        except Exception as e:
            logger.error(f"Error stopping watch for job: {e}")

    # ============================================================================
    # REWARD POLICY HANDLERS
    # ============================================================================

    @staticmethod
    async def handle_save_reward_policy(connection_id: str, data: Dict[str, Any]):
        """Handle save reward policy request."""
        try:
            policy_data = data.get("policy")
            if not policy_data:
                raise ValueError("Missing policy data")

            # Parse rules
            rules = [RewardRule.from_dict(r) for r in policy_data.get("rules", [])]

            # Create policy object
            policy = RewardPolicy(
                id=policy_data.get("id", f"policy_{uuid.uuid4().hex[:8]}"),
                name=policy_data.get("name", "Custom Policy"),
                environment_id=policy_data.get("environment_id"),
                rules=rules,
                description=policy_data.get("description", ""),
                is_template=False
            )

            # Validate policy against environment config
            config_manager = get_config_manager()
            env_config = config_manager.get_environment(policy.environment_id)

            if env_config:
                policy_manager = get_reward_policy_manager()
                validation = policy_manager.validate_policy(policy, env_config)

                if not validation["valid"]:
                    response = create_websocket_message("reward_policy_validation_error", {
                        "errors": validation["errors"]
                    })
                    await manager.send_message(connection_id, response)
                    return

            # Save policy
            policy_manager = get_reward_policy_manager()
            success = policy_manager.save_policy(policy)

            if success:
                response = create_websocket_message("reward_policy_saved", {
                    "policy_id": policy.id,
                    "policy_name": policy.name,
                    "environment_id": policy.environment_id,
                    "rule_count": len(policy.rules)
                })
            else:
                response = create_websocket_message("error", {
                    "message": "Failed to save reward policy"
                })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to save reward policy: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to save reward policy: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_load_reward_policy(connection_id: str, data: Dict[str, Any]):
        """Handle load reward policy request."""
        try:
            environment_id = data.get("environment_id")
            policy_id = data.get("policy_id")
            is_template = data.get("is_template", False)

            if not environment_id or not policy_id:
                raise ValueError("Missing environment_id or policy_id")

            policy_manager = get_reward_policy_manager()
            policy = policy_manager.load_policy(environment_id, policy_id, is_template)

            if policy:
                response = create_websocket_message("reward_policy_loaded", {
                    "policy": policy.to_dict()
                })
            else:
                response = create_websocket_message("error", {
                    "message": f"Policy {policy_id} not found"
                })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to load reward policy: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to load reward policy: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_list_reward_policies(connection_id: str, data: Dict[str, Any]):
        """Handle list reward policies request."""
        try:
            environment_id = data.get("environment_id")
            include_templates = data.get("include_templates", True)

            if not environment_id:
                raise ValueError("Missing environment_id")

            policy_manager = get_reward_policy_manager()
            policies = policy_manager.list_policies(environment_id, include_templates)

            response = create_websocket_message("reward_policies_list", {
                "environment_id": environment_id,
                "policies": policies,
                "total_count": len(policies)
            })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to list reward policies: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to list reward policies: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_delete_reward_policy(connection_id: str, data: Dict[str, Any]):
        """Handle delete reward policy request."""
        try:
            environment_id = data.get("environment_id")
            policy_id = data.get("policy_id")

            if not environment_id or not policy_id:
                raise ValueError("Missing environment_id or policy_id")

            policy_manager = get_reward_policy_manager()
            success = policy_manager.delete_policy(environment_id, policy_id)

            if success:
                response = create_websocket_message("reward_policy_deleted", {
                    "policy_id": policy_id,
                    "environment_id": environment_id
                })
            else:
                response = create_websocket_message("error", {
                    "message": f"Failed to delete policy {policy_id}"
                })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to delete reward policy: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to delete reward policy: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_get_reward_templates(connection_id: str, data: Dict[str, Any]):
        """Handle get reward templates request."""
        try:
            environment_id = data.get("environment_id")

            if not environment_id:
                raise ValueError("Missing environment_id")

            # Get available template names
            template_names = get_available_templates()

            # Create template summaries
            templates = []
            for name in template_names:
                template = create_template(name, environment_id)
                templates.append({
                    "id": template.id,
                    "name": template.name,
                    "description": template.description,
                    "rule_count": len(template.rules),
                    "template_type": name
                })

            response = create_websocket_message("reward_templates_list", {
                "environment_id": environment_id,
                "templates": templates
            })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to get reward templates: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to get reward templates: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_load_reward_template(connection_id: str, data: Dict[str, Any]):
        """Handle load reward template request."""
        try:
            environment_id = data.get("environment_id")
            template_type = data.get("template_type")

            if not environment_id or not template_type:
                raise ValueError("Missing environment_id or template_type")

            # Create template
            template = create_template(template_type, environment_id)

            response = create_websocket_message("reward_template_loaded", {
                "policy": template.to_dict()
            })

            await manager.send_message(connection_id, response)

        except Exception as e:
            logger.error(f"Failed to load reward template: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to load reward template: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

# Message routing
message_handlers = {
    "initialize_session": MessageHandler.handle_initialize_session,
    "get_environments": MessageHandler.handle_get_environments,
    "get_algorithms": MessageHandler.handle_get_algorithms,
    "get_environment_details": MessageHandler.handle_get_environment_details,
    "get_algorithm_details": MessageHandler.handle_get_algorithm_details,
    "validate_hyperparameters": MessageHandler.handle_validate_hyperparameters,
    "get_config_statistics": MessageHandler.handle_get_config_statistics,
    "create_session": MessageHandler.handle_create_session,
    "start_training": MessageHandler.handle_start_training,
    "stop_training": MessageHandler.handle_stop_training,
    "pause_training": MessageHandler.handle_pause_training,
    "resume_training": MessageHandler.handle_resume_training,
    "get_session_status": MessageHandler.handle_get_session_status,
    "save_model": MessageHandler.handle_save_model,
    "save_model_package": MessageHandler.handle_save_model_package,
    "load_model": MessageHandler.handle_load_model,
    "load_model_package": MessageHandler.handle_load_model_package,
    "list_sessions": MessageHandler.handle_list_sessions,
    "get_system_status": MessageHandler.handle_get_system_status,
    "run_demo": MessageHandler.handle_run_demo,
    "pause_demo": MessageHandler.handle_pause_demo,
    "resume_demo": MessageHandler.handle_resume_demo,
    "stop_demo": MessageHandler.handle_stop_demo,
    "change_demo_speed": MessageHandler.handle_change_demo_speed,
    "seek_to_step": MessageHandler.handle_seek_to_step,
    "chart_config_request": MessageHandler.handle_chart_config_request,
    "export_data_request": MessageHandler.handle_export_data_request,
    "get_explainable_episode_data": MessageHandler.handle_get_explainable_episode_data,
    "explain_action": MessageHandler.handle_explain_action,
    "get_step_frame": MessageHandler.handle_get_step_frame,
    "create_job": MessageHandler.handle_create_job,
    "start_watching_job": MessageHandler.handle_start_watching_job,
    "stop_watching_job": MessageHandler.handle_stop_watching_job,
    "save_reward_policy": MessageHandler.handle_save_reward_policy,
    "load_reward_policy": MessageHandler.handle_load_reward_policy,
    "list_reward_policies": MessageHandler.handle_list_reward_policies,
    "delete_reward_policy": MessageHandler.handle_delete_reward_policy,
    "get_reward_templates": MessageHandler.handle_get_reward_templates,
    "load_reward_template": MessageHandler.handle_load_reward_template,
}

# WebSocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    connection_id = await manager.connect(websocket)
    
    try:
        while True:
            # Receive message
            message = await websocket.receive_text()
            logger.info(f"[31mReceived message: {message}[0m")
            
            try:
                # Parse message
                data = parse_websocket_message(message)
                message_type = data.get("type")
                message_data = data.get("data", {})
                
                if message_type in message_handlers:
                    # Handle message
                    await message_handlers[message_type](connection_id, message_data)
                else:
                    # Unknown message type
                    error_response = create_websocket_message("error", {
                        "message": f"Unknown message type: {message_type}"
                    })
                    await manager.send_message(connection_id, error_response)
                    
            except Exception as e:
                logger.error(f"Error processing message: {e}")
                error_response = create_websocket_message("error", {
                    "message": f"Error processing message: {str(e)}"
                })
                await manager.send_message(connection_id, error_response)
                
    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected: {connection_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        manager.disconnect(connection_id)

# REST API endpoints for additional functionality
@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "RL Playground Backend API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        status = rl_manager.get_system_status()
        return JSONResponse(content={
            "status": "healthy",
            "system_status": status
        })
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "unhealthy", "error": str(e)}
        )

@app.get("/api/health")
async def health_check_compat():
    """Compatibility health endpoint for clients expecting /api/health."""
    return await health_check()

@app.get("/environments")
async def get_environments():
    """Get available environments via REST."""
    try:
        categories = rl_manager.environment_manager.get_environment_categories()
        available_envs = rl_manager.environment_manager.get_available_environments()
        
        return JSONResponse(content={
            "categories": categories,
            "available_environments": available_envs
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/algorithms")
async def get_algorithms():
    """Get available algorithms via REST."""
    try:
        algorithms = rl_manager.algorithm_manager.get_available_algorithms()
        return JSONResponse(content={"algorithms": algorithms})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def list_saved_models():
    """List saved models via REST."""
    try:
        models = rl_manager.algorithm_manager.list_saved_models()
        return JSONResponse(content={"models": models})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions")
async def list_sessions():
    """List training sessions via REST."""
    try:
        sessions = rl_manager.list_sessions()
        return JSONResponse(content={"sessions": sessions})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}/status")
async def get_session_status(session_id: str):
    """Get session status via REST."""
    try:
        status = rl_manager.get_session_status(session_id)
        return JSONResponse(content={"status": status})
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------------
# Explainable RL (XRL) REST API
# -----------------------------

@app.get("/xrl/episodes", response_model=list[EpisodeSummary])
async def xrl_get_episodes(count: int = 5, total_steps: int = 500):
    """List episode summaries for Explainable RL page.

    These are mock summaries generated on the fly. Frontend uses these to show available episodes.
    """
    try:
        return xrl_list_episodes(count=count, total_steps=total_steps)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/xrl/episodes/{episode_id}", response_model=EpisodeData)
async def xrl_get_episode(episode_id: int, total_steps: int = 500, include_explanations: bool = True):
    """Get a full episode including timeline steps and optional explanations."""
    try:
        return xrl_generate_episode(episode_id=episode_id, total_steps=total_steps, include_explanations=include_explanations)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/xrl/episodes/{episode_id}/steps/{step}", response_model=TimelineStep)
async def xrl_get_episode_step(episode_id: int, step: int, include_explanation: bool = True):
    """Get a single timeline step for an episode."""
    try:
        # Regenerate only the requested step using same deterministic formulae as the mock generator
        # For simplicity we call the generator for that step only
        from utils.xrl_mock import generate_timeline_step

        if step < 1:
            raise HTTPException(status_code=400, detail="step must be >= 1")
        return generate_timeline_step(step, include_explanation)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# JOB QUEUE REST API
# ============================================================================

@app.post("/api/jobs")
async def create_job(request: dict):
    '''Create a new training job and add to queue.'''
    try:
        job_request = CreateJobRequest(**request)
        job = job_queue_manager.create_job(job_request)

        # Broadcast job creation
        await broadcast_job_message(create_websocket_message('job_created', job.to_dict()))

        return JSONResponse(content=job.to_dict())
    except Exception as e:
        logger.error(f"Error creating job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs")
async def list_jobs(status: str = None):
    '''List all jobs, optionally filtered by status.'''
    try:
        status_filter = JobStatus(status) if status else None
        jobs = job_queue_manager.list_jobs(status_filter=status_filter)

        return JSONResponse(content={
            "jobs": [job.to_dict() for job in jobs],
            "total": len(jobs)
        })
    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    '''Get a specific job by ID.'''
    try:
        job = job_queue_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        return JSONResponse(content=job.to_dict())
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.patch("/api/jobs/{job_id}")
async def update_job_action(job_id: str, request: dict):
    '''Perform action on a job (pause, resume, stop).'''
    try:
        action = request.get('action')
        if not action:
            raise HTTPException(status_code=400, detail="Missing 'action' parameter")

        job = job_queue_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        success = False
        if action == 'pause':
            success = await job_queue_manager.pause_job(job_id)
        elif action == 'resume':
            success = await job_queue_manager.resume_job(job_id)
        elif action == 'stop':
            success = await job_queue_manager.stop_job(job_id)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown action: {action}")

        if success:
            updated_job = job_queue_manager.get_job(job_id)
            await broadcast_job_message(create_websocket_message('job_updated', updated_job.to_dict()))
            return JSONResponse(content=updated_job.to_dict())
        else:
            raise HTTPException(status_code=400, detail=f"Failed to {action} job")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    '''Delete a job from the queue.'''
    try:
        # Special handling for "clear-all"
        if job_id == "clear-all":
            count = await job_queue_manager.delete_all_jobs()
            await broadcast_job_message(create_websocket_message('all_jobs_cleared', {
                'count': count
            }))
            return JSONResponse(content={'count': count})

        success = job_queue_manager.delete_job(job_id)
        if success:
            await broadcast_job_message(create_websocket_message('job_deleted', {
                'job_id': job_id,
                'success': True
            }))
            return JSONResponse(content={'success': True})
        else:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found or cannot be deleted")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/jobs/reorder")
async def reorder_jobs(request: dict):
    '''Reorder jobs in the queue (drag-and-drop).'''
    try:
        job_order = request.get('job_order', [])
        if not job_order:
            raise HTTPException(status_code=400, detail="Missing 'job_order' parameter")

        success = job_queue_manager.reorder_jobs(job_order)
        if success:
            await broadcast_job_message(create_websocket_message('jobs_reordered', {
                'success': True,
                'job_order': job_order
            }))
            return JSONResponse(content={'success': True, 'job_order': job_order})
        else:
            raise HTTPException(status_code=400, detail="Failed to reorder jobs")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reordering jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/jobs/clear-completed")
async def clear_completed_jobs():
    '''Remove all completed and failed jobs from the queue.'''
    try:
        count = job_queue_manager.clear_completed_jobs()
        await broadcast_job_message(create_websocket_message('completed_jobs_cleared', {
            'count': count
        }))
        return JSONResponse(content={'count': count})
    except Exception as e:
        logger.error(f"Error clearing completed jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/queue/stats")
async def get_queue_stats():
    '''Get queue statistics and resource usage.'''
    try:
        stats = job_queue_manager.get_queue_stats()
        return JSONResponse(content=stats.to_dict())
    except Exception as e:
        logger.error(f"Error getting queue stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/queue/max-concurrent")
async def update_max_concurrent(request: dict):
    '''Update maximum concurrent jobs.'''
    try:
        max_concurrent = request.get('max_concurrent')
        if max_concurrent is None or max_concurrent < 1:
            raise HTTPException(status_code=400, detail="Invalid max_concurrent value")

        job_queue_manager.update_max_concurrent(max_concurrent)
        stats = job_queue_manager.get_queue_stats()

        await broadcast_job_message(create_websocket_message('queue_stats', stats.to_dict()))
        return JSONResponse(content={'max_concurrent': max_concurrent})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating max_concurrent: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}/history")
async def get_job_history(job_id: str):
    '''Get historical data for a completed job (for dashboard replay).'''
    try:
        history = job_queue_manager.get_job_history(job_id)
        if not history:
            raise HTTPException(status_code=404, detail=f"No history available for job {job_id}")

        return JSONResponse(content=history.to_dict())
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job history for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    logger.info("RL Playground Backend starting up...")
    # Set the main event loop for thread-safe async operations
    loop = asyncio.get_running_loop()
    rl_manager.set_main_event_loop(loop)
    # Start pub/sub listener in background thread
    pubsub_thread = threading.Thread(target=redis_pubsub_listener, args=(loop,), daemon=True)
    pubsub_thread.start()
    # Job queue manager is already initialized with Redis pub/sub listener running
    logger.info("All systems initialized successfully")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("RL Playground Backend shutting down...")
    # Shutdown job queue manager first
    job_queue_manager.shutdown()
    # Then shutdown RL manager
    rl_manager.shutdown()
    logger.info("Shutdown complete")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=WEBSOCKET_HOST,
        port=WEBSOCKET_PORT,
        reload=True,
        reload_excludes=["logs/*", "rl_backend.log*", "*db"],
        log_level="info"
    )
