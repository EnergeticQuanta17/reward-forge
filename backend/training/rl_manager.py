import asyncio
import logging
import uuid
import traceback
import hashlib
import json
import os
from typing import Dict, Any, Optional, Callable, List, Union
from concurrent.futures import ThreadPoolExecutor, Future
import threading
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

from training.environment_manager import EnvironmentManager
from training.algorithm_manager import AlgorithmManager
from multiagent.algorithm_manager import MultiAgentAlgorithmManager
from utils.monitoring import ResourceMonitor, PerformanceTracker
from utils.serialization import create_websocket_message
from utils.redis_utils import redis_manager
from rewards.policy_manager import get_reward_policy_manager
from rewards.env_wrapper import wrap_environment_with_custom_reward
from training.config_loader import get_config_manager
from core.config import SESSION_GC_MAX_AGE_HOURS
from core.config import MODEL_SAVE_PATH
from training.run_artifacts import RunArtifacts
from training.provenance import execution_start, learner_identity

logger = logging.getLogger(__name__)

class TrainingState(Enum):
    """Training session states."""
    IDLE = "idle"
    INITIALIZING = "initializing"
    TRAINING = "training"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"
    LOADED = "loaded"

@dataclass
class TrainingSession:
    """Training session data."""
    session_id: str
    environment_id: str
    algorithm_name: str
    hyperparameters: Dict[str, Any]
    total_timesteps: int
    state: TrainingState
    created_at: datetime
    name: Optional[str] = None
    max_episodes: Optional[int] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    current_timestep: int = 0
    error_message: Optional[str] = None
    performance_tracker: Optional['PerformanceTracker'] = None
    reward_policy_id: Optional[str] = None  # Custom reward policy ID
    success_threshold: Optional[float] = None  # Threshold for success calculation
    auto_demo: bool = True  # Legacy request flag; all finished learners now get a saved recording.
    run_id: Optional[str] = None
    execution_start: Optional[Dict[str, Any]] = None
    seed: Optional[int] = None
    # Forge compute settings (training/compute.py ComputeSettings.to_dict()); None = legacy single env.
    compute: Optional[Dict[str, Any]] = None

    # Multi-agent fields (Stage 1 - Foundation)
    mode: str = 'single-agent'  # 'single-agent', 'multi-agent', 'population'
    num_agents: int = 1  # Number of agents (1 for single-agent)
    agent_type: str = 'homogeneous'  # 'homogeneous' or 'heterogeneous'
    team_structure: Optional[List[Dict[str, Any]]] = None  # Team assignments
    communication_enabled: bool = False  # Whether agents can communicate
    
class RLManager:
    """Main orchestrator for RL training sessions."""
    
    def __init__(self, max_concurrent_sessions: int = 4):
        self.max_concurrent_sessions = max_concurrent_sessions
        self.environment_manager = EnvironmentManager()
        self.algorithm_manager = AlgorithmManager()
        self.multi_agent_algorithm_manager = MultiAgentAlgorithmManager()
        logger.info("Multi-agent algorithm manager initialized.")
        self.active_sessions: Dict[str, TrainingSession] = {}
        self.training_futures: Dict[str, Future] = {}
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent_sessions)
        self.resource_monitor = ResourceMonitor()
        self.websocket_handlers: Dict[str, Callable] = {}
        self.session_lock = threading.Lock()
        self._main_loop = None
        
        # Add pause/resume control
        self.training_pause_events: Dict[str, threading.Event] = {}
        self.training_stop_events: Dict[str, threading.Event] = {}
        
        # Add demo control
        self.active_demos: Dict[str, threading.Event] = {}  # session_id -> stop_event
        self.demo_pause_events: Dict[str, threading.Event] = {}
        self.demo_speed_settings: Dict[str, float] = {}  # session_id -> speed multiplier
        
        # Try to get the current event loop
        try:
            self._main_loop = asyncio.get_event_loop()
        except RuntimeError:
            # No event loop in current thread
            pass
        
        # Start resource monitoring
        self.resource_monitor.start_monitoring()
        
        logger.info(f"RLManager initialized with {max_concurrent_sessions} max concurrent sessions")
    
    def set_main_event_loop(self, loop=None):
        """Set the main event loop for thread-safe async operations."""
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = None
        self._main_loop = loop
        if loop:
            logger.info("Main event loop set for RLManager")
    
    def register_websocket_handler(self, session_id: str, handler: Callable):
        """Register WebSocket handler for a session."""
        self.websocket_handlers[session_id] = handler
    
    def unregister_websocket_handler(self, session_id: str):
        """Unregister WebSocket handler for a session."""
        if session_id in self.websocket_handlers:
            del self.websocket_handlers[session_id]
    
    async def create_session(self, environment_id: str, algorithm_name: str,
                           hyperparameters: Dict[str, Any], total_timesteps: int,
                           max_episodes: int = None, session_id: str = None,
                           reward_policy_id: str = None, success_threshold: float = None,
                           seed: Optional[int] = None,
                           compute: Optional[Dict[str, Any]] = None) -> str:
        """Create a new training session."""
        with self.session_lock:
            # Validate environment exists
            config_manager = get_config_manager()
            env_config = config_manager.get_environment(environment_id)
            if not env_config:
                raise ValueError(f"Environment {environment_id} not found")

            # Validate algorithm exists
            algo_config = config_manager.get_algorithm(algorithm_name)
            if not algo_config:
                from training.algorithm_configs import ALGORITHM_CONFIGS
                if algorithm_name not in ALGORITHM_CONFIGS:
                    raise ValueError(f"Algorithm {algorithm_name} not found")

            # Validate total_timesteps
            if not isinstance(total_timesteps, int) or isinstance(total_timesteps, bool) or total_timesteps <= 0:
                raise ValueError("total_timesteps must be a positive integer")

            # Validate max_episodes
            if max_episodes is not None:
                if not isinstance(max_episodes, int) or isinstance(max_episodes, bool) or max_episodes <= 0:
                    raise ValueError("max_episodes must be a positive integer")

            # Validate success_threshold
            if success_threshold is not None:
                try:
                    success_threshold = float(success_threshold)
                except (ValueError, TypeError):
                    raise ValueError("success_threshold must be a valid number")

            # Validate and configure seed
            if seed is not None:
                try:
                    seed = int(seed)
                except (ValueError, TypeError):
                    raise ValueError("seed must be an integer or None")
                hyperparameters = dict(hyperparameters or {})
                hyperparameters.setdefault("seed", seed)

            # Check concurrent session limit
            active_training_sessions = sum(
                1 for session in self.active_sessions.values()
                if session.state in [TrainingState.TRAINING, TrainingState.INITIALIZING]
            )

            if active_training_sessions >= self.max_concurrent_sessions:
                raise ValueError(f"Maximum concurrent sessions ({self.max_concurrent_sessions}) reached")

            # Check if explicit session_id already exists to prevent silent overwrite
            if session_id is not None:
                if session_id in self.active_sessions:
                    raise ValueError(f"Session {session_id} already exists")

            # Use provided session ID or generate one using frontend format
            if session_id is None:
                import time
                import random
                session_id = f"sessionid-{int(time.time() * 1000)}-{''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=9))}"

            # Create session
            session = TrainingSession(
                session_id=session_id,
                environment_id=environment_id,
                algorithm_name=algorithm_name,
                hyperparameters=hyperparameters,
                total_timesteps=total_timesteps,
                max_episodes=max_episodes,
                state=TrainingState.IDLE,
                created_at=datetime.utcnow(),
                reward_policy_id=reward_policy_id,
                success_threshold=success_threshold,
                seed=seed,
                compute=dict(compute) if compute else None,
            )

            self.active_sessions[session_id] = session

            # Store session ID in Redis
            redis_manager.add_session_id(session_id)
            print(f"\033[32mNew session_id created: {session_id}\033[0m")

            if reward_policy_id:
                logger.info(f"Created training session {session_id} with custom reward policy {reward_policy_id}")
            else:
                logger.info(f"Created training session {session_id}")
            
            # Persist a lightweight summary row for the Past Experiments feature.
            self._persist_create(session)

            return session_id
    
    async def start_training(self, session_id: str, websocket_handler: Callable, max_episodes: Optional[int] = None,
                             auto_demo: bool = True) -> bool:
        """Start training for a session."""
        logger.info(f"[start_training] Entry: session_id={session_id}, max_episodes={max_episodes}")
        if session_id not in self.active_sessions:
            logger.error(f"[start_training] Session {session_id} not found")
            raise ValueError(f"Session {session_id} not found")
        session = self.active_sessions[session_id]
        if not isinstance(auto_demo, bool):
            raise ValueError("auto_demo must be a boolean")

        # A completed session can be trained again with the same model.  The
        # episode limit belongs to the *current run*, though, not to the
        # session's first run.  Previously this argument was only used when a
        # session was created, so a request for 10 episodes on a session that
        # had first run for 100 silently launched another 100-episode run.
        if max_episodes is not None:
            if not isinstance(max_episodes, int) or isinstance(max_episodes, bool) or max_episodes <= 0:
                raise ValueError("max_episodes must be a positive integer")
            session.max_episodes = max_episodes
        
        # Allow starting training from IDLE, COMPLETED, FAILED, or STOPPED states
        # This enables continuing training after completion or restarting after failure
        valid_start_states = [TrainingState.IDLE, TrainingState.COMPLETED, TrainingState.FAILED, TrainingState.STOPPED]
        if session.state not in valid_start_states:
            logger.error(f"[start_training] Session {session_id} cannot start training from state {session.state}")
            raise ValueError(f"Session {session_id} cannot start training from state {session.state}")
        
        # Log whether this is a new training or continuation
        if session.state == TrainingState.COMPLETED:
            logger.info(f"[start_training] Continuing training for completed session {session_id}")
        elif session.state in [TrainingState.FAILED, TrainingState.STOPPED]:
            logger.info(f"[start_training] Restarting training for {session.state.value} session {session_id}")
        else:
            logger.info(f"[start_training] Starting new training for session {session_id}")
            
        # Register WebSocket handler
        self.register_websocket_handler(session_id, websocket_handler)
        
        # Create pause and stop events for this session
        self.training_pause_events[session_id] = threading.Event()
        self.training_stop_events[session_id] = threading.Event()
        
        # Update session state
        session.state = TrainingState.INITIALIZING
        session.auto_demo = auto_demo
        previous_run_id = session.run_id
        session.run_id = uuid.uuid4().hex
        session.execution_start = execution_start()
        existing = self.algorithm_manager.get_model(session_id)
        session.execution_start['initialization'] = 'checkpoint_continuation' if existing is not None else 'fresh_training'
        session.execution_start['parent_run_id'] = previous_run_id if existing is not None else None
        session.execution_start['initial_learner'] = learner_identity(existing)
        session.execution_start['compute'] = dict(session.compute) if session.compute else None
        session.started_at = datetime.utcnow()
        # Persist started_at / status to SQLite for Past Experiments.
        self._persist_start(session)
        # Start training in background
        logger.info(f"[start_training] Submitting _run_training for session {session_id}")
        future = self.executor.submit(self._run_training, session_id)
        self.training_futures[session_id] = future
        logger.info(f"[start_training] Started training for session {session_id}")
        return True
    
    def reset_session(self, session_id: str) -> bool:
        """Reset a session to IDLE state, clearing all training progress.
        
        This will completely reset the session, losing any trained model and progress.
        Use this when you want to start fresh training rather than continuing.
        For continuing training after completion, just call start_training() directly.
        """
        logger.info(f"[reset_session] Resetting session: session_id={session_id}")
        
        if session_id not in self.active_sessions:
            logger.error(f"[reset_session] Session {session_id} not found")
            return False
            
        session = self.active_sessions[session_id]
        
        # Only reset if the session is in a terminal state
        if session.state not in [TrainingState.COMPLETED, TrainingState.FAILED, TrainingState.STOPPED]:
            logger.warning(f"[reset_session] Session {session_id} is not in a resettable state (state={session.state})")
            return False
        
        # Clean up any existing resources
        self._cleanup_session(session_id)
        
        # Reset session state and clear all progress
        session.state = TrainingState.IDLE
        session.started_at = None
        session.completed_at = None
        session.current_timestep = 0
        session.error_message = None
        
        # Reset performance tracker if it exists
        if session.performance_tracker:
            session.performance_tracker = None
            
        # Clear the trained model to start fresh
        try:
            self.algorithm_manager.delete_model(session_id)
            logger.info(f"[reset_session] Cleared trained model for session {session_id}")
        except Exception as e:
            logger.warning(f"[reset_session] Could not clear model for session {session_id}: {e}")
            
        logger.info(f"[reset_session] Successfully reset session {session_id} to IDLE state with fresh start")
        return True
    
    def _get_websocket_handler(self, session_id: str) -> Callable:
        """Get a thread-safe WebSocket handler for a session."""
        def handler(message):
            if session_id in self.websocket_handlers:
                ws_handler = self.websocket_handlers[session_id]
                if self._main_loop and not self._main_loop.is_closed():
                    try:
                        asyncio.run_coroutine_threadsafe(ws_handler(message), self._main_loop)
                    except Exception as e:
                        logger.error(f"Failed to send WebSocket message for session {session_id}: {e}")
                else:
                    logger.warning(f"No main event loop available to send message for session {session_id}")
        return handler

    def _run_training(self, session_id: str):
        """Run training in background thread."""
        logger.info("Starting _run_training with the new and improved logic!")
        logger.info(f"[_run_training] Entry: session_id={session_id}")
        session = self.active_sessions[session_id]
        performance_tracker = PerformanceTracker()
        
        # Store performance tracker in session for later access
        session.performance_tracker = performance_tracker
        
        try:
            logger.info(f"[_run_training] Sending training_initializing message for session {session_id}")
            self._send_websocket_message(session_id, "training_initializing", {
                "session_id": session_id,
                "environment_id": session.environment_id,
                "algorithm_name": session.algorithm_name
            })
            logger.info(f"[_run_training] Creating environment for session {session_id}")
            env = self.environment_manager.create_environment(
                session_id,
                session.environment_id  # This now uses the updated environment_id
            )
            logger.info(f"[_run_training] Resetting environment for session {session_id} (seed={session.seed})")
            self.environment_manager.reset_environment(session_id, seed=session.seed)

            # Apply custom reward policy if specified
            reward_policy = None
            env_config = None
            if session.reward_policy_id:
                try:
                    logger.info(f"[_run_training] Applying custom reward policy {session.reward_policy_id}")
                    policy_manager = get_reward_policy_manager()
                    config_manager = get_config_manager()

                    # Check if it's a template (starts with "template_")
                    is_template = session.reward_policy_id.startswith("template_")

                    # Load the reward policy
                    reward_policy = policy_manager.load_policy(
                        session.environment_id,
                        session.reward_policy_id,
                        is_template=is_template
                    )

                    if reward_policy:
                        # Get environment config for observation names
                        env_config = config_manager.get_environment(session.environment_id)

                        # Wrap the environment with custom rewards
                        env.env = wrap_environment_with_custom_reward(
                            env.env,
                            reward_policy,
                            env_config
                        )
                        logger.info(f"[_run_training] Successfully applied custom reward policy")
                    else:
                        raise ValueError(f"Declared reward policy {session.reward_policy_id} was not found")
                except Exception as e:
                    logger.error(f"[_run_training] Failed to apply custom reward policy: {e}")
                    raise ValueError(f"Could not apply declared reward policy {session.reward_policy_id}: {e}") from e

            # Check if the algorithm is multi-agent
            is_multi_agent = session.algorithm_name.upper() in self.multi_agent_algorithm_manager.get_supported_algorithms()

            if is_multi_agent:
                logger.info(f"[_run_training] Using Multi-Agent Algorithm Manager for session {session_id}")
                
                # Create and train the multi-agent model
                trainer = self.multi_agent_algorithm_manager.create_trainer(
                    algorithm_name=session.algorithm_name,
                    env=env.unified_env,
                    hyperparameters=session.hyperparameters,
                    session_id=session_id,
                    websocket_handler=self._get_websocket_handler(session_id)
                )
                
                # Define a progress callback for multi-agent training
                def multi_agent_progress_callback(update_data):
                    self._send_websocket_message(session_id, "training_update", update_data)

                # Train the model
                trainer.train(
                    total_timesteps=session.total_timesteps,
                    progress_callback=multi_agent_progress_callback
                )
                
                # Placeholder for final metrics for multi-agent
                final_metrics = {"status": "completed"}
                
            else:
                logger.info(f"[_run_training] Using Single-Agent Algorithm Manager for session {session_id}")
                
                # Check if we already have a trained model (for continuing training)
                existing_model = self.algorithm_manager.get_model(session_id)
                if existing_model is not None:
                    model_algo_name = getattr(existing_model, '__class__', None).__name__ if existing_model else None
                    if model_algo_name != session.algorithm_name:
                        logger.info(f"[_run_training] Existing model algo ({model_algo_name}) differs from session algo ({session.algorithm_name}); deleting old model")
                        self.algorithm_manager.delete_model(session_id)
                        existing_model = None
                    elif hasattr(existing_model, 'env') and existing_model.env is not None:
                        try:
                            current_env_id = getattr(existing_model.env.envs[0].unwrapped.spec, 'id', None)
                            if current_env_id and current_env_id != session.environment_id:
                                logger.info(f"[_run_training] Existing model env ({current_env_id}) differs from session env ({session.environment_id}); deleting old model")
                                self.algorithm_manager.delete_model(session_id)
                                existing_model = None
                        except Exception:
                            pass

                if existing_model is not None:
                    logger.info(f"[_run_training] Continuing training with existing model for session {session_id}")
                    model = existing_model
                else:
                    logger.info(f"[_run_training] Creating new algorithm for session {session_id}")
                    compute = session.compute or {}
                    n_envs = int(compute.get("n_envs") or 1)
                    vec_env = None
                    if n_envs > 1:
                        from training.compute import make_training_vec_env
                        if env_config is None:
                            env_config = get_config_manager().get_environment(session.environment_id) or {}
                        # N independently reward-wrapped copies; env.env stays the single
                        # env used for the post-training recording.
                        vec_env = make_training_vec_env(
                            session.environment_id, n_envs, compute.get("vec_env", "dummy"),
                            reward_policy=reward_policy, env_config=env_config,
                        )
                        logger.info(f"[_run_training] Training {session_id} on {n_envs} parallel envs ({compute.get('vec_env')})")
                    model = self.algorithm_manager.create_algorithm(
                        session_id,
                        session.algorithm_name,
                        env.env,
                        vec_env=vec_env,
                        device=compute.get("device"),
                        **(session.hyperparameters or {})
                    )
                    
                logger.info(f"[_run_training] Starting training for session {session_id}")
                # Update state to training
                session.state = TrainingState.TRAINING
                performance_tracker.start_tracking()
                # Send training started message
                is_continuing = existing_model is not None
                self._send_websocket_message(session_id, "training_started", {
                    "session_id": session_id,
                    "total_timesteps": session.total_timesteps,
                    "algorithm": session.algorithm_name,
                    "environment": session.environment_id,
                    "is_continuing": is_continuing
                })
                
                # Start training with progress callbacks and pause/resume control
                final_metrics = self.algorithm_manager.train_algorithm(
                    session_id,
                    session.total_timesteps,
                    self._get_websocket_handler(session_id),
                    max_episodes=session.max_episodes,
                    pause_event=self.training_pause_events.get(session_id),
                    stop_event=self.training_stop_events.get(session_id),
                    success_threshold=session.success_threshold,
                    run_id=session.run_id, environment_id=session.environment_id
                )

            # Check if training was stopped
            stop_evt = self.training_stop_events.get(session_id)
            if (stop_evt and stop_evt.is_set()) or session.state == TrainingState.STOPPED:
                logger.info(f"Training for session {session_id} was stopped; saving partial model.")
                self._persist_terminal(session_id, "stopped", performance_tracker, final_metrics)
                partial = self.persist_run(session_id, trainer if is_multi_agent else None)
                RunArtifacts().record_video(session_id, partial["run_id"], None, "Training stopped before automatic recording")
                return

            # Training completed successfully
            session.state = TrainingState.COMPLETED
            session.completed_at = datetime.utcnow()
            
            # Persist terminal-state summary + metrics snapshot for Past Experiments.
            self._persist_terminal(session_id, "completed", performance_tracker, final_metrics)

            # Completion is published after the model is durable; recording follows
            # independently and never changes a successful training outcome.
            if not session.run_id:
                session.run_id = uuid.uuid4().hex
            artifacts = self.persist_run(session_id, trainer if is_multi_agent else None)
            self._send_websocket_message(session_id, "training_completed", {
                "session_id": session_id,
                "final_metrics": final_metrics,
                "total_time": (session.completed_at - session.started_at).total_seconds(),
                "artifacts": artifacts,
                "video_path": None,
            })
            if not is_multi_agent and artifacts.get("model_available"):
                try:
                    demo_results = self.algorithm_manager.run_demo(
                        session_id=session_id, environment_wrapper=env,
                        websocket_handler=lambda message: None,
                        episodes=1, fps=30.0, realtime=False,
                    )
                    artifacts = RunArtifacts().record_video(session_id, session.run_id, demo_results.get("video_path"))
                except Exception as demo_error:
                    logger.exception("Automatic recording failed for %s", session_id)
                    artifacts = RunArtifacts().record_video(session_id, session.run_id, None, str(demo_error))
            else:
                artifacts = RunArtifacts().record_video(session_id, session.run_id, None, "Automatic recording is unavailable for this trainer or model")
            self._send_websocket_message(session_id, "run_artifacts_ready", {"session_id": session_id, "artifacts": artifacts})

            logger.info(f"Training completed for session {session_id}")
            
        except Exception as e:
            stop_evt = self.training_stop_events.get(session_id)
            if (stop_evt and stop_evt.is_set()) or session.state == TrainingState.STOPPED:
                logger.info(f"Training for session {session_id} stopped during execution: {e}")
                return

            logger.error(f"Training failed for session {session_id}: {e}")
            session.state = TrainingState.FAILED
            session.error_message = str(e)
            session.completed_at = datetime.utcnow()
            
            # Persist terminal-state with error.
            self._persist_terminal(session_id, "failed", performance_tracker, error=str(e))
            if self.algorithm_manager.get_model(session_id) is not None:
                partial = self.persist_run(session_id)
                RunArtifacts().record_video(session_id, partial["run_id"], None, "Training failed before automatic recording")
            
            self._send_websocket_message(session_id, "training_failed", {
                "session_id": session_id,
                "error": str(e)
            })
    
    def stop_training(self, session_id: str) -> bool:
        """Stop training for a session."""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        if session.state not in [TrainingState.TRAINING, TrainingState.INITIALIZING, TrainingState.PAUSED]:
            return False
        
        # Clear pause event to unblock any paused loop and set stop event
        if session_id in self.training_pause_events:
            self.training_pause_events[session_id].clear()
        if session_id in self.training_stop_events:
            self.training_stop_events[session_id].set()
        
        # Cancel training future
        if session_id in self.training_futures:
            future = self.training_futures[session_id]
            future.cancel()
        
        # Update session state
        session.state = TrainingState.STOPPED
        session.completed_at = datetime.utcnow()
        
        # Persist terminal state for Past Experiments.
        self._persist_terminal(session_id, "stopped", session.performance_tracker)
        
        # Send stop message
        self._send_websocket_message(session_id, "training_stopped", {
            "session_id": session_id,
            "stopped_at": session.completed_at.isoformat()
        })
        
        # The worker owns its model/environment until its final artifact save.
        future = self.training_futures.get(session_id)
        if future is not None and not future.done():
            future.add_done_callback(lambda _: self._cleanup_session(session_id))
        else:
            self._cleanup_session(session_id)

        logger.info(f"Stopped training for session {session_id}")
        return True
    
    def pause_training(self, session_id: str) -> bool:
        """Pause training for a session."""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        if session.state != TrainingState.TRAINING:
            return False
        
        # Set pause event to signal training loop to pause
        if session_id in self.training_pause_events:
            self.training_pause_events[session_id].set()
        
        # Update session state
        session.state = TrainingState.PAUSED
        
        # Send pause message
        self._send_websocket_message(session_id, "training_paused", {
            "session_id": session_id,
            "paused_at": datetime.utcnow().isoformat()
        })
        
        logger.info(f"Paused training for session {session_id}")
        return True
    
    def resume_training(self, session_id: str) -> bool:
        """Resume training for a session."""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        if session.state != TrainingState.PAUSED:
            return False
        
        # Clear pause event to signal training loop to resume
        if session_id in self.training_pause_events:
            self.training_pause_events[session_id].clear()
        
        # Update session state
        session.state = TrainingState.TRAINING
        
        # Send resume message
        self._send_websocket_message(session_id, "training_resumed", {
            "session_id": session_id,
            "resumed_at": datetime.utcnow().isoformat()
        })
        
        logger.info(f"Resumed training for session {session_id}")
        return True
    
    def _cleanup_session(self, session_id: str):
        """Clean up session resources."""
        # Remove training future
        if session_id in self.training_futures:
            del self.training_futures[session_id]
        
        # Clean up pause/stop events
        if session_id in self.training_pause_events:
            del self.training_pause_events[session_id]
        if session_id in self.training_stop_events:
            del self.training_stop_events[session_id]
        
        # Close environment
        self.environment_manager.close_environment(session_id)
        
        # Clean up model from algorithm manager
        self.algorithm_manager.delete_model(session_id)
        
        # Unregister WebSocket handler
        self.unregister_websocket_handler(session_id)
    
    def handle_chart_config_request(self, session_id: str, chart_type_or_request: Union[str, Dict[str, Any]] = "rewards", config_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Handle chart configuration request from frontend."""
        try:
            from utils.serialization import create_chart_config_response

            if isinstance(chart_type_or_request, dict):
                chart_type = chart_type_or_request.get("chart_type", "rewards")
                params = chart_type_or_request.get("config", {})
            else:
                chart_type = chart_type_or_request
                params = config_params or {}

            window_size = params.get("window_size", 100)
            aggregation = params.get("aggregation", "moving_average")
            update_frequency = params.get("update_frequency", "episode")
            
            # Create configuration response
            config_response = {
                "chart_type": chart_type,
                "window_size": window_size,
                "aggregation": aggregation,
                "update_frequency": update_frequency,
                "supported_charts": [
                    "episode_rewards",
                    "performance_analysis", 
                    "learning_progress",
                    "exploration_vs_exploitation",
                    "convergence_analysis",
                    "reward_distribution"
                ],
                "available_window_sizes": [10, 50, 100, 200],
                "available_aggregations": ["moving_average", "exponential_moving_average", "raw"],
                "available_frequencies": ["step", "episode", "time_interval"]
            }
            
            # Send response
            if session_id in self.websocket_handlers:
                message = create_chart_config_response(session_id, chart_type, config_response)
                handler = self.websocket_handlers[session_id]
                if self._main_loop and not self._main_loop.is_closed():
                    asyncio.run_coroutine_threadsafe(handler(message), self._main_loop)
            
            logger.info(f"Processed chart config request for session {session_id}: {chart_type}")
            return config_response
            
        except Exception as e:
            logger.error(f"Failed to handle chart config request for session {session_id}: {e}")
            return {}
    
    def export_training_data(self, session_id: str, export_format: str = "json") -> Dict[str, Any]:
        """Export comprehensive training data for a session."""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        try:
            # Get training data from algorithm manager
            export_data = self.algorithm_manager.export_session_data(
                session_id=session_id,
                algorithm=session.algorithm_name,
                environment=session.environment_id,
                hyperparameters=session.hyperparameters
            )
            
            # Add session metadata
            export_data["session_metadata"] = {
                "session_id": session_id,
                "created_at": session.created_at.isoformat(),
                "execution_start": getattr(session, "execution_start", None),
                "execution_identity": learner_identity(self.algorithm_manager.get_model(session_id)),
                "started_at": session.started_at.isoformat() if session.started_at else None,
                "completed_at": session.completed_at.isoformat() if session.completed_at else None,
                "state": session.state.value,
                "total_timesteps": session.total_timesteps,
                "max_episodes": session.max_episodes
            }
            
            # Generate filename
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            filename = f"training_data_{session_id[:8]}_{timestamp}.{export_format}"
            
            # Send export message via WebSocket
            if session_id in self.websocket_handlers:
                from utils.serialization import create_training_export_message
                message = create_training_export_message(session_id, export_data, filename)
                handler = self.websocket_handlers[session_id]
                if self._main_loop and not self._main_loop.is_closed():
                    asyncio.run_coroutine_threadsafe(handler(message), self._main_loop)
            
            logger.info(f"Exported training data for session {session_id} to {filename}")
            return {
                "filename": filename,
                "export_data": export_data,
                "size_bytes": len(str(export_data))
            }
            
        except Exception as e:
            logger.error(f"Failed to export training data for session {session_id}: {e}")
            raise
    
    def _send_websocket_message(self, session_id: str, message_type: str, data: Dict[str, Any]):
        """Send message via WebSocket handler."""
        if session_id in self.websocket_handlers:
            try:
                message = create_websocket_message(message_type, data, session_id)
                handler = self.websocket_handlers[session_id]
                # Use thread-safe method to schedule coroutine on main event loop
                if self._main_loop and not self._main_loop.is_closed():
                    asyncio.run_coroutine_threadsafe(handler(message), self._main_loop)
                else:
                    logger.warning(f"No main event loop available to send message for session {session_id}")
            except Exception as e:
                logger.error(f"Failed to send WebSocket message for session {session_id}: {e}")
    
    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        return session_id in self.active_sessions
    
    def update_session_config(self, session_id: str, environment_id: str = None, 
                            algorithm_name: str = None, hyperparameters: Dict[str, Any] = None):
        """Update session configuration with new environment, algorithm, or hyperparameters."""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        # Update environment if provided
        if environment_id:
            logger.info(f"Updating session {session_id} environment from {session.environment_id} to {environment_id}")
            session.environment_id = environment_id
        
        # Update algorithm if provided  
        if algorithm_name:
            logger.info(f"Updating session {session_id} algorithm from {session.algorithm_name} to {algorithm_name}")
            session.algorithm_name = algorithm_name
        
        # Update hyperparameters if provided
        if hyperparameters:
            logger.info(f"Updating session {session_id} hyperparameters: {hyperparameters}")
            session.hyperparameters = hyperparameters
    
    def get_session_status(self, session_id: str) -> Dict[str, Any]:
        """Get current status of a training session."""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        status = {
            "session_id": session.session_id,
            "environment_id": session.environment_id,
            "algorithm_name": session.algorithm_name,
            "hyperparameters": session.hyperparameters,
            "total_timesteps": session.total_timesteps,
            "max_episodes": session.max_episodes,
            "current_timestep": session.current_timestep,
            "state": session.state.value,
            "name": getattr(session, "name", None),
            "created_at": session.created_at.isoformat(),
            "started_at": session.started_at.isoformat() if session.started_at else None,
            "completed_at": session.completed_at.isoformat() if session.completed_at else None,
            "error_message": session.error_message,
            "success_threshold": session.success_threshold,
            "artifacts": RunArtifacts().latest(session_id),
        }
        
        # Add progress percentage
        if isinstance(session.total_timesteps, (int, float)) and session.total_timesteps > 0:
            status["progress_percent"] = min(100, (session.current_timestep / session.total_timesteps) * 100)
        else:
            status["progress_percent"] = 0
        
        return status
    
    def list_sessions(self) -> List[Dict[str, Any]]:
        """List all training sessions — active in-memory + persisted terminal rows."""
        # 1. Collect all active sessions (in-memory).
        active_ids: set = set()
        active_list: List[Dict[str, Any]] = []
        for sid in sorted(self.active_sessions.keys(),
                          key=lambda s: self.active_sessions[s].created_at,
                          reverse=True):
            session = self.active_sessions[sid]
            # Terminal sessions remain in memory for a short period so their
            # model/demo can still be used.  Their basic in-memory status does
            # not contain the final metrics, however; those are written to
            # SQLite at the terminal transition.  Prefer that complete record
            # so the list and detail views agree before the GC eviction runs.
            status = self._get_persisted_summary(sid) if session.state in {
                TrainingState.COMPLETED, TrainingState.FAILED, TrainingState.STOPPED
            } else None
            if status is None:
                status = self.get_session_status(sid)
            active_ids.add(sid)
            active_list.append(status)

        # 2. Run eviction / GC for old terminal sessions.
        self.evict_old_terminal_sessions()

        # 3. Merge persisted terminal rows not already in memory.
        try:
            from app import state as app_state
            if app_state.session_store:
                persisted = app_state.session_store.list(exclude_ids=active_ids)
                for row in persisted:
                    active_list.append(self._summary_from_persisted_row(row))
        except Exception as e:
            logger.warning(f"Failed to merge persisted sessions: {e}")

        return active_list

    def rename_session(self, session_id: str, name: str) -> bool:
        """Rename an active or persisted training session."""
        success = False
        if session_id in self.active_sessions:
            self.active_sessions[session_id].name = name
            success = True
        try:
            from app import state as app_state
            if app_state.session_store:
                db_success = app_state.session_store.update_name(session_id, name)
                success = success or db_success
        except Exception as e:
            logger.warning(f"Failed to update session name in store: {e}")
        return success
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a training session (active in-memory and persisted)."""
        deleted = False
        if session_id in self.active_sessions:
            session = self.active_sessions[session_id]
            # Stop training if still running or paused
            if session.state in [TrainingState.TRAINING, TrainingState.INITIALIZING, TrainingState.PAUSED]:
                try:
                    self.stop_training(session_id)
                except Exception as e:
                    logger.warning(f"Error stopping session before delete: {e}")
            
            # Clean up and remove session
            self._cleanup_session(session_id)
            del self.active_sessions[session_id]
            
            # Remove session ID from Redis
            try:
                redis_manager.remove_session_id(session_id)
            except Exception as e:
                logger.warning(f"Failed to remove session {session_id} from redis: {e}")
            deleted = True

        try:
            from app import state as app_state
            if app_state.session_store:
                db_deleted = app_state.session_store.delete(session_id)
                deleted = deleted or db_deleted
        except Exception as e:
            logger.warning(f"Failed to delete session from store: {e}")
        
        logger.info(f"Deleted session {session_id} (success={deleted})")
        return deleted

    def get_session_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return a session summary (active in-memory or persisted)."""
        if session_id in self.active_sessions:
            session = self.active_sessions[session_id]
            if session.state in {TrainingState.COMPLETED, TrainingState.FAILED, TrainingState.STOPPED}:
                persisted_summary = self._get_persisted_summary(session_id)
                if persisted_summary is not None:
                    return persisted_summary
            return self.get_session_status(session_id)
        try:
            return self._get_persisted_summary(session_id)
        except Exception as e:
            logger.warning(f"Failed to get session summary from store: {e}")
        return None

    @staticmethod
    def _summary_from_persisted_row(row: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a SessionStore row to the public session-summary shape."""
        return {
            "session_id": row["session_id"],
            "name": row.get("name"),
            "environment_id": row.get("environment_id", ""),
            "algorithm_name": row.get("algorithm_name", ""),
            "hyperparameters": row.get("hyperparameters") or {},
            "total_timesteps": row.get("total_timesteps", 0),
            "max_episodes": row.get("max_episodes"),
            "current_timestep": row.get("current_timestep", 0),
            "state": row.get("status", "inactive"),
            "created_at": row.get("created_at"),
            "started_at": row.get("started_at"),
            "completed_at": row.get("completed_at"),
            "error_message": row.get("error_message"),
            "success_threshold": None,
            "progress_percent": 100 if row.get("status") in ("completed", "failed", "stopped") else 0,
            "final_reward": row.get("final_reward"),
            "final_success_rate": row.get("final_success_rate"),
            "duration_seconds": row.get("duration_seconds"),
            "episodes_completed": row.get("episodes_completed"),
            "metrics_snapshot": row.get("metrics_snapshot"),
            "artifacts": RunArtifacts().latest(row["session_id"]),
        }

    def _get_persisted_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return the durable summary for *session_id*, if one is available."""
        from app import state as app_state
        if not app_state.session_store:
            return None
        row = app_state.session_store.get(session_id)
        return self._summary_from_persisted_row(row) if row else None

    def evict_old_terminal_sessions(self, max_age_hours: float = None) -> int:
        """Remove terminal and stale IDLE sessions older than *max_age_hours* from active_sessions."""
        if max_age_hours is None:
            max_age_hours = SESSION_GC_MAX_AGE_HOURS
        now = datetime.utcnow()
        terminal_states = {TrainingState.COMPLETED, TrainingState.FAILED, TrainingState.STOPPED}
        evicted = 0
        with self.session_lock:
            for sid in list(self.active_sessions.keys()):
                session = self.active_sessions[sid]
                if session.state in terminal_states and session.completed_at:
                    age = now - session.completed_at
                    if age.total_seconds() > max_age_hours * 3600:
                        self._cleanup_session(sid)
                        del self.active_sessions[sid]
                        logger.info(f"Evicted terminal session {sid} (age: {age})")
                        evicted += 1
                elif session.state == TrainingState.IDLE and session.created_at:
                    age = now - session.created_at
                    if age.total_seconds() > max_age_hours * 3600:
                        self._cleanup_session(sid)
                        del self.active_sessions[sid]
                        logger.info(f"Evicted stale IDLE session {sid} (age: {age})")
                        evicted += 1
        return evicted

    

    # --- Internal helpers for session persistence ----------------------------------

    def _persist_create(self, session: 'TrainingSession') -> None:
        try:
            from app import state as app_state
            if app_state.session_store:
                app_state.session_store.upsert(
                    session_id=session.session_id,
                    environment_id=session.environment_id,
                    algorithm_name=session.algorithm_name,
                    status=session.state.value,
                    created_at=session.created_at,
                    total_timesteps=session.total_timesteps,
                    max_episodes=session.max_episodes,
                    hyperparameters=session.hyperparameters,
                    current_timestep=0,
                )
        except Exception as e:
            logger.warning(f"Failed to persist session create {session.session_id}: {e}")

    def _persist_start(self, session: 'TrainingSession') -> None:
        try:
            from app import state as app_state
            if app_state.session_store:
                app_state.session_store.upsert(
                    session_id=session.session_id,
                    status=session.state.value,
                    started_at=session.started_at,
                    max_episodes=session.max_episodes,
                )
        except Exception as e:
            logger.warning(f"Failed to persist session start {session.session_id}: {e}")

    def _persist_terminal(
        self,
        session_id: str,
        status: str,
        tracker: Optional['PerformanceTracker'] = None,
        final_metrics: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        """Persist a terminal-state summary + metrics snapshot to SQLite."""
        try:
            from app import state as app_state
            if not app_state.session_store:
                return

            session = self.active_sessions.get(session_id)
            if not session:
                return

            duration = None
            if session.started_at and session.completed_at:
                duration = (session.completed_at - session.started_at).total_seconds()

            episodes_completed = None
            final_reward = None
            final_success_rate = None
            metrics_summary = None
            if tracker:
                m = tracker.get_current_metrics(lookback=10000)
                episodes_completed = m.get("episodes_completed", 0)
                final_reward = m.get("max_reward")
                final_success_rate = m.get("success_rate")
                metrics_summary = {
                    "episode_rewards": tracker.episode_rewards,
                    "losses": tracker.loss_values,
                    "episode_lengths": tracker.episode_lengths,
                }

            # The trainer's callback owns the real episode history.  The
            # PerformanceTracker is not fed by the current SB3 training path,
            # so using it alone persisted zero/empty values for otherwise
            # successful runs.  Prefer the final training result and callback
            # data when they are available.
            if final_metrics:
                episodes_completed = final_metrics.get("episodes_completed", episodes_completed)
                final_reward = final_metrics.get("final_reward", final_reward)
                session.current_timestep = final_metrics.get("total_steps", session.current_timestep)

            training_data = self.algorithm_manager.session_training_data.get(session_id)
            if training_data and training_data.episode_data:
                episode_data = training_data.episode_data
                rewards = [float(episode.reward) for episode in episode_data]
                lengths = [int(episode.length) for episode in episode_data]
                metrics_summary = {
                    "episode_rewards": rewards,
                    "losses": (metrics_summary or {}).get("losses", []),
                    "episode_lengths": lengths,
                }
                episodes_completed = len(episode_data)
                # ``final_reward`` is the final completed episode, matching
                # the value emitted by train_algorithm.
                final_reward = rewards[-1]
                if session.success_threshold is not None:
                    final_success_rate = sum(1 for reward in rewards if reward >= session.success_threshold) / len(rewards)
                elif final_metrics and "success_rate" in final_metrics:
                    final_success_rate = final_metrics["success_rate"]
                else:
                    final_success_rate = (
                        sum(1 for reward in rewards if reward > 0) / len(rewards)
                    )

            app_state.session_store.update_terminal(
                session_id=session_id,
                status=status,
                completed_at=session.completed_at,
                episodes_completed=episodes_completed,
                final_reward=final_reward,
                final_success_rate=final_success_rate,
                duration_seconds=duration,
                error_message=error or session.error_message,
                metrics_snapshot=metrics_summary,
                current_timestep=session.current_timestep,
            )
        except Exception as e:
            logger.warning(f"Failed to persist terminal state for {session_id}: {e}")


    def persist_run(self, session_id: str, trainer=None) -> Dict[str, Any]:
        """Save this execution without requiring an explicit checkpoint action."""
        session = self.active_sessions[session_id]
        summary = self.get_session_summary(session_id) or {}
        config = {
            "environment_id": session.environment_id, "algorithm_name": session.algorithm_name,
            "hyperparameters": session.hyperparameters, "total_timesteps": session.total_timesteps,
            "max_episodes": session.max_episodes, "reward_policy_id": session.reward_policy_id,
            "success_threshold": session.success_threshold, "state": session.state.value,
            "created_at": session.created_at.isoformat(),
            "execution_start": getattr(session, "execution_start", None),
            "execution_identity": learner_identity(self.algorithm_manager.get_model(session_id)) if trainer is None else {"scope": "multi-agent identity unavailable"},
        }
        metrics = summary.get("metrics_snapshot") or {}
        history = self.algorithm_manager.session_training_data.get(session_id)
        if history and history.episode_data:
            metrics = dict(metrics, episode_rewards=[float(ep.reward) for ep in history.episode_data], episode_lengths=[int(ep.length) for ep in history.episode_data])
        model = trainer or self.algorithm_manager.get_model(session_id)
        def save(path):
            if model is None:
                raise ValueError("No trained model is available")
            if trainer is not None:
                # Multi-agent trainers emit one file per agent; retain them together.
                import tempfile
                import shutil
                with tempfile.TemporaryDirectory() as temporary:
                    trainer.save(str(Path(temporary) / "agents"))
                    shutil.make_archive(path, "zip", temporary)
            else:
                model.save(path)
        callback = self.algorithm_manager.get_callback(session_id) if trainer is None else None
        trace = callback.loop_trace.snapshot() if callback and callback.loop_trace.metadata["run_id"] == session.run_id else None
        return RunArtifacts().save(session_id, session.run_id or "legacy", save, config, metrics, trace=trace)

    def restore_run(self, session_id: str) -> None:
        """Load the persisted learner under its original session identity."""
        if session_id in self.active_sessions and self.algorithm_manager.get_model(session_id) is not None:
            return
        artifacts = RunArtifacts().latest(session_id)
        if not artifacts or not artifacts.get("model_available"):
            raise ValueError("This run has no persisted model. Older unsaved models cannot be recovered after restart.")
        path = RunArtifacts().file(session_id, artifacts["run_id"], "model.zip")
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifacts.get("model_sha256"):
            raise ValueError("Persisted model checksum does not match")
        algorithm = self.algorithm_manager.algorithm_classes.get(artifacts["algorithm_name"])
        if algorithm is None:
            raise ValueError("Replay loading is unavailable for this trainer; its saved model can be downloaded.")
        model = algorithm.load(str(path))
        self.algorithm_manager.active_models[session_id] = model
        self.algorithm_manager.model_configs[session_id] = artifacts
        self.active_sessions[session_id] = TrainingSession(
            session_id=session_id, environment_id=artifacts["environment_id"],
            algorithm_name=artifacts["algorithm_name"], hyperparameters=artifacts.get("hyperparameters", {}),
            total_timesteps=artifacts.get("total_timesteps", 0), state=TrainingState.COMPLETED,
            created_at=datetime.fromisoformat(artifacts["created_at"]) if artifacts.get("created_at") else datetime.utcnow(),
            run_id=artifacts["run_id"], execution_start=artifacts.get("execution_start"),
        )

    def save_model(self, session_id: str, model_name: str) -> str:
        """Save trained model for a session, including one restored after restart."""
        if session_id not in self.active_sessions:
            self.restore_run(session_id)
        if (
            not isinstance(model_name, str)
            or not model_name.strip()
            or Path(model_name).name != model_name
            or "/" in model_name
            or "\\" in model_name
            or model_name in {".", ".."}
        ):
            raise ValueError("model_name must be a filename, not a path")

        filepath = self.algorithm_manager.save_model(session_id, model_name)
        self._write_checkpoint_manifest(session_id, filepath)
        return filepath

    def _write_checkpoint_manifest(self, session_id: str, filepath: str) -> Dict[str, Any]:
        """Persist a content-addressed manifest for a checkpoint explicitly saved by its owner."""
        session = self.active_sessions[session_id]
        checkpoint = Path(filepath).resolve()
        model_root = Path(MODEL_SAVE_PATH).resolve()
        if not checkpoint.is_file() and Path(str(checkpoint) + ".zip").is_file():
            checkpoint = Path(str(checkpoint) + ".zip")
        if not checkpoint.is_relative_to(model_root) or not checkpoint.is_file():
            raise ValueError("Saved checkpoint must be a file inside MODEL_SAVE_PATH")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        manifest = {
            "checkpoint_id": "ckpt-" + hashlib.sha256(
                f"{session.session_id}:{session.run_id}:{digest}".encode("utf-8")
            ).hexdigest()[:24],
            "checkpoint_path": checkpoint.name,
            "execution_start": getattr(session, "execution_start", None),
            "execution_identity": learner_identity(self.algorithm_manager.get_model(session_id)),
            "checkpoint_sha256": digest,
            "session_id": session.session_id,
            "run_id": session.run_id,
            "source_run_id": session.session_id,
            "environment_id": session.environment_id,
            "algorithm_name": session.algorithm_name,
            "hyperparameters": session.hyperparameters,
            "total_timesteps": session.total_timesteps,
            "max_episodes": session.max_episodes,
            "reward_policy_id": session.reward_policy_id,
            "success_threshold": session.success_threshold,
        }
        manifest_path = checkpoint.with_name(checkpoint.name + ".manifest.json")
        manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        return manifest

    def get_checkpoint_manifest(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        """Return a manifest only while its checkpoint remains under the model root and unchanged."""
        model_root = Path(MODEL_SAVE_PATH).resolve()
        if not model_root.is_dir() or not checkpoint_id:
            return None
        for manifest_path in model_root.glob("*.manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("checkpoint_id") != checkpoint_id:
                    continue
                checkpoint_name = manifest.get("checkpoint_path")
                if not checkpoint_name or Path(checkpoint_name).name != checkpoint_name:
                    return None
                checkpoint = (model_root / checkpoint_name).resolve()
                if not checkpoint.is_relative_to(model_root) or not checkpoint.is_file():
                    return None
                digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                if digest != manifest.get("checkpoint_sha256"):
                    return None
                return manifest
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        return None

    def get_checkpoint_manifest_for_path(self, session_id: str, filepath: str) -> Optional[Dict[str, Any]]:
        """Resolve the trusted manifest for a path just returned by save_model."""
        checkpoint = Path(filepath).resolve()
        if not checkpoint.is_file() and Path(str(checkpoint) + ".zip").is_file():
            checkpoint = Path(str(checkpoint) + ".zip")
        manifest_path = checkpoint.with_name(checkpoint.name + ".manifest.json")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None
        if manifest.get("session_id") != session_id or manifest.get("checkpoint_path") != checkpoint.name:
            return None
        return self.get_checkpoint_manifest(manifest.get("checkpoint_id"))
    
    def save_model_package(self, session_id: str, model_name: str) -> str:
        """Save complete model package as ZIP file."""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        training_stats = {}
        
        # Get training stats from performance tracker if available
        if session.performance_tracker:
            stats = session.performance_tracker.get_current_metrics()
            training_stats = {
                "episodes_completed": stats.get("episodes_completed", 0),
                "mean_reward": stats.get("mean_reward", 0.0),
                "std_reward": stats.get("std_reward", 0.0),
                "min_reward": stats.get("min_reward", 0.0),
                "max_reward": stats.get("max_reward", 0.0),
                "mean_episode_length": stats.get("mean_length", 0.0),
                "fps": stats.get("fps", 0.0),
                "total_training_time": stats.get("total_time", 0.0)
            }
        
        return self.algorithm_manager.save_model_package(session_id, model_name, training_stats)
    
    def load_model_package(self, zip_filepath: str) -> str:
        """Load a complete model package from ZIP file."""
        session_id = self.algorithm_manager.load_model_package(zip_filepath)
        
        # Get model configuration
        model_config = self.algorithm_manager.model_configs.get(session_id, {})
        
        # Create session entry for the loaded model
        session = TrainingSession(
            session_id=session_id,
            environment_id=model_config.get("environment_name", "Unknown"),
            algorithm_name=model_config.get("algorithm", "Unknown"),
            hyperparameters=model_config.get("hyperparameters", {}),
            total_timesteps=model_config.get("total_timesteps", 0),
            state=TrainingState.LOADED,  # Set as LOADED instead of COMPLETED
            created_at=datetime.utcnow()
        )
        
        self.active_sessions[session_id] = session
        
        return session_id
    
    def get_model_config(self, session_id: str) -> Dict[str, Any]:
        """Get model configuration for a session."""
        if session_id not in self.active_sessions:
            return {}
        
        session = self.active_sessions[session_id]
        return {
            "algorithm": session.algorithm_name,
            "environment_name": session.environment_id,
            "hyperparameters": session.hyperparameters,
            "total_timesteps": session.total_timesteps
        }
    
    def load_model(self, filepath: str, environment_id: str) -> str:
        """Load a model and create new session."""
        # Create environment for the model
        temp_session_id = str(uuid.uuid4())
        env = self.environment_manager.create_environment(temp_session_id, environment_id)
        
        try:
            # Load model
            new_session_id = self.algorithm_manager.load_model(filepath, env.env)
            
            # Create session entry
            session = TrainingSession(
                session_id=new_session_id,
                environment_id=environment_id,
                algorithm_name="Loaded",  # Will be updated with actual algorithm
                hyperparameters={},
                total_timesteps=0,
                state=TrainingState.COMPLETED,
                created_at=datetime.utcnow()
            )
            
            self.active_sessions[new_session_id] = session
            
            # Store session ID in Redis
            redis_manager.add_session_id(new_session_id)
            print(f"\033[32mNew session_id created: {new_session_id}\033[0m")
            
            # Clean up temporary environment
            self.environment_manager.close_environment(temp_session_id)
            
            # Create new environment for the loaded model session
            self.environment_manager.create_environment(new_session_id, environment_id)
            
            return new_session_id
            
        except Exception as e:
            # Clean up temporary environment
            self.environment_manager.close_environment(temp_session_id)
            raise
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system status."""
        return {
            "active_sessions": len(self.active_sessions),
            "training_sessions": sum(
                1 for session in self.active_sessions.values()
                if session.state == TrainingState.TRAINING
            ),
            "max_concurrent_sessions": self.max_concurrent_sessions,
            "resource_stats": self.resource_monitor.get_current_stats(),
            "environment_stats": self.environment_manager.get_session_stats(),
            "algorithm_stats": self.algorithm_manager.get_session_stats()
        }
    
    async def run_demo(self, session_id: str, websocket_handler: Callable, 
                      episodes: int = 10, fps: float = 20.0, 
                      episode_selection: Union[str, int] = 'latest') -> bool:
        """Run a demo of the trained agent with episode selection."""
        self.restore_run(session_id)
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        # Allow demo for completed sessions or loaded models
        if session.state not in [TrainingState.COMPLETED, TrainingState.LOADED]:
            # For loaded models, we also allow demo even if state is not specifically set
            if not self.algorithm_manager.get_model(session_id):
                raise ValueError(f"Session {session_id} has no trained model available (state: {session.state})")

        # If a demo is already running or was running, clean it up first to allow replay
        if session_id in self.active_demos:
            logger.info(f"Cleaning up existing demo tracking for session {session_id} before starting new demo")
            # Signal old demo to stop if it's still running
            self.active_demos[session_id].set()
            # Clean up old tracking
            del self.active_demos[session_id]
            if session_id in self.demo_pause_events:
                del self.demo_pause_events[session_id]
            if session_id in self.demo_speed_settings:
                del self.demo_speed_settings[session_id]

        # Clear old frame cache when starting a new demo
        try:
            from rendering.frame_cache import get_frame_cache
            frame_cache = get_frame_cache()
            frame_cache.clear_session(session_id)
            logger.info(f"Cleared old frame cache for session {session_id} before starting new demo")
        except Exception as e:
            logger.warning(f"Failed to clear frame cache for session {session_id}: {e}")

        try:
            # Create demo control events
            demo_stop_event = threading.Event()
            demo_pause_event = threading.Event()
            demo_run_id = uuid.uuid4().hex

            self.active_demos[session_id] = demo_stop_event
            self.demo_pause_events[session_id] = demo_pause_event
            self.demo_speed_settings[session_id] = 1.0
            
            # CRITICAL FIX: Always recreate environment for demo to ensure correct environment
            logger.info(f"[run_demo] Recreating environment for session {session_id} with environment_id={session.environment_id}")
            env = self.environment_manager.create_environment(
                session_id, session.environment_id  # This now uses the updated environment_id
            )
            logger.info(f"[run_demo] Environment created successfully for demo")
            
            # Create thread-safe WebSocket handler
            def demo_websocket_handler(message):
                if self._main_loop and not self._main_loop.is_closed():
                    try:
                        asyncio.run_coroutine_threadsafe(websocket_handler(message), self._main_loop)
                    except Exception as e:
                        logger.error(f"Failed to send demo WebSocket message for session {session_id}: {e}")
                else:
                    logger.warning(f"No main event loop available to send demo message for session {session_id}")
            
            # Run demo in background thread with completion callback
            future = self.executor.submit(
                self.algorithm_manager.run_demo,
                session_id,
                env,
                demo_websocket_handler,
                episodes,
                fps,
                episode_selection,
                demo_stop_event,      # Pass stop event
                demo_pause_event,     # Pass pause event
                self.demo_speed_settings,  # Pass speed settings dict
                demo_run_id
            )

            # Add callback to clean up when demo completes naturally
            def demo_completion_callback(fut):
                try:
                    result = fut.result()
                    artifacts = RunArtifacts().latest(session_id)
                    if artifacts:
                        saved = RunArtifacts().record_video(session_id, artifacts["run_id"], result.get("video_path"))
                        self._send_websocket_message(session_id, "run_artifacts_ready", {"session_id": session_id, "artifacts": saved})
                    logger.info(f"Demo thread completed for session {session_id}")
                    # Clean up demo tracking when thread finishes
                    if session_id in self.active_demos:
                        del self.active_demos[session_id]
                    if session_id in self.demo_pause_events:
                        del self.demo_pause_events[session_id]
                    if session_id in self.demo_speed_settings:
                        del self.demo_speed_settings[session_id]
                    logger.info(f"Cleaned up demo tracking for session {session_id} after natural completion")
                except Exception as e:
                    logger.error(f"Demo thread error for session {session_id}: {e}")
                    # Clean up on error too
                    if session_id in self.active_demos:
                        del self.active_demos[session_id]
                    if session_id in self.demo_pause_events:
                        del self.demo_pause_events[session_id]
                    if session_id in self.demo_speed_settings:
                        del self.demo_speed_settings[session_id]

            future.add_done_callback(demo_completion_callback)

            logger.info(f"Started demo for session {session_id} with episode selection: {episode_selection}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start demo for session {session_id}: {e}")
            # Cleanup on failure
            if session_id in self.active_demos:
                del self.active_demos[session_id]
            if session_id in self.demo_pause_events:
                del self.demo_pause_events[session_id]
            if session_id in self.demo_speed_settings:
                del self.demo_speed_settings[session_id]
            raise
    
    def pause_demo(self, session_id: str) -> bool:
        """Pause an active demo."""
        if session_id not in self.active_demos:
            return False
        
        if session_id in self.demo_pause_events:
            self.demo_pause_events[session_id].set()
            logger.info(f"Paused demo for session {session_id}")
            return True
        
        return False
    
    def resume_demo(self, session_id: str) -> bool:
        """Resume a paused demo.""" 
        if session_id not in self.active_demos:
            return False
        
        if session_id in self.demo_pause_events:
            self.demo_pause_events[session_id].clear()
            logger.info(f"Resumed demo for session {session_id}")
            return True
        
        return False
    
    def stop_demo(self, session_id: str) -> bool:
        """Stop an active demo."""
        if session_id not in self.active_demos:
            return False

        # Signal demo to stop
        self.active_demos[session_id].set()

        # Cleanup
        del self.active_demos[session_id]
        if session_id in self.demo_pause_events:
            del self.demo_pause_events[session_id]
        if session_id in self.demo_speed_settings:
            del self.demo_speed_settings[session_id]

        # CRITICAL FIX: Close demo environment to prevent reuse
        logger.info(f"Closing demo environment for session {session_id}")
        self.environment_manager.close_environment(session_id)

        # DON'T clear frame cache - keep it for post-demo scrubbing
        # Frame cache will be cleared when starting a new training session
        logger.info(f"Stopped demo for session {session_id} (keeping frame cache for scrubbing)")
        return True
    
    def change_demo_speed(self, session_id: str, speed: float) -> bool:
        """Change the playback speed of an active demo."""
        if session_id not in self.active_demos:
            return False

        self.demo_speed_settings[session_id] = speed
        logger.info(f"Changed demo speed for session {session_id} to {speed}x")
        return True

    def _get_environment_wrapper(self, session_id: str):
        """Get environment wrapper for a session (internal helper for job worker)."""
        if session_id not in self.active_sessions:
            logger.warning(f"Cannot get environment wrapper: session {session_id} not found")
            return None

        session = self.active_sessions[session_id]

        try:
            # Create or get environment for this session
            env_wrapper = self.environment_manager.create_environment(
                session_id,
                session.environment_id
            )
            return env_wrapper
        except Exception as e:
            logger.error(f"Error getting environment wrapper for session {session_id}: {e}")
            return None
    
    def shutdown(self):
        """Shutdown the RL manager and clean up resources."""
        logger.info("Shutting down RLManager...")
        
        # Stop all training sessions
        for session_id in list(self.active_sessions.keys()):
            if self.active_sessions[session_id].state in [TrainingState.TRAINING, TrainingState.INITIALIZING, TrainingState.PAUSED]:
                self.stop_training(session_id)
        
        # Unblock paused demos before joining worker threads.
        for event in self.active_demos.values():
            event.set()
        for event in self.demo_pause_events.values():
            event.clear()
        # Shutdown executor
        self.executor.shutdown(wait=True)
        
        # Stop resource monitoring
        self.resource_monitor.stop_monitoring()
        
        # Close all environments
        self.environment_manager.close_all_environments()
        
        logger.info("RLManager shutdown complete")
