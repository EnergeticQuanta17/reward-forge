"""
RLManager Multi-Agent Extensions
=================================

Extension methods for RLManager to support multi-agent training.

This file contains methods that should be added to RLManager for Stage 2.
These methods handle multi-agent session creation and training.

To integrate: Add these methods to the RLManager class in rl_manager.py
"""

import logging
import asyncio
from datetime import datetime
from typing import Dict, Any, Optional, Callable, List

from multiagent.data_structures import (
    MultiAgentEpisodeData,
    AgentMetrics,
    AgentStatus
)

logger = logging.getLogger(__name__)


# ============================================================================
# Methods to add to RLManager class
# ============================================================================

async def create_multi_agent_session(
    self,
    environment_id: str,
    algorithm_name: str,
    hyperparameters: Dict[str, Any],
    total_timesteps: int,
    num_agents: Optional[int] = None,
    agent_type: str = 'homogeneous',
    team_structure: Optional[List[Dict[str, Any]]] = None,
    communication_enabled: bool = False,
    session_id: str = None
) -> str:
    """
    Create a multi-agent training session.

    Args:
        environment_id: Multi-agent environment ID (e.g., 'simple_spread_v3')
        algorithm_name: Algorithm name (e.g., 'IPPO', 'MAPPO')
        hyperparameters: Training hyperparameters
        total_timesteps: Total timesteps to train
        num_agents: Number of agents (auto-detected if None)
        agent_type: 'homogeneous' or 'heterogeneous'
        team_structure: Team assignments for competitive scenarios
        communication_enabled: Whether agents can communicate
        session_id: Optional session ID

    Returns:
        Session ID
    """
    with self.session_lock:
        # Check concurrent session limit
        active_training_sessions = sum(
            1 for session in self.active_sessions.values()
            if session.state in [TrainingState.TRAINING, TrainingState.INITIALIZING]
        )

        if active_training_sessions >= self.max_concurrent_sessions:
            raise ValueError(f"Maximum concurrent sessions ({self.max_concurrent_sessions}) reached")

        # Generate session ID if not provided
        if session_id is None:
            import time
            import random
            session_id = f"sessionid-{int(time.time() * 1000)}-{''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=9))}"

        # Detect number of agents from environment if not provided
        if num_agents is None:
            from multiagent.environment_wrapper import get_multi_agent_env_info
            env_info = get_multi_agent_env_info(environment_id)
            if env_info:
                num_agents = env_info.num_agents if isinstance(env_info.num_agents, int) else env_info.num_agents[0]
            else:
                # Default to creating environment to detect
                try:
                    temp_env = self.environment_manager.create_unified_environment(environment_id)
                    num_agents = temp_env.num_agents
                    temp_env.close()
                except Exception as e:
                    logger.error(f"Failed to detect number of agents: {e}")
                    num_agents = 1

        # Import TrainingSession and TrainingState
        from training.rl_manager import TrainingSession, TrainingState

        # Create session
        session = TrainingSession(
            session_id=session_id,
            environment_id=environment_id,
            algorithm_name=algorithm_name,
            hyperparameters=hyperparameters,
            total_timesteps=total_timesteps,
            state=TrainingState.IDLE,
            created_at=datetime.utcnow(),
            # Multi-agent fields
            mode='multi-agent',
            num_agents=num_agents,
            agent_type=agent_type,
            team_structure=team_structure,
            communication_enabled=communication_enabled
        )

        self.active_sessions[session_id] = session

        # Store session ID in Redis
        from utils.redis_utils import redis_manager
        redis_manager.add_session_id(session_id)
        print(f"\033[32mNew multi-agent session created: {session_id}\033[0m")
        print(f"\033[36m  Environment: {environment_id}, Agents: {num_agents}, Algorithm: {algorithm_name}\033[0m")

        logger.info(
            f"Created multi-agent training session {session_id}: "
            f"{num_agents} agents, {agent_type}, {algorithm_name}"
        )
        return session_id


def _run_multi_agent_training(self, session_id: str):
    """
    Run multi-agent training in background thread.

    This method handles the training loop for multi-agent environments.
    """
    logger.info(f"[_run_multi_agent_training] Starting for session {session_id}")
    session = self.active_sessions[session_id]

    try:
        # Send initialization message
        self._send_websocket_message(session_id, "training_initializing", {
            "session_id": session_id,
            "environment_id": session.environment_id,
            "algorithm_name": session.algorithm_name,
            "mode": "multi-agent",
            "num_agents": session.num_agents
        })

        # Create unified multi-agent environment
        logger.info(f"Creating multi-agent environment: {session.environment_id}")
        unified_env = self.environment_manager.create_unified_environment(
            session.environment_id,
            mode='multi-agent'
        )

        # Verify it's actually multi-agent
        if not unified_env.is_multi_agent:
            raise ValueError(f"Environment {session.environment_id} is not multi-agent")

        logger.info(
            f"Created multi-agent environment with {unified_env.num_agents} agents: "
            f"{unified_env.agent_ids}"
        )

        # Create multi-agent trainer
        from multiagent.algorithm_manager import MultiAgentAlgorithmManager

        def progress_callback(progress_data):
            """Callback for training progress updates."""
            # Send multi-agent training update
            self._send_websocket_message(session_id, "multi_agent_training_update", {
                "session_id": session_id,
                "episode": progress_data['episode'],
                "timestep": progress_data['timestep'],
                "global_reward": progress_data['global_reward'],
                "agent_rewards": progress_data['agent_rewards'],
                "average_global_reward": progress_data['average_global_reward'],
                "mode": "multi-agent",
                "num_agents": session.num_agents
            })

        trainer = MultiAgentAlgorithmManager.create_trainer(
            algorithm_name=session.algorithm_name,
            env=unified_env,
            hyperparameters=session.hyperparameters,
            session_id=session_id,
            websocket_handler=self.websocket_handlers.get(session_id)
        )

        logger.info(f"Created {session.algorithm_name} trainer for session {session_id}")

        # Update state
        session.state = TrainingState.TRAINING

        # Send training start success message
        self._send_websocket_message(session_id, "training_start_success", {
            "session_id": session_id,
            "environment_id": session.environment_id,
            "algorithm_name": session.algorithm_name,
            "mode": "multi-agent",
            "num_agents": session.num_agents,
            "agent_ids": unified_env.agent_ids
        })

        # Run training
        logger.info(f"Starting training for {session.total_timesteps} timesteps")
        trainer.train(
            total_timesteps=session.total_timesteps,
            progress_callback=progress_callback
        )

        # Training completed
        session.state = TrainingState.COMPLETED
        session.completed_at = datetime.utcnow()

        # Send completion message
        self._send_websocket_message(session_id, "training_complete", {
            "session_id": session_id,
            "final_metrics": {
                "episodes_completed": len(trainer.training_data.episode_data),
                "average_global_reward": trainer.training_data.get_average_global_reward(),
                "best_global_reward": trainer.training_data.best_global_reward,
                "agent_statistics": trainer.training_data.agent_statistics
            }
        })

        # Save model
        model_path = f"models/{session_id}_multi_agent"
        trainer.save(model_path)
        logger.info(f"Saved multi-agent model to {model_path}")

        # Close environment
        unified_env.close()

        logger.info(f"Multi-agent training completed for session {session_id}")

    except Exception as e:
        logger.error(f"Multi-agent training failed for session {session_id}: {e}")
        import traceback
        traceback.print_exc()

        session.state = TrainingState.FAILED
        session.error_message = str(e)

        self._send_websocket_message(session_id, "training_failed", {
            "session_id": session_id,
            "error": str(e)
        })


# ============================================================================
# Helper method to determine training mode
# ============================================================================

def _get_training_mode(self, session_id: str) -> str:
    """Determine if session is single-agent or multi-agent."""
    session = self.active_sessions.get(session_id)
    if session:
        return session.mode
    return 'single-agent'


# ============================================================================
# Modified start_training to support both modes
# ============================================================================

async def start_training_unified(self, session_id: str, websocket_handler: Callable) -> bool:
    """
    Start training for a session (single-agent or multi-agent).

    This method replaces the original start_training and automatically
    detects whether to use single-agent or multi-agent training.
    """
    logger.info(f"[start_training_unified] Starting for session {session_id}")

    if session_id not in self.active_sessions:
        raise ValueError(f"Session {session_id} not found")

    session = self.active_sessions[session_id]

    # Register WebSocket handler
    self.register_websocket_handler(session_id, websocket_handler)

    # Create pause and stop events
    import threading
    self.training_pause_events[session_id] = threading.Event()
    self.training_stop_events[session_id] = threading.Event()

    # Update session state
    from training.rl_manager import TrainingState
    session.state = TrainingState.INITIALIZING
    session.started_at = datetime.utcnow()

    # Determine training mode and submit appropriate method
    if session.mode == 'multi-agent':
        logger.info(f"Starting multi-agent training for session {session_id}")
        future = self.executor.submit(self._run_multi_agent_training, session_id)
    else:
        logger.info(f"Starting single-agent training for session {session_id}")
        future = self.executor.submit(self._run_training, session_id)

    self.training_futures[session_id] = future
    logger.info(f"Training started for session {session_id}")
    return True


# ============================================================================
# Instructions for Integration
# ============================================================================

"""
To integrate these methods into RLManager:

1. Add the following imports to rl_manager.py:
   from multi_agent_data_structures import (
       MultiAgentEpisodeData,
       AgentMetrics,
       AgentStatus
   )

2. Add these methods to the RLManager class:
   - create_multi_agent_session()
   - _run_multi_agent_training()
   - _get_training_mode()
   - start_training_unified() (optional, or modify existing start_training)

3. Modify the existing start_training() method to check session.mode
   and call _run_multi_agent_training() for multi-agent sessions.

Example modification to existing start_training():
```python
async def start_training(self, session_id: str, websocket_handler: Callable) -> bool:
    # ... existing validation code ...

    # Determine training mode
    session = self.active_sessions[session_id]
    if session.mode == 'multi-agent':
        future = self.executor.submit(self._run_multi_agent_training, session_id)
    else:
        future = self.executor.submit(self._run_training, session_id)

    # ... rest of existing code ...
```
"""
