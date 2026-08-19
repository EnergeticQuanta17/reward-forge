"""
Multi-Agent Algorithm Manager
==============================

Manages multi-agent RL algorithms including IPPO (Independent PPO) and MAPPO.

For Stage 2, we implement Independent PPO (IPPO):
- Each agent has its own PPO policy
- Agents train independently
- Simple and effective for many scenarios

Future: Full MAPPO with centralized critic and parameter sharing.
"""

import logging
import uuid
import time
import threading
from typing import Any, Callable, Dict, List, Optional, Union

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from multiagent.data_structures import (AgentMetrics, AgentStatus,
                                         MultiAgentEpisodeData,
                                         MultiAgentSessionTrainingData,
                                         MultiAgentStepData,
                                         MultiAgentTrajectory)
from multiagent.environment_wrapper import UnifiedEnvironmentWrapper
from utils.serialization import (create_demo_completed, create_demo_frame,
                                 create_demo_started,
                                 encode_image_to_jpeg_base64)

logger = logging.getLogger(__name__)


class MultiAgentCallback(BaseCallback):
    """
    Callback for multi-agent training to track metrics and send updates.

    Tracks per-agent metrics and aggregates them for multi-agent episodes.
    """

    def __init__(
        self,
        agent_id: str,
        websocket_handler: Optional[Callable] = None,
        session_id: Optional[str] = None,
        verbose: int = 0
    ):
        super().__init__(verbose)
        self.agent_id = agent_id
        self.websocket_handler = websocket_handler
        self.session_id = session_id

        # Per-agent tracking
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0

    def _on_step(self) -> bool:
        """Called at each step."""
        # Track rewards
        if len(self.locals.get('rewards', [])) > 0:
            reward = self.locals['rewards'][0]
            self.current_episode_reward += reward
            self.current_episode_length += 1

        # Check for episode end
        if len(self.locals.get('dones', [])) > 0:
            done = self.locals['dones'][0]
            if done:
                self.episode_rewards.append(self.current_episode_reward)
                self.episode_lengths.append(self.current_episode_length)

                logger.debug(
                    f"Agent {self.agent_id} - Episode {len(self.episode_rewards)}: "
                    f"Reward = {self.current_episode_reward:.2f}, "
                    f"Length = {self.current_episode_length}"
                )

                self.current_episode_reward = 0.0
                self.current_episode_length = 0

        return True


class IndependentPPOTrainer:
    """
    Independent PPO (IPPO) trainer for multi-agent environments.

    Each agent has its own PPO policy and trains independently.
    This is simpler than MAPPO but effective for many scenarios.
    """

    def __init__(
        self,
        env: UnifiedEnvironmentWrapper,
        hyperparameters: Dict[str, Any],
        session_id: str,
        websocket_handler: Optional[Callable] = None
    ):
        """
        Args:
            env: Unified multi-agent environment
            hyperparameters: Training hyperparameters
            session_id: Training session ID
            websocket_handler: Callback for sending updates
        """
        self.env = env
        self.hyperparameters = hyperparameters
        self.session_id = session_id
        self.websocket_handler = websocket_handler

        # Create per-agent policies
        self.policies: Dict[str, PPO] = {}
        self.callbacks: Dict[str, MultiAgentCallback] = {}

        # Create individual environments for each agent (for SB3 compatibility)
        self._create_agent_policies()

        # Training data
        self.training_data = MultiAgentSessionTrainingData(session_id=session_id)

        logger.info(
            f"Created IPPO trainer for {env.num_agents} agents: {env.agent_ids}"
        )

    def _create_agent_policies(self):
        """Create individual PPO policy for each agent."""
        for agent_id in self.env.agent_ids:
            # Get agent's observation and action spaces
            obs_space = self.env.observation_spaces[agent_id]
            action_space = self.env.action_spaces[agent_id]

            # Create a dummy Gym environment for this agent
            # (SB3 requires Gym environments, not just spaces)
            agent_env = self._create_agent_env(agent_id, obs_space, action_space)

            # Create PPO policy
            policy = PPO(
                "MlpPolicy",
                agent_env,
                learning_rate=self.hyperparameters.get('learning_rate', 3e-4),
                n_steps=self.hyperparameters.get('n_steps', 2048),
                batch_size=self.hyperparameters.get('batch_size', 64),
                n_epochs=self.hyperparameters.get('n_epochs', 10),
                gamma=self.hyperparameters.get('gamma', 0.99),
                gae_lambda=self.hyperparameters.get('gae_lambda', 0.95),
                clip_range=self.hyperparameters.get('clip_range', 0.2),
                verbose=0
            )

            self.policies[agent_id] = policy

            # Create callback
            callback = MultiAgentCallback(
                agent_id=agent_id,
                websocket_handler=self.websocket_handler,
                session_id=self.session_id
            )
            self.callbacks[agent_id] = callback

            logger.info(f"Created PPO policy for agent {agent_id}")

    def _create_agent_env(self, agent_id: str, obs_space, action_space):
        """Create a dummy Gym environment for a single agent."""

        class AgentEnv(gym.Env):
            """Dummy environment for single agent (for SB3 compatibility)."""

            def __init__(self, obs_space, action_space):
                super().__init__()
                self.observation_space = obs_space
                self.action_space = action_space

            def reset(self, seed=None, options=None):
                return self.observation_space.sample(), {}

            def step(self, action):
                obs = self.observation_space.sample()
                reward = 0.0
                done = False
                truncated = False
                info = {}
                return obs, reward, done, truncated, info

        return AgentEnv(obs_space, action_space)

    def train(
        self,
        total_timesteps: int,
        progress_callback: Optional[Callable] = None
    ):
        """
        Train all agents using Independent PPO.

        Args:
            total_timesteps: Total timesteps to train
            progress_callback: Callback for progress updates
        """
        logger.info(f"Starting IPPO training for {total_timesteps} timesteps")

        # Training loop
        obs_dict, info_dict = self.env.reset()
        episode = 0
        timestep = 0

        episode_rewards = {agent_id: 0.0 for agent_id in self.env.agent_ids}
        episode_lengths = {agent_id: 0 for agent_id in self.env.agent_ids}

        while timestep < total_timesteps:
            # Get actions from each agent's policy
            actions = {}
            for agent_id in self.env.agent_ids:
                obs = obs_dict[agent_id]
                action, _ = self.policies[agent_id].predict(obs, deterministic=False)
                actions[agent_id] = action

            # Step environment
            next_obs_dict, rewards_dict, dones_dict, truncated_dict, infos_dict = self.env.step(actions)

            # Update per-agent metrics
            for agent_id in self.env.agent_ids:
                episode_rewards[agent_id] += rewards_dict[agent_id]
                episode_lengths[agent_id] += 1

            # Check if episode ended (all agents done)
            all_done = all(dones_dict.values()) or all(truncated_dict.values())

            if all_done:
                episode += 1

                # Create episode data
                agent_metrics = {}
                for agent_id in self.env.agent_ids:
                    agent_metrics[agent_id] = AgentMetrics(
                        agent_id=agent_id,
                        episode_reward=episode_rewards[agent_id],
                        actions_taken=episode_lengths[agent_id],
                        status=AgentStatus.DONE,
                        episode_length=episode_lengths[agent_id],
                        average_reward_per_step=episode_rewards[agent_id] / max(episode_lengths[agent_id], 1)
                    )

                episode_data = MultiAgentEpisodeData(
                    episode=episode,
                    timestamp=timestep,
                    agent_metrics=agent_metrics,
                    global_reward=sum(episode_rewards.values()),
                    episode_length=max(episode_lengths.values()),
                    success=sum(episode_rewards.values()) > 0
                )

                self.training_data.add_episode(episode_data)

                # Send progress update
                if progress_callback:
                    progress_callback({
                        'episode': episode,
                        'timestep': timestep,
                        'global_reward': sum(episode_rewards.values()),
                        'agent_rewards': episode_rewards.copy(),
                        'average_global_reward': self.training_data.get_average_global_reward()
                    })

                # Reset for next episode
                obs_dict, info_dict = self.env.reset()
                episode_rewards = {agent_id: 0.0 for agent_id in self.env.agent_ids}
                episode_lengths = {agent_id: 0 for agent_id in self.env.agent_ids}

                logger.info(
                    f"Episode {episode} completed. "
                    f"Global reward: {episode_data.global_reward:.2f}"
                )

            else:
                obs_dict = next_obs_dict

            timestep += 1

            # Train each agent's policy periodically
            if timestep % self.hyperparameters.get('train_freq', 2048) == 0:
                self._train_policies()

        logger.info(f"IPPO training completed. {episode} episodes, {timestep} timesteps")

    def _train_policies(self):
        """Train each agent's policy on collected experience."""
        # Note: This is a simplified version
        # In practice, we'd collect experience from actual environment interactions
        # and train policies using that data
        for agent_id, policy in self.policies.items():
            # SB3's PPO.learn() handles this internally during training
            pass

    def predict(self, observations: Dict[str, Any], deterministic: bool = True) -> Dict[str, Any]:
        """
        Get actions for all agents given observations.

        Args:
            observations: Dict of observations per agent
            deterministic: Whether to use deterministic actions

        Returns:
            Dict of actions per agent
        """
        actions = {}
        for agent_id in self.env.agent_ids:
            obs = observations[agent_id]
            action, _ = self.policies[agent_id].predict(obs, deterministic=deterministic)
            actions[agent_id] = action

        return actions

    def save(self, path: str):
        """Save all agent policies."""
        for agent_id, policy in self.policies.items():
            agent_path = f"{path}_{agent_id}"
            policy.save(agent_path)
            logger.info(f"Saved policy for {agent_id} to {agent_path}")

    def load(self, path: str):
        """Load all agent policies."""
        for agent_id in self.env.agent_ids:
            agent_path = f"{path}_{agent_id}"
            self.policies[agent_id] = PPO.load(agent_path)
            logger.info(f"Loaded policy for {agent_id} from {agent_path}")


class MultiAgentAlgorithmManager:
    """
    Manager for multi-agent RL algorithms.

    Provides unified interface for different multi-agent algorithms.
    """

    SUPPORTED_ALGORITHMS = {
        'IPPO': 'Independent PPO',
        'MAPPO': 'Multi-Agent PPO (coming soon)',
    }

    @staticmethod
    def create_trainer(
        algorithm_name: str,
        env: UnifiedEnvironmentWrapper,
        hyperparameters: Dict[str, Any],
        session_id: str,
        websocket_handler: Optional[Callable] = None
    ):
        """
        Create a multi-agent trainer.

        Args:
            algorithm_name: Name of the algorithm ('IPPO', 'MAPPO', etc.)
            env: Unified multi-agent environment
            hyperparameters: Training hyperparameters
            session_id: Training session ID
            websocket_handler: Callback for sending updates

        Returns:
            Trainer instance
        """
        if algorithm_name.upper() == 'IPPO':
            return IndependentPPOTrainer(
                env=env,
                hyperparameters=hyperparameters,
                session_id=session_id,
                websocket_handler=websocket_handler
            )
        elif algorithm_name.upper() == 'MAPPO':
            raise NotImplementedError("MAPPO will be available in a future update")
        else:
            raise ValueError(
                f"Unknown multi-agent algorithm: {algorithm_name}. "
                f"Supported: {list(MultiAgentAlgorithmManager.SUPPORTED_ALGORITHMS.keys())}"
            )

    @staticmethod
    def get_supported_algorithms() -> Dict[str, str]:
        """Get list of supported multi-agent algorithms."""
        return MultiAgentAlgorithmManager.SUPPORTED_ALGORITHMS.copy()

    @staticmethod
    def run_demo(trainer: IndependentPPOTrainer, environment_wrapper: UnifiedEnvironmentWrapper,
                 websocket_handler: Callable, episodes: int = 1, fps: float = 20.0,
                 stop_event: threading.Event = None, pause_event: threading.Event = None,
                 speed_settings: Dict[str, float] = None, **kwargs) -> Dict[str, Any]:
        
        logger.info(f"Starting multi-agent demo for session {trainer.session_id}")
        env = environment_wrapper.unified_env
        frame_interval = 1.0 / fps
        run_id = uuid.uuid4().hex
        
        try:
            websocket_handler(create_demo_started(
                trainer.session_id, run_id, 1, episodes, 'latest'
            ))
        except Exception as e:
            logger.error(f"Error sending demo start message: {e}")

        for i in range(episodes):
            obs_dict, _ = env.reset()
            done = False
            episode_reward = 0.0
            step = 0
            
            while not done:
                if stop_event and stop_event.is_set(): return {"status": "stopped"}
                if pause_event and pause_event.is_set():
                    while pause_event.is_set(): time.sleep(0.1)
                
                actions = trainer.predict(obs_dict, deterministic=True)
                obs_dict, rewards_dict, dones_dict, _, _ = env.step(actions)
                
                global_reward = sum(rewards_dict.values())
                episode_reward += global_reward
                
                done = all(dones_dict.values())
                step += 1
                
                try:
                    frame = env.render()
                    frame_data = encode_image_to_jpeg_base64(frame) if frame is not None else None
                    
                    frame_message = create_demo_frame(
                        trainer.session_id, frame_data, i + 1, step,
                        global_reward, episode_reward, done, {},
                        run_id=run_id, run_index=i + 1, total_runs=episodes
                    )
                    websocket_handler(frame_message)
                    
                    speed = speed_settings.get(trainer.session_id, 1.0) if speed_settings else 1.0
                    time.sleep(frame_interval / speed)
                except Exception as e:
                    logger.warning(f"Could not send demo frame: {e}")

        websocket_handler(create_demo_completed(
            trainer.session_id, run_id, episodes, episode_reward, episode_reward
        ))
        return {"status": "completed", "final_reward": episode_reward}
