"""
RQ Worker Script for Training Job Execution

This script is executed by RQ workers to run training jobs.
It integrates with RLManager for actual training and sends progress updates
back to the JobQueueManager via Redis.

Usage:
    # Start a worker (from terminal)
    rq worker high normal low --burst

    # Start 3 workers for max concurrency of 3
    rq worker high normal low --burst &
    rq worker high normal low --burst &
    rq worker high normal low --burst &
"""

import os

# Force headless operation before any imports that might trigger pygame
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
# Disable any X11 display to prevent GUI initialization
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']

import asyncio
import logging
import sys
from typing import Dict, Any
import traceback
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from redis import Redis
from training.rl_manager import RLManager
from jobs.models import Job, JobStatus
from core.config import (
    MAX_CONCURRENT_SESSIONS, AUTO_SAVE_MODELS, AUTO_GENERATE_VIDEOS,
    MODEL_SAVE_PATH, VIDEO_SAVE_PATH
)
from utils.metrics_persistence import get_metrics_persistence
from utils.video_generator import get_video_generator
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)
logger = logging.getLogger(__name__)


class JobExecutor:
    """
    Executes training jobs within RQ worker context.

    Handles the complete lifecycle:
    1. Load job from Redis
    2. Create RLManager session
    3. Execute training with progress callbacks
    4. Update job status in Redis
    5. Clean up resources
    """

    def __init__(self):
        """Initialize job executor with RLManager instance."""
        self.redis = Redis(host='localhost', port=6379, db=0)
        self.rl_manager = RLManager(max_concurrent_sessions=MAX_CONCURRENT_SESSIONS)
        self.loop = self._get_or_create_event_loop()
        self.rl_manager.set_main_event_loop(self.loop)

        # Initialize utilities
        self.metrics_persistence = get_metrics_persistence(self.redis)
        self.video_generator = get_video_generator()

        # Ensure directories exist
        import os
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs(VIDEO_SAVE_PATH, exist_ok=True)

        logger.info("JobExecutor initialized with RLManager")

    def _get_or_create_event_loop(self):
        try:
            return asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop

    def load_job_from_redis(self, job_id: str) -> Job:
        """
        Load job data from Redis.

        Args:
            job_id: Job ID to load

        Returns:
            Job instance

        Raises:
            ValueError: If job not found in Redis
        """
        job_json = self.redis.hget('job_queue:jobs', job_id)
        if not job_json:
            raise ValueError(f"Job {job_id} not found in Redis")

        job = Job.from_json(job_json.decode('utf-8'))
        logger.info(f"Loaded job {job_id} from Redis: {job.name}")
        return job

    def save_job_to_redis(self, job: Job):
        """
        Save updated job data to Redis.

        Args:
            job: Job instance to save
        """
        try:
            self.redis.hset('job_queue:jobs', job.id, job.to_json())
        except Exception as e:
            logger.error(f"Error saving job {job.id} to Redis: {e}")

    def publish_job_event(self, event_type: str, job_id: str, data: Dict[str, Any]):
        """
        Publish job event to Redis pub/sub for real-time updates.

        The main application subscribes to these events to broadcast via WebSocket.

        Args:
            event_type: Event type (started, updated, completed, failed)
            job_id: Job ID
            data: Event data
        """
        try:
            event = {
                'type': event_type,
                'job_id': job_id,
                'data': data
            }
            self.redis.publish('job_queue:events', json.dumps(event))
        except Exception as e:
            logger.error(f"Error publishing event {event_type} for job {job_id}: {e}")

    async def execute_training(self, job: Job) -> Dict[str, Any]:
        """
        Execute the training job using RLManager.

        Args:
            job: Job instance with training parameters

        Returns:
            Final training metrics

        Raises:
            Exception: If training fails
        """
        logger.info(f"Starting training for job {job.id}: {job.name}")

        # Create RLManager session
        session_id = await self.rl_manager.create_session(
            environment_id=job.environment,
            algorithm_name=job.algorithm,
            hyperparameters=job.hyperparameters or {},
            total_timesteps=20000,  # Will be overridden by max_episodes
            max_episodes=job.episodes
        )

        logger.info(f"Created RLManager session {session_id} for job {job.id}")

        # Update job with session ID
        job.sessionId = session_id
        job.status = JobStatus.RUNNING
        self.save_job_to_redis(job)

        # Publish job started event
        self.publish_job_event('job_started', job.id, {
            'session_id': session_id,
            'job': job.to_dict()
        })

        # Create progress callback for WebSocket updates
        def training_progress_callback(message: str):
            """
            Called by RLManager on each training update.

            Publishes events to Redis pub/sub for WebSocket broadcasting.
            """
            try:
                # Parse the message to extract metrics
                import json
                msg_data = json.loads(message)

                if msg_data.get('type') == 'training_update':
                    update_data = msg_data.get('data', {})

                    # Update job progress
                    job.update_progress(
                        current_episode=update_data.get('episode', 0),
                        average_reward=update_data.get('average_reward', 0.0),
                        best_reward=update_data.get('best_reward', 0.0),
                        time_elapsed=int(update_data.get('elapsed_time_seconds', 0)),
                        estimated_time_remaining=int(update_data.get('estimated_time_remaining_seconds', 0))
                    )

                    # Save updated job
                    self.save_job_to_redis(job)

                    # Publish training update event
                    self.publish_job_event('job_updated', job.id, {
                        'job': job.to_dict(),
                        'metrics': update_data
                    })

            except Exception as e:
                logger.error(f"Error in training progress callback: {e}")

        # Wrap the callback for async compatibility
        async def async_progress_callback(message: str):
            training_progress_callback(message)

        # Start training
        success = await self.rl_manager.start_training(
            session_id,
            async_progress_callback,
            max_episodes=job.episodes
        )

        if not success:
            raise Exception("Failed to start training")

        # Wait for training to complete
        # RLManager runs training in background thread, we need to wait for it
        import time
        while True:
            session_status = self.rl_manager.get_session_status(session_id)
            state = session_status.get('state')

            if state == 'completed':
                logger.info(f"Training completed for job {job.id}")
                break
            elif state == 'failed':
                error_msg = session_status.get('error_message', 'Unknown error')
                raise Exception(f"Training failed: {error_msg}")
            elif state == 'stopped':
                raise Exception("Training was stopped")

            # Wait before checking again
            await asyncio.sleep(1)

        # Get final metrics
        final_metrics = {
            'episodes_completed': job.currentEpisode,
            'average_reward': job.averageReward,
            'best_reward': job.bestReward,
            'total_time': job.timeElapsed
        }

        # Export comprehensive metrics from algorithm manager
        try:
            comprehensive_metrics = self.rl_manager.algorithm_manager.export_session_data(
                session_id=session_id,
                algorithm=job.algorithm,
                environment=job.environment,
                hyperparameters=job.hyperparameters or {}
            )
            final_metrics['comprehensive_metrics'] = comprehensive_metrics
        except Exception as e:
            logger.warning(f"Could not export comprehensive metrics: {e}")

        return final_metrics


def execute_training_job(job_id: str, **kwargs):
    """
    Main entry point for RQ worker to execute a training job.

    This function is called by RQ workers when they pick up a job.

    Args:
        job_id: ID of the job to execute

    Raises:
        Exception: If job execution fails
    """
    logger.info(f"=== RQ Worker starting job {job_id} ===")

    executor = JobExecutor()

    try:
        # Load job from Redis
        job = executor.load_job_from_redis(job_id)

        logger.info(f"Job {job_id} loaded. About to start execution.")

        # Execute training
        final_metrics = executor.loop.run_until_complete(executor.execute_training(job))

        # Post-training steps: Save metrics, model, and video
        session_id = job.sessionId

        # 1. Save training metrics to Redis with TTL
        if session_id and 'comprehensive_metrics' in final_metrics:
            try:
                logger.info(f"Saving training metrics to Redis for session {session_id}")
                executor.metrics_persistence.save_metrics(
                    session_id,
                    final_metrics['comprehensive_metrics']
                )
                logger.info(f"Training metrics saved successfully for session {session_id}")
            except Exception as e:
                logger.error(f"Failed to save metrics to Redis: {e}")

        # 2. Save model weights
        model_path = None
        if AUTO_SAVE_MODELS and session_id:
            try:
                logger.info(f"Saving model weights for job {job_id}")
                model_name = f"job_{job_id}_{job.name}"
                model_path = executor.rl_manager.algorithm_manager.save_model(
                    session_id,
                    model_name
                )
                job.modelPath = model_path
                logger.info(f"Model saved to: {model_path}")
            except Exception as e:
                logger.error(f"Failed to save model: {e}")

        # 3. Generate demonstration video
        video_path = None
        if AUTO_GENERATE_VIDEOS and session_id:
            try:
                logger.info(f"Generating demonstration video for job {job_id}")

                # Get environment wrapper from RL manager
                env_wrapper = executor.rl_manager._get_environment_wrapper(session_id)

                if env_wrapper:
                    video_path = executor.video_generator.generate_demo_video(
                        rl_manager=executor.rl_manager,
                        algorithm_manager=executor.rl_manager.algorithm_manager,
                        environment_wrapper=env_wrapper,
                        session_id=session_id,
                        job_id=job_id,
                        job_name=job.name
                    )

                    if video_path:
                        job.videoPath = os.path.basename(video_path)
                        logger.info(f"Video saved to: {video_path}")

                        # Log video info
                        video_info = executor.video_generator.get_video_info(video_path)
                        if video_info:
                            logger.info(
                                f"Video info: {video_info['duration_seconds']:.1f}s, "
                                f"{video_info['frames']} frames, "
                                f"{video_info['size_mb']:.2f}MB"
                            )
                    else:
                        logger.warning("Video generation returned None")
                else:
                    logger.warning(f"Could not get environment wrapper for session {session_id}")

            except Exception as e:
                logger.error(f"Failed to generate video: {e}")
                import traceback
                logger.error(traceback.format_exc())

        # Mark job as completed
        job.status = JobStatus.COMPLETED
        job.completedAt = datetime.utcnow().isoformat()
        executor.save_job_to_redis(job)

        # Publish completion event
        executor.publish_job_event('job_completed', job_id, {
            'job': job.to_dict(),
            'final_metrics': final_metrics,
            'model_path': model_path,
            'video_path': job.videoPath
        })

        logger.info(f"=== Job {job_id} completed successfully ===")
        if model_path:
            logger.info(f"  Model: {model_path}")
        if video_path:
            logger.info(f"  Video: {video_path}")

    except Exception as e:
        logger.error(f"=== Job {job_id} failed: {e} ===")
        logger.error(traceback.format_exc())

        try:
            # Load job to update status
            job = executor.load_job_from_redis(job_id)
            job.status = JobStatus.FAILED
            job.errorMessage = str(e)
            job.completedAt = datetime.utcnow().isoformat()
            executor.save_job_to_redis(job)

            # Publish failure event
            executor.publish_job_event('job_failed', job_id, {
                'job': job.to_dict(),
                'error': str(e)
            })

        except Exception as save_error:
            logger.error(f"Error saving failed job status: {save_error}")

        # Re-raise exception so RQ marks job as failed
        raise


# For testing purposes
if __name__ == '__main__':
    """
    Test execution of a job.

    Usage:
        python job_worker.py <job_id>
    """
    if len(sys.argv) < 2:
        print("Usage: python job_worker.py <job_id>")
        sys.exit(1)

    job_id = sys.argv[1]
    execute_training_job(job_id)
