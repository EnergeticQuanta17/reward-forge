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
from typing import Dict, Any, Optional
import traceback
from datetime import datetime
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from redis import Redis
from training.rl_manager import RLManager
from training.run_artifacts import RunArtifacts
from database.session_store import get_session_store
from app import state as app_state
from jobs.models import Job, JobStatus
from core.config import (
    MAX_CONCURRENT_SESSIONS,
    MODEL_SAVE_PATH, VIDEO_SAVE_PATH
)
from forge.config import FORGE_EVAL_MAX_STEPS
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

    def __init__(self, redis_conn=None):
        """Initialize job executor with RLManager instance."""
        if redis_conn is not None:
            self.redis = redis_conn
        else:
            try:
                from rq import get_current_connection
                self.redis = get_current_connection()
            except Exception:
                self.redis = None
            if self.redis is None:
                redis_host = os.environ.get('REDIS_HOST', 'localhost')
                redis_port = int(os.environ.get('REDIS_PORT', 6379))
                redis_db = int(os.environ.get('REDIS_DB', 0))
                self.redis = Redis(host=redis_host, port=redis_port, db=redis_db)
        app_state.session_store = get_session_store()
        self.compute: Optional[Dict[str, Any]] = None  # forge compute settings of the current job
        self.gpu_lock = None
        self.rl_manager = RLManager(max_concurrent_sessions=MAX_CONCURRENT_SESSIONS)
        self.loop = self._get_or_create_event_loop()
        self.rl_manager.set_main_event_loop(self.loop)

        # Initialize utilities
        self.metrics_persistence = get_metrics_persistence(self.redis)
        self.video_generator = get_video_generator()

        # Ensure directories exist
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

        # Step budget vs episode budget
        if job.totalTimesteps is not None and job.totalTimesteps > 0:
            total_timesteps = job.totalTimesteps
            max_episodes = None
        else:
            total_timesteps = 20000
            max_episodes = job.episodes

        # Forge jobs (search, validation, baseline) use the configured compute settings
        # (FORGE_DEVICE / FORGE_N_ENVS / FORGE_VEC_ENV); every other job keeps the legacy path.
        compute = None
        if job.tags and job.tags.get("evaluate") == "forge":
            from training.compute import compute_settings_for_job, apply_torch_threads
            settings = compute_settings_for_job(job.environment)
            apply_torch_threads(settings.torch_threads)
            compute = settings.to_dict()
            logger.info(f"Forge compute settings for job {job.id}: {compute}")
            if str(compute.get("device", "")).startswith("cuda"):
                # Shared GPU lock: CUDA training jobs may share the GPU with each other, never with a
                # local VLM/LLM server (which takes the lock exclusively). Released in execute_training_job.
                from forge.gpu_lock import GPULock
                self.gpu_lock = GPULock().acquire(shared=True, what=f"training job {job.id}")
        self.compute = compute

        # Create RLManager session
        session_id = await self.rl_manager.create_session(
            environment_id=job.environment,
            algorithm_name=job.algorithm,
            hyperparameters=job.hyperparameters or {},
            total_timesteps=total_timesteps,
            max_episodes=max_episodes,
            reward_policy_id=job.rewardPolicyId,
            seed=job.seed,
            compute=compute,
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
            max_episodes=max_episodes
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

        # Completion state can precede disk recording. Await the actual training
        # future so queues publish only after all artifacts have been finalized.
        future = self.rl_manager.training_futures.get(session_id)
        if future:
            await asyncio.wrap_future(future)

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

        # Get episode terms from callback if available and persist
        try:
            callback = self.rl_manager.algorithm_manager.get_callback(session_id)
            if callback and getattr(callback, "episode_term_history", None):
                final_metrics["episode_terms"] = callback.episode_term_history
                artifacts = RunArtifacts().latest(session_id)
                if artifacts:
                    lines = [json.dumps(t) for t in callback.episode_term_history]
                    RunArtifacts().save_text(session_id, artifacts["run_id"], "episode_terms.jsonl", "\n".join(lines))
                    final_metrics["episode_terms_path"] = str(RunArtifacts().file(session_id, artifacts["run_id"], "episode_terms.jsonl"))
        except Exception as e:
            logger.warning(f"Could not persist episode_terms: {e}")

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

        # GPU (mjx) backend: Brax PPO in the JAX worker process instead of RLManager/SB3.
        from jobs.gpu_training import is_gpu_job, execute_gpu_job
        if is_gpu_job(job):
            logger.info(f"Job {job_id} runs on the GPU (mjx) backend")
            return execute_gpu_job(executor, job_id)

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

        # RLManager already saved execution-scoped model/config/metrics/video.
        artifacts = RunArtifacts().latest(session_id) if session_id else None
        model_path = None
        if artifacts:
            if artifacts.get("model_available"):
                model_path = str(RunArtifacts().file(session_id, artifacts["run_id"], "model.zip"))
                job.modelPath = model_path
            job.videoPath = artifacts.get("video_url")

            # Persist episode_terms.jsonl if available
            episode_terms = final_metrics.get("episode_terms")
            if episode_terms:
                try:
                    lines = [json.dumps(t) for t in episode_terms]
                    RunArtifacts().save_text(session_id, artifacts["run_id"], "episode_terms.jsonl", "\n".join(lines))
                    final_metrics["episode_terms_path"] = str(RunArtifacts().file(session_id, artifacts["run_id"], "episode_terms.jsonl"))
                except Exception as e:
                    logger.warning(f"Failed to persist episode_terms.jsonl: {e}")

            # Run Forge evaluation in worker if tagged
            if job.tags and job.tags.get("evaluate") == "forge" and model_path:
                try:
                    logger.info(f"Executing Forge evaluation inside worker for job {job_id}")
                    from policy_loop.evaluator import evaluate_generic
                    from rewards.policy_manager import get_reward_policy_manager
                    
                    policy_mgr = get_reward_policy_manager()
                    reward_policy = None
                    if job.rewardPolicyId:
                        reward_policy = policy_mgr.load_policy(job.environment, job.rewardPolicyId)
                    
                    fitness_spec = (job.hyperparameters or {}).get("fitness_spec")
                    if not fitness_spec and job.tags.get("fitness_spec"):
                        fitness_spec = json.loads(job.tags["fitness_spec"])
                    if not fitness_spec and reward_policy and reward_policy.metadata:
                        fitness_spec = reward_policy.metadata.get("fitness_spec")
                    
                    role = job.tags.get("role", "search")
                    if role in ("validation", "baseline"):
                        eval_seeds = [11, 23, 37, 41, 59]
                    else:
                        # Rank search candidates on the preset's eval_episodes, not a single rollout.
                        try:
                            n_eval = max(1, int(job.tags.get("eval_episodes", 5)))
                        except (TypeError, ValueError):
                            n_eval = 5
                        eval_seeds = [42 + i for i in range(n_eval)]
                    video_stem = f"forge-eval-{job.id}"
                    
                    eval_result = evaluate_generic(
                        checkpoint_path=Path(model_path),
                        environment_id=job.environment,
                        algorithm_id=job.algorithm,
                        seeds=eval_seeds,
                        max_steps=FORGE_EVAL_MAX_STEPS,
                        fitness_spec=fitness_spec,
                        reward_policy=reward_policy,
                        video_dir=Path(VIDEO_SAVE_PATH),
                        video_stem=video_stem,
                        keyframes=6
                    )
                    
                    # Provenance: how this candidate was trained (device, parallel envs). Evaluation
                    # itself is unchanged (CPU, FORGE_EVAL_MAX_STEPS, fixed seeds).
                    eval_result["training_compute"] = executor.compute or {
                        "device": "sb3-default", "n_envs": 1, "vec_env": "dummy", "trainer_backend": "sb3"}
                    RunArtifacts().save_json(session_id, artifacts["run_id"], "forge_evaluation.json", eval_result)
                    eval_result["evaluation_path"] = str(RunArtifacts().file(session_id, artifacts["run_id"], "forge_evaluation.json"))
                    final_metrics["forge_evaluation"] = eval_result
                    if eval_result.get("video_url"):
                        job.videoPath = eval_result["video_url"]
                    logger.info(f"Forge evaluation completed successfully for job {job_id}")
                except Exception as eval_err:
                    logger.error(f"Forge evaluation failed for job {job_id}: {eval_err}\n{traceback.format_exc()}")
                    final_metrics["forge_evaluation_error"] = str(eval_err)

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
        if job.videoPath:
            logger.info(f"  Video: {job.videoPath}")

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

    finally:
        # Free the learner (and any CUDA memory) so the next stage -- e.g. a local VLM judge --
        # can use the GPU. The RQ work-horse also exits after the job, which frees the rest.
        try:
            from training.compute import release_training_resources
            session_id = None
            try:
                session_id = executor.load_job_from_redis(job_id).sessionId
            except Exception:
                pass
            report = release_training_resources(executor.rl_manager, session_id)
            if report.get("cuda"):
                logger.info(f"Released GPU memory after job {job_id}: {report}")
        except Exception as release_err:
            logger.warning(f"Resource release after job {job_id} failed: {release_err}")
        finally:
            if executor.gpu_lock is not None:
                executor.gpu_lock.release()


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
