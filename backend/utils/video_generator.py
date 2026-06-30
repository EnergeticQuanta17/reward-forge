"""
Video Generation Utility for Trained RL Agents

Generates MP4 videos of trained agents demonstrating their learned behavior.
Uses OpenCV for video encoding with H.264 codec.
"""

import os
import logging
import numpy as np
import cv2
from typing import Optional
from datetime import datetime
from core.config import VIDEO_SAVE_PATH, VIDEO_FPS, VIDEO_MAX_DURATION_SECONDS
from utils.action_overlay import draw_action_on_frame

logger = logging.getLogger(__name__)


class VideoGenerator:
    """
    Generates demonstration videos for trained RL agents.

    Features:
    - H.264 encoding for broad compatibility
    - Configurable FPS and duration limits
    - Frame buffering for smooth playback
    - Error handling and logging
    """

    def __init__(
        self,
        save_path: str = VIDEO_SAVE_PATH,
        fps: int = VIDEO_FPS,
        max_duration: int = VIDEO_MAX_DURATION_SECONDS
    ):
        """
        Initialize video generator.

        Args:
            save_path: Directory to save videos
            fps: Frames per second for video
            max_duration: Maximum video duration in seconds
        """
        self.save_path = save_path
        self.fps = fps
        self.max_duration = max_duration
        self.max_frames = fps * max_duration

        # Ensure save directory exists
        os.makedirs(save_path, exist_ok=True)

        logger.info(f"VideoGenerator initialized: path={save_path}, fps={fps}, max_duration={max_duration}s")

    def generate_demo_video(
        self,
        rl_manager,
        algorithm_manager,
        environment_wrapper,
        session_id: str,
        job_id: str,
        job_name: str
    ) -> Optional[str]:
        """
        Generate a demonstration video for a trained agent.

        Args:
            rl_manager: RLManager instance
            algorithm_manager: AlgorithmManager instance with trained model
            environment_wrapper: Environment wrapper for rendering
            session_id: Training session ID
            job_id: Job ID for filename
            job_name: Job name for logging

        Returns:
            Path to generated video file, or None if generation failed
        """
        try:
            logger.info(f"Starting video generation for job {job_id} ({job_name})")

            # Generate filename
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            sanitized_name = "".join(c for c in job_name if c.isalnum() or c in (' ', '-', '_'))[:50]
            filename = f"{job_id}_{sanitized_name}_{timestamp}.mp4"
            video_path = os.path.join(self.save_path, filename)

            # Get model
            model = algorithm_manager.get_model(session_id)
            if not model:
                logger.error(f"No model found for session {session_id}")
                return None

            # Create render environment
            try:
                if hasattr(environment_wrapper, 'create_render_environment'):
                    env = environment_wrapper.create_render_environment()
                else:
                    env = environment_wrapper.env
            except Exception as e:
                logger.warning(f"Could not create render environment: {e}, using regular env")
                env = environment_wrapper.env

            # Initialize video writer (will be created after first frame to get dimensions)
            video_writer = None
            frame_count = 0
            total_reward = 0.0

            # Run one episode and capture frames
            obs, _ = env.reset()
            done = False

            while not done and frame_count < self.max_frames:
                # Get action from model
                action, _ = model.predict(obs, deterministic=True)

                # Convert action for environment
                if hasattr(action, 'item'):
                    if action.size == 1:
                        action = int(action.item())
                    else:
                        action = action.flatten()

                # Take step
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += float(reward)

                # Render frame
                try:
                    frame = env.render()

                    if frame is not None and isinstance(frame, np.ndarray):
                        # Initialize video writer on first frame
                        if video_writer is None:
                            height, width = frame.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264 codec
                            video_writer = cv2.VideoWriter(
                                video_path,
                                fourcc,
                                self.fps,
                                (width, height)
                            )
                            logger.info(f"Initialized video writer: {width}x{height} @ {self.fps}fps (H.264 codec)")

                        # Draw action overlay on frame
                        try:
                            env_id = environment_wrapper.env_id if hasattr(environment_wrapper, 'env_id') else 'unknown'
                            frame = draw_action_on_frame(frame, action, env_id, opacity=0.9)
                        except Exception as overlay_error:
                            logger.warning(f"Failed to draw action overlay on frame {frame_count}: {overlay_error}")

                        # Convert RGB to BGR for OpenCV
                        if len(frame.shape) == 3 and frame.shape[2] == 3:
                            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        else:
                            frame_bgr = frame

                        # Write frame
                        video_writer.write(frame_bgr)
                        frame_count += 1

                except Exception as render_error:
                    logger.warning(f"Error rendering frame {frame_count}: {render_error}")
                    continue

            # Release video writer
            if video_writer is not None:
                video_writer.release()
                logger.info(f"Video generation complete: {frame_count} frames, {total_reward:.2f} reward")
                logger.info(f"Video saved to: {video_path}")
                return video_path
            else:
                logger.error("No frames were captured, video not created")
                return None

        except Exception as e:
            logger.error(f"Error generating video for job {job_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
        finally:
            # Clean up environment if we created it
            try:
                if 'env' in locals():
                    env.close()
            except Exception:
                pass

    def get_video_info(self, video_path: str) -> Optional[dict]:
        """
        Get information about a generated video.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with video info (duration, frames, size), or None if file not found
        """
        try:
            if not os.path.exists(video_path):
                return None

            # Open video
            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                return None

            # Get properties
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0

            cap.release()

            return {
                'duration_seconds': duration,
                'frames': frame_count,
                'fps': fps,
                'width': width,
                'height': height,
                'size_mb': os.path.getsize(video_path) / (1024 * 1024)
            }

        except Exception as e:
            logger.error(f"Error getting video info: {e}")
            return None


# Global instance
_video_generator = None


def get_video_generator() -> VideoGenerator:
    """Get or create global VideoGenerator instance."""
    global _video_generator

    if _video_generator is None:
        _video_generator = VideoGenerator()

    return _video_generator
