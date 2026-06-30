"""
Frame Cache Manager for Timeline Seeking

Stores rendered frames from demo playback to enable timeline scrubbing.
Implements LRU cache with configurable size limits.
"""

import logging
from collections import OrderedDict
from typing import Optional, Dict, Tuple
from dataclasses import dataclass
import threading
import time

logger = logging.getLogger(__name__)


@dataclass
class CachedFrame:
    """Represents a cached frame with metadata."""
    frame_data: str  # Base64 encoded image
    step: int
    episode: int
    reward: float
    total_reward: float
    timestamp: float
    done: bool


class FrameCache:
    """LRU cache for demo frames to enable timeline seeking."""

    def __init__(self, max_frames_per_session: int = 1000, max_sessions: int = 10):
        """
        Initialize frame cache.

        Args:
            max_frames_per_session: Maximum frames to cache per session
            max_sessions: Maximum number of sessions to cache
        """
        self.max_frames_per_session = max_frames_per_session
        self.max_sessions = max_sessions

        # session_id -> OrderedDict[step -> CachedFrame]
        self.session_caches: Dict[str, OrderedDict[int, CachedFrame]] = {}

        # Track session access times for LRU eviction
        self.session_access_times: Dict[str, float] = {}

        # Thread lock for concurrent access
        self.lock = threading.Lock()

        logger.info(f"Initialized FrameCache: max_frames={max_frames_per_session}, max_sessions={max_sessions}")

    def add_frame(self, session_id: str, step: int, frame_data: str,
                  episode: int, reward: float, total_reward: float, done: bool) -> bool:
        """
        Add a frame to the cache.

        Args:
            session_id: Session identifier
            step: Step number in the episode
            frame_data: Base64 encoded frame data
            episode: Episode number
            reward: Step reward
            total_reward: Cumulative reward
            done: Whether episode is complete

        Returns:
            True if frame was cached, False otherwise
        """
        with self.lock:
            # Ensure session cache exists
            if session_id not in self.session_caches:
                # Check if we need to evict old sessions
                if len(self.session_caches) >= self.max_sessions:
                    self._evict_oldest_session()

                self.session_caches[session_id] = OrderedDict()
                logger.info(f"Created frame cache for session {session_id}")

            session_cache = self.session_caches[session_id]

            # Check if we need to evict old frames
            if len(session_cache) >= self.max_frames_per_session:
                # Remove oldest frame (FIFO within session)
                oldest_step = next(iter(session_cache))
                del session_cache[oldest_step]
                logger.debug(f"Evicted frame at step {oldest_step} from session {session_id}")

            # Add frame
            cached_frame = CachedFrame(
                frame_data=frame_data,
                step=step,
                episode=episode,
                reward=reward,
                total_reward=total_reward,
                timestamp=time.time(),
                done=done
            )

            session_cache[step] = cached_frame
            self.session_access_times[session_id] = time.time()

            logger.debug(f"Cached frame for session {session_id}, step {step}, episode {episode}")
            return True

    def get_frame(self, session_id: str, step: int) -> Optional[CachedFrame]:
        """
        Retrieve a frame from the cache.

        Args:
            session_id: Session identifier
            step: Step number to retrieve

        Returns:
            CachedFrame if found, None otherwise
        """
        with self.lock:
            if session_id not in self.session_caches:
                logger.debug(f"No cache found for session {session_id}")
                return None

            session_cache = self.session_caches[session_id]

            if step not in session_cache:
                logger.debug(f"Step {step} not found in cache for session {session_id}")
                return None

            # Update access time
            self.session_access_times[session_id] = time.time()

            frame = session_cache[step]
            logger.debug(f"Retrieved cached frame for session {session_id}, step {step}")
            return frame

    def get_nearest_frame(self, session_id: str, target_step: int) -> Optional[Tuple[int, CachedFrame]]:
        """
        Get the nearest cached frame to the target step.

        Args:
            session_id: Session identifier
            target_step: Target step number

        Returns:
            Tuple of (actual_step, CachedFrame) if found, None otherwise
        """
        with self.lock:
            if session_id not in self.session_caches:
                return None

            session_cache = self.session_caches[session_id]

            if not session_cache:
                return None

            # Find nearest step
            steps = list(session_cache.keys())
            nearest_step = min(steps, key=lambda x: abs(x - target_step))

            # Update access time
            self.session_access_times[session_id] = time.time()

            frame = session_cache[nearest_step]
            logger.debug(f"Retrieved nearest frame for session {session_id}: step {nearest_step} (target was {target_step})")
            return (nearest_step, frame)

    def get_frame_range(self, session_id: str, start_step: int, end_step: int) -> Dict[int, CachedFrame]:
        """
        Get all frames in a step range.

        Args:
            session_id: Session identifier
            start_step: Start of range (inclusive)
            end_step: End of range (inclusive)

        Returns:
            Dictionary mapping step -> CachedFrame
        """
        with self.lock:
            if session_id not in self.session_caches:
                return {}

            session_cache = self.session_caches[session_id]

            result = {
                step: frame
                for step, frame in session_cache.items()
                if start_step <= step <= end_step
            }

            # Update access time
            if result:
                self.session_access_times[session_id] = time.time()

            logger.debug(f"Retrieved {len(result)} frames from session {session_id} (range {start_step}-{end_step})")
            return result

    def has_frame(self, session_id: str, step: int) -> bool:
        """Check if a frame is cached."""
        with self.lock:
            if session_id not in self.session_caches:
                return False
            return step in self.session_caches[session_id]

    def get_cached_steps(self, session_id: str) -> list[int]:
        """Get list of all cached steps for a session."""
        with self.lock:
            if session_id not in self.session_caches:
                return []
            return list(self.session_caches[session_id].keys())

    def clear_session(self, session_id: str) -> bool:
        """
        Clear all cached frames for a session.

        Args:
            session_id: Session identifier

        Returns:
            True if session was cleared, False if not found
        """
        with self.lock:
            if session_id in self.session_caches:
                frame_count = len(self.session_caches[session_id])
                del self.session_caches[session_id]
                if session_id in self.session_access_times:
                    del self.session_access_times[session_id]
                logger.info(f"Cleared {frame_count} cached frames for session {session_id}")
                return True
            return False

    def get_cache_stats(self, session_id: Optional[str] = None) -> dict:
        """
        Get cache statistics.

        Args:
            session_id: Optional session to get stats for (None for all)

        Returns:
            Dictionary with cache statistics
        """
        with self.lock:
            if session_id:
                if session_id not in self.session_caches:
                    return {"error": "Session not found"}

                session_cache = self.session_caches[session_id]
                steps = list(session_cache.keys())

                return {
                    "session_id": session_id,
                    "cached_frames": len(session_cache),
                    "min_step": min(steps) if steps else None,
                    "max_step": max(steps) if steps else None,
                    "last_access": self.session_access_times.get(session_id, 0)
                }
            else:
                return {
                    "total_sessions": len(self.session_caches),
                    "total_frames": sum(len(cache) for cache in self.session_caches.values()),
                    "max_sessions": self.max_sessions,
                    "max_frames_per_session": self.max_frames_per_session,
                    "sessions": list(self.session_caches.keys())
                }

    def _evict_oldest_session(self):
        """Evict the least recently used session (internal use only)."""
        if not self.session_access_times:
            return

        # Find oldest session
        oldest_session = min(
            self.session_access_times.items(),
            key=lambda x: x[1]
        )[0]

        # Remove it
        if oldest_session in self.session_caches:
            frame_count = len(self.session_caches[oldest_session])
            del self.session_caches[oldest_session]
            del self.session_access_times[oldest_session]
            logger.info(f"Evicted session {oldest_session} with {frame_count} frames (LRU)")


# Global frame cache instance
_frame_cache = None
_frame_cache_lock = threading.Lock()


def get_frame_cache(max_frames_per_session: int = 1000, max_sessions: int = 10) -> FrameCache:
    """
    Get the global frame cache instance (singleton).

    Args:
        max_frames_per_session: Maximum frames per session
        max_sessions: Maximum number of sessions

    Returns:
        FrameCache instance
    """
    global _frame_cache

    with _frame_cache_lock:
        if _frame_cache is None:
            _frame_cache = FrameCache(
                max_frames_per_session=max_frames_per_session,
                max_sessions=max_sessions
            )
            logger.info("Created global FrameCache instance")

        return _frame_cache
