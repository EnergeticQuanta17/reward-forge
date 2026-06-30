"""
Training Metrics Persistence Utility

Handles storage and retrieval of training metrics to/from Redis with TTL.
Metrics are stored with expiry to prevent Redis from growing indefinitely.
"""

import json
import logging
from typing import Dict, Any, Optional
from redis import Redis
from core.config import REDIS_METRICS_TTL, REDIS_METRICS_KEY_PREFIX

logger = logging.getLogger(__name__)


class MetricsPersistence:
    """
    Manages persistence of training metrics to Redis.

    Features:
    - Automatic TTL expiry (default 60 minutes)
    - JSON serialization of complex metrics
    - Error handling with logging
    - Session-based key organization
    """

    def __init__(self, redis_conn: Redis, ttl: int = REDIS_METRICS_TTL):
        """
        Initialize metrics persistence.

        Args:
            redis_conn: Redis connection instance
            ttl: Time-to-live in seconds for stored metrics
        """
        self.redis = redis_conn
        self.ttl = ttl
        self.key_prefix = REDIS_METRICS_KEY_PREFIX

        logger.info(f"MetricsPersistence initialized with TTL={ttl}s")

    def _get_key(self, session_id: str) -> str:
        """Generate Redis key for session metrics."""
        return f"{self.key_prefix}{session_id}"

    def save_metrics(self, session_id: str, metrics_data: Dict[str, Any]) -> bool:
        """
        Save training metrics to Redis with TTL.

        Args:
            session_id: Training session ID
            metrics_data: Training metrics dictionary (must be JSON serializable)

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            key = self._get_key(session_id)

            # Serialize metrics to JSON
            metrics_json = json.dumps(metrics_data)

            # Save to Redis with expiry
            self.redis.setex(key, self.ttl, metrics_json)

            logger.info(f"Saved metrics for session {session_id} (TTL={self.ttl}s, size={len(metrics_json)} bytes)")
            return True

        except Exception as e:
            logger.error(f"Failed to save metrics for session {session_id}: {e}")
            return False

    def get_metrics(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve training metrics from Redis.

        Args:
            session_id: Training session ID

        Returns:
            Metrics dictionary if found, None otherwise
        """
        try:
            key = self._get_key(session_id)

            # Get from Redis
            metrics_json = self.redis.get(key)

            if not metrics_json:
                logger.debug(f"No metrics found for session {session_id}")
                return None

            # Deserialize from JSON
            metrics_data = json.loads(metrics_json)

            logger.debug(f"Retrieved metrics for session {session_id}")
            return metrics_data

        except Exception as e:
            logger.error(f"Failed to retrieve metrics for session {session_id}: {e}")
            return None

    def delete_metrics(self, session_id: str) -> bool:
        """
        Delete metrics from Redis.

        Args:
            session_id: Training session ID

        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            key = self._get_key(session_id)
            self.redis.delete(key)

            logger.debug(f"Deleted metrics for session {session_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete metrics for session {session_id}: {e}")
            return False

    def update_ttl(self, session_id: str, new_ttl: int) -> bool:
        """
        Update TTL for existing metrics.

        Args:
            session_id: Training session ID
            new_ttl: New TTL in seconds

        Returns:
            True if updated successfully, False otherwise
        """
        try:
            key = self._get_key(session_id)

            # Check if key exists
            if not self.redis.exists(key):
                logger.warning(f"Cannot update TTL: metrics not found for session {session_id}")
                return False

            # Update expiry
            self.redis.expire(key, new_ttl)

            logger.debug(f"Updated TTL for session {session_id} to {new_ttl}s")
            return True

        except Exception as e:
            logger.error(f"Failed to update TTL for session {session_id}: {e}")
            return False

    def get_remaining_ttl(self, session_id: str) -> Optional[int]:
        """
        Get remaining TTL for metrics.

        Args:
            session_id: Training session ID

        Returns:
            Remaining TTL in seconds, None if not found or no expiry set
        """
        try:
            key = self._get_key(session_id)
            ttl = self.redis.ttl(key)

            if ttl == -2:  # Key doesn't exist
                return None
            elif ttl == -1:  # Key exists but has no expiry
                return None
            else:
                return ttl

        except Exception as e:
            logger.error(f"Failed to get TTL for session {session_id}: {e}")
            return None


# Global instance for easy import
_metrics_persistence = None


def get_metrics_persistence(redis_conn: Redis = None) -> MetricsPersistence:
    """
    Get or create global MetricsPersistence instance.

    Args:
        redis_conn: Redis connection (required on first call)

    Returns:
        MetricsPersistence instance
    """
    global _metrics_persistence

    if _metrics_persistence is None:
        if redis_conn is None:
            raise ValueError("redis_conn required for first initialization")
        _metrics_persistence = MetricsPersistence(redis_conn)

    return _metrics_persistence
