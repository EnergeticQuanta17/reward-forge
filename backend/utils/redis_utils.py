import redis
import json
import logging
from typing import Set, Optional
from core.config import REDIS_HOST, REDIS_PORT, REDIS_DB, REDIS_PASSWORD, SESSION_IDS_KEY

logger = logging.getLogger(__name__)

class RedisManager:
    """Manager for Redis operations related to session management."""
    
    def __init__(self):
        self.redis_client = None
        self._connect()
    
    def _connect(self):
        """Connect to Redis server."""
        try:
            self.redis_client = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                db=REDIS_DB,
                password=REDIS_PASSWORD,
                decode_responses=True
            )
            # Test connection
            self.redis_client.ping()
            logger.info(f"Connected to Redis at {REDIS_HOST}:{REDIS_PORT}")
        except redis.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            self.redis_client = None
    
    def is_connected(self) -> bool:
        """Check if Redis is connected."""
        return self.redis_client is not None
    
    def add_session_id(self, session_id: str) -> bool:
        """Add a session ID to the Redis set."""
        if not self.is_connected():
            return False
        
        try:
            result = self.redis_client.sadd(SESSION_IDS_KEY, session_id)
            if result == 1:  # New element added
                print(f"\033[92mNew session ID added: {session_id}\033[0m")  # Green ANSI color
                logger.info(f"Added new session ID to Redis: {session_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to add session ID to Redis: {e}")
            return False
    
    def remove_session_id(self, session_id: str) -> bool:
        """Remove a session ID from the Redis set."""
        if not self.is_connected():
            return False
        
        try:
            self.redis_client.srem(SESSION_IDS_KEY, session_id)
            logger.info(f"Removed session ID from Redis: {session_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to remove session ID from Redis: {e}")
            return False
    
    def get_all_session_ids(self) -> Set[str]:
        """Get all session IDs from Redis."""
        if not self.is_connected():
            return set()
        
        try:
            session_ids = self.redis_client.smembers(SESSION_IDS_KEY)
            return set(session_ids) if session_ids else set()
        except Exception as e:
            logger.error(f"Failed to get session IDs from Redis: {e}")
            return set()
    
    def session_id_exists(self, session_id: str) -> bool:
        """Check if a session ID exists in Redis."""
        if not self.is_connected():
            return False
        
        try:
            return self.redis_client.sismember(SESSION_IDS_KEY, session_id)
        except Exception as e:
            logger.error(f"Failed to check session ID in Redis: {e}")
            return False
    
    def get_session_count(self) -> int:
        """Get the count of session IDs in Redis."""
        if not self.is_connected():
            return 0
        
        try:
            return self.redis_client.scard(SESSION_IDS_KEY)
        except Exception as e:
            logger.error(f"Failed to get session count from Redis: {e}")
            return 0

# Global Redis manager instance
redis_manager = RedisManager()
