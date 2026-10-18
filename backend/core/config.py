import os
from typing import Dict, Any

# Server Configuration
WEBSOCKET_HOST = os.getenv("WEBSOCKET_HOST", "localhost")
WEBSOCKET_PORT = int(os.getenv("WEBSOCKET_PORT", 8000))
MODEL_SAVE_PATH = os.getenv("MODEL_SAVE_PATH", "./models")
MAX_CONCURRENT_SESSIONS = int(os.getenv("MAX_CONCURRENT_SESSIONS", 4))
DEFAULT_TRAINING_TIMESTEPS = int(os.getenv("DEFAULT_TRAINING_TIMESTEPS", 100000))

# CORS Configuration
# Start with a base list of common local origins
_allowed_origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3001",
    "http://127.0.0.1:8080",
]

# Append origins from an environment variable, split by commas
# e.g., ALLOWED_ORIGINS_EXTRA=http://192.168.1.10:8080,https://my-frontend.com
extra_origins = os.getenv("ALLOWED_ORIGINS_EXTRA")
if extra_origins:
    _allowed_origins.extend([origin.strip() for origin in extra_origins.split(',')])

ALLOWED_ORIGINS = _allowed_origins

# Allow all localhost ports during development (optional, safe for local use)
ALLOWED_ORIGIN_REGEX = os.getenv(
    "ALLOWED_ORIGIN_REGEX",
    r"http://(localhost|127\.0\.0\.1|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}):\d+",
)

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Training Configuration
UPDATE_FREQUENCY = int(os.getenv("UPDATE_FREQUENCY", 10))
CHECKPOINT_FREQUENCY = int(os.getenv("CHECKPOINT_FREQUENCY", 1000))
MAX_EPISODE_LENGTH = int(os.getenv("MAX_EPISODE_LENGTH", 2000))

# Resource Limits
MAX_MEMORY_MB = int(os.getenv("MAX_MEMORY_MB", 4096))
MAX_CPU_PERCENT = int(os.getenv("MAX_CPU_PERCENT", 80))

# Redis Configuration
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", None)
SESSION_IDS_KEY = "active_session_ids"

# Redis Metrics Storage Configuration
# Training metrics are stored in Redis with TTL for completed jobs
REDIS_METRICS_TTL = int(os.getenv("REDIS_METRICS_TTL", 3600))  # 60 minutes in seconds
REDIS_METRICS_KEY_PREFIX = "training_metrics:"

# Video and Model Storage Configuration
# Use absolute path to ensure consistency between main app and RQ workers
# config.py moved to core/ — walk up one level to reach the backend root
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_SAVE_PATH = os.getenv("VIDEO_SAVE_PATH", os.path.join(_project_root, "videos"))

AUTO_SAVE_MODELS = os.getenv("AUTO_SAVE_MODELS", "true").lower() == "true"
AUTO_GENERATE_VIDEOS = os.getenv("AUTO_GENERATE_VIDEOS", "true").lower() == "true"
VIDEO_FPS = int(os.getenv("VIDEO_FPS", 30))
VIDEO_MAX_DURATION_SECONDS = int(os.getenv("VIDEO_MAX_DURATION_SECONDS", 60))  # Max 60 seconds per video

# Session summary persistence (Past Experiments feature).
# SQLite is used (NOT Redis) so terminal-session summaries survive both backend
# restarts and active-session garbage collection. Redis remains a pure ID set.
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION_DB_PATH = os.getenv(
    "SESSION_DB_PATH",
    os.path.join(_project_root, "database", "sessions.db"),
)
# Terminal sessions older than this (in hours) are evicted from the in-memory
# active_sessions dict — their summary row in SQLite keeps them visible in the
# Past Experiments list.
SESSION_GC_MAX_AGE_HOURS = int(os.getenv("SESSION_GC_MAX_AGE_HOURS", 24))

# Evidence-bound policy artifact persistence. Kept separate from session
# summaries so policy resources can evolve without coupling run retention.
POLICY_DB_PATH = os.getenv(
    "POLICY_DB_PATH",
    os.path.join(_project_root, "database", "policies.db"),
)

# Experiment ancestry and ablation resources are isolated from live session
# summaries so drafts and tombstoned provenance survive runtime cleanup.
LINEAGE_DB_PATH = os.getenv(
    "LINEAGE_DB_PATH",
    os.path.join(_project_root, "database", "lineage.db"),
)

# Each training execution keeps its own model/config/metrics/demo folder.
RUN_SAVE_PATH = os.getenv("RUN_SAVE_PATH", os.path.join(_project_root, "runs"))

EVALUATION_SAVE_PATH = os.getenv("EVALUATION_SAVE_PATH", os.path.join(_project_root, "evaluations"))

# Reward Forge store
FORGE_DB_PATH = os.getenv(
    "FORGE_DB_PATH",
    os.path.join(_project_root, "database", "forge.db"),
)
