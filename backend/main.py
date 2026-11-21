import os
import warnings

# Force headless operation before any imports that might trigger pygame
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
# Disable any X11 display to prevent GUI initialization
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']

import logging

import uvicorn

# Suppress pygame pkg_resources deprecation warning
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)

from utils.monitoring import setup_logging
from app.application import create_app
from core.config import WEBSOCKET_HOST, WEBSOCKET_PORT


def setup_detailed_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | %(funcName)s | %(message)s',
    )


setup_detailed_logging()

app = create_app()


@app.on_event("shutdown")
async def _stop_forge_loops():
    """Let the process exit promptly on reload: forge loops resume from forge.db/Redis on startup."""
    from app import state
    from forge.agent_bridge import abort_all_waiters

    # Release threads waiting on MCP agent tasks (drafts included); task rows stay open.
    abort_all_waiters()
    orchestrator = getattr(state, "forge_orchestrator", None)
    if orchestrator is not None:
        try:
            await orchestrator.shutdown()
        except Exception as e:
            logging.getLogger(__name__).warning(f"Forge orchestrator shutdown failed: {e}")


_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))

# Only *.py changes trigger a reload (uvicorn's default include). uvicorn always watches the
# whole working directory, and its directory excludes only work as absolute paths, so list
# every directory that is not server source: tests, the venv, and everything training jobs
# write to (runs, models, videos, metrics, reward policies, logs). Otherwise a test edit, a
# pip install, or a worker writing run output mid-forge would restart the server.
RELOAD_EXCLUDE_DIRS = [
    "tests", "venv", ".venv", "runs", "models", "videos", "metrics", "evaluations",
    "reward_policies", "logs", "__pycache__", "demo", "scripts", ".pytest_cache", "database",
]
RELOAD_EXCLUDES = [
    os.path.join(_BACKEND_DIR, d) for d in RELOAD_EXCLUDE_DIRS if os.path.isdir(os.path.join(_BACKEND_DIR, d))
] + ["*.db", "*.db-journal", "*.db-wal", "*.jsonl", "*.log", "*.log.*", "test_*.py", "*_test.py"]


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=WEBSOCKET_HOST,
        port=WEBSOCKET_PORT,
        reload=True,
        reload_excludes=RELOAD_EXCLUDES,
        # Without a bound, a reload waits forever for open WebSocket / long-poll clients to
        # disconnect: the old worker never exits, the reloader blocks in waitpid, and port 8000
        # accepts connections that are never served (the "backend hung" incident in the UX audit).
        timeout_graceful_shutdown=5,
        log_level="info",
    )
