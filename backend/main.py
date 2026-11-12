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

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=WEBSOCKET_HOST,
        port=WEBSOCKET_PORT,
        reload=True,
        reload_excludes=["logs/*", "rl_backend.log*", "*db", "tests/*", "runs/*", "reward_policies/*"],
        # Without a bound, a reload waits forever for open WebSocket / long-poll clients to
        # disconnect: the old worker never exits, the reloader blocks in waitpid, and port 8000
        # accepts connections that are never served (the "backend hung" incident in the UX audit).
        timeout_graceful_shutdown=5,
        log_level="info",
    )
