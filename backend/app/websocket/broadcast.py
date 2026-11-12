"""Thread-safe helper for pushing server events to every connected WebSocket client.

Forge orchestration runs partly on the main asyncio loop and partly in worker
threads (LLM / agent-bridge calls, draft threads). This helper works from both.
"""
import asyncio
import json
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


def broadcast_event(event_type: str, data: Dict[str, Any]) -> None:
    """Fire-and-forget broadcast of ``{"type": event_type, "data": data}`` to all clients."""
    try:
        from app import state

        manager = getattr(state, "manager", None)
        if manager is None:
            return
        msg = json.dumps({"type": event_type, "data": data}, default=str)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if running is not None:
            running.create_task(manager.broadcast_to_all(msg))
            return

        loop = getattr(state, "main_loop", None)
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(manager.broadcast_to_all(msg), loop)
        else:
            logger.debug(f"No running event loop; dropped broadcast {event_type}")
    except Exception as e:  # never let a UI notification break the pipeline
        logger.debug(f"Broadcast of {event_type} failed (ignored): {e}")
