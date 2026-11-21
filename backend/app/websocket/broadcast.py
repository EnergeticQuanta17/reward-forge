"""Thread-safe helper for pushing server events to every connected WebSocket client.

Forge orchestration runs partly on the main asyncio loop and partly in worker
threads (LLM / agent-bridge calls, draft threads). This helper works from both.
"""
import asyncio
import json
import logging
from typing import Any, Awaitable, Dict, Optional, Set

logger = logging.getLogger(__name__)

# Strong references to in-flight fire-and-forget broadcast tasks. The event loop only keeps
# weak references to tasks, so an unreferenced task can be garbage-collected mid-send.
_background_tasks: Set["asyncio.Task[Any]"] = set()


def spawn_background(coro: Awaitable[Any], loop: Optional[asyncio.AbstractEventLoop] = None) -> "asyncio.Task[Any]":
    """Schedule ``coro`` on the running loop without awaiting it, keeping a strong reference.

    Exceptions are logged instead of surfacing as "Task exception was never retrieved".
    """
    task = (loop or asyncio.get_running_loop()).create_task(coro)
    _background_tasks.add(task)

    def _done(t: "asyncio.Task[Any]") -> None:
        _background_tasks.discard(t)
        if not t.cancelled() and t.exception() is not None:
            logger.debug(f"Background broadcast failed (ignored): {t.exception()!r}")

    task.add_done_callback(_done)
    return task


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
            spawn_background(manager.broadcast_to_all(msg), running)
            return

        loop = getattr(state, "main_loop", None)
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(manager.broadcast_to_all(msg), loop)
        else:
            logger.debug(f"No running event loop; dropped broadcast {event_type}")
    except Exception as e:  # never let a UI notification break the pipeline
        logger.debug(f"Broadcast of {event_type} failed (ignored): {e}")
