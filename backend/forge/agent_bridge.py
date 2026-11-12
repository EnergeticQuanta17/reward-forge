import asyncio
import json
import logging
import threading
import time
import uuid
from typing import Type, TypeVar, Tuple, List, Dict, Any, Optional
from pydantic import BaseModel

from database.forge_store import get_forge_store, utc_now
from .config import FORGE_AGENT_TIMEOUT_S
from .models import (
    Usage,
    AgentTask,
    GoalContractDraft,
    ReflectionDraft,
    JudgeVerdict,
    JudgeBatchVerdict,
    RewardCandidateDraft,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_task_events: Dict[str, threading.Event] = {}
_lock = threading.Lock()


class AgentTimeout(Exception):
    """Raised when an MCP agent fails to respond to a task within the configured timeout."""
    pass


def notify_task_completed(task_id: str) -> None:
    """Wake up any thread waiting for this agent task."""
    with _lock:
        evt = _task_events.get(task_id)
        if evt:
            evt.set()


def broadcast_agent_event(event_type: str, data: Dict[str, Any]) -> None:
    """Send real-time event to connected frontend WebSockets."""
    try:
        from app import state
        manager = getattr(state, "manager", None)
        if manager and hasattr(manager, "broadcast_to_all"):
            msg = json.dumps({"type": event_type, "data": data})
            try:
                loop = asyncio.get_running_loop()
                if loop.is_running():
                    asyncio.create_task(manager.broadcast_to_all(msg))
                    return
            except RuntimeError:
                pass

            # Not on event loop thread, try main_loop if available
            loop = getattr(state, "main_loop", None)
            if loop and loop.is_running():
                asyncio.run_coroutine_threadsafe(manager.broadcast_to_all(msg), loop)
    except Exception as e:
        logger.debug(f"Could not broadcast agent event {event_type}: {e}")


class AgentBridgeProvider:
    """
    LLMProvider implementation that delegates reasoning to an external MCP agent (e.g. Claude Code).
    Turns each structured call into an asynchronous AgentTask in SQLite and blocks on a threading.Event
    until the agent submits a validated result.
    """

    def __init__(self, forge_id: str = ""):
        self.forge_id = forge_id

    def _assert_worker_thread(self) -> None:
        """Ensure provider is not executed on an active asyncio event loop thread."""
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                raise RuntimeError(
                    "AgentBridgeProvider methods cannot be called directly on an asyncio event loop thread; "
                    "use await asyncio.to_thread(...)"
                )
        except RuntimeError as re:
            if "no running event loop" not in str(re):
                raise

    def structured(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        effort: str = "high",
        environment_id: str = "CartPole-v1",
        image_paths: Optional[List[str]] = None,
    ) -> Tuple[T, Usage]:
        self._assert_worker_thread()

        # Infer task kind
        kind = "repair"
        if issubclass(schema, GoalContractDraft):
            kind = "contract"
        elif issubclass(schema, ReflectionDraft):
            kind = "reflection"
        elif issubclass(schema, (JudgeVerdict, JudgeBatchVerdict)):
            kind = "judge"
        elif issubclass(schema, RewardCandidateDraft):
            kind = "repair"

        # Format user prompt from messages
        user_parts = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                user_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        user_parts.append(part.get("text", ""))

        user_prompt = "\n\n".join(user_parts) if user_parts else "Please produce structured output for the task."

        task_id = f"task_{uuid.uuid4().hex[:12]}"
        store = get_forge_store()

        task = AgentTask(
            id=task_id,
            forge_id=self.forge_id,
            kind=kind,
            status="pending",
            system_prompt=system,
            user_prompt=user_prompt,
            json_schema=json.dumps(schema.model_json_schema()),
            image_paths=image_paths or [],
            created_at=utc_now(),
        )

        store.create_agent_task(task)
        broadcast_agent_event("forge_task_created", {"forge_id": self.forge_id, "task": task.model_dump()})

        # Register event and wait
        evt = threading.Event()
        with _lock:
            _task_events[task_id] = evt

        timeout = FORGE_AGENT_TIMEOUT_S
        start_time = time.time()

        try:
            while not evt.is_set():
                elapsed = time.time() - start_time
                if elapsed > timeout:
                    store.fail_agent_task(task_id, f"Agent task timed out after {timeout}s")
                    broadcast_agent_event("forge_task_expired", {"forge_id": self.forge_id, "task_id": task_id})
                    raise AgentTimeout(f"Agent task {task_id} expired after {timeout}s")

                # Safety check DB in case of multi-process or external write
                t_row = store.get_agent_task(task_id)
                if t_row:
                    if t_row.status == "completed":
                        break
                    elif t_row.status in ("expired", "cancelled"):
                        raise AgentTimeout(f"Agent task {task_id} was {t_row.status}")

                evt.wait(timeout=2.0)
        finally:
            with _lock:
                _task_events.pop(task_id, None)

        completed_task = store.get_agent_task(task_id)
        if not completed_task or not completed_task.result:
            raise RuntimeError(f"Agent task {task_id} completed without a result payload")

        parsed = schema.model_validate_json(completed_task.result)
        # In agent mode, cost_usd is None because it runs on the user's external plan
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=None)
        return parsed, usage

    def structured_with_images(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        images: List[bytes],
        effort: str = "medium",
        environment_id: str = "CartPole-v1",
        image_paths: Optional[List[str]] = None,
    ) -> Tuple[T, Usage]:
        self._assert_worker_thread()
        return self.structured(
            system=system,
            messages=messages,
            schema=schema,
            effort=effort,
            environment_id=environment_id,
            image_paths=image_paths,
        )
