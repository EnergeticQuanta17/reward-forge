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
    JudgeChecklist,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_task_events: Dict[str, threading.Event] = {}
_lock = threading.Lock()
# Set when this process is shutting down (e.g. uvicorn hot reload). Waiting threads return
# immediately so the interpreter can exit, but the task rows stay pending/claimed in forge.db
# so the restarted process re-adopts them and an agent mid-task can still submit.
_shutdown = threading.Event()


class AgentTimeout(Exception):
    """Raised when an MCP agent fails to respond to a task within the configured timeout."""
    pass


class AgentWaitAborted(AgentTimeout):
    """Raised when this process stops waiting because it is shutting down; the task stays open."""
    pass


def abort_all_waiters() -> None:
    """Release every thread blocked on an agent task without touching the task rows."""
    _shutdown.set()
    with _lock:
        for evt in _task_events.values():
            evt.set()


def _parse_ts(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def notify_task_completed(task_id: str) -> None:
    """Wake up any thread waiting for this agent task."""
    with _lock:
        evt = _task_events.get(task_id)
        if evt:
            evt.set()


def broadcast_agent_event(event_type: str, data: Dict[str, Any]) -> None:
    """Send real-time event to connected frontend WebSockets."""
    from app.websocket.broadcast import broadcast_event
    broadcast_event(event_type, data)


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
        elif issubclass(schema, (JudgeVerdict, JudgeBatchVerdict, JudgeChecklist)):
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

        from app import state
        store = getattr(state, "forge_store", None) or get_forge_store()
        json_schema = json.dumps(schema.model_json_schema())

        evt = threading.Event()
        task = self._adopt_open_task(store, kind, json_schema, user_prompt, evt)
        if task is not None:
            task_id = task.id
            logger.info(f"Re-adopted open agent task {task_id} ({kind}) for forge {self.forge_id}")
        else:
            task_id = f"task_{uuid.uuid4().hex[:12]}"
            task = AgentTask(
                id=task_id,
                forge_id=self.forge_id,
                kind=kind,
                status="pending",
                system_prompt=system,
                user_prompt=user_prompt,
                json_schema=json_schema,
                image_paths=image_paths or [],
                created_at=utc_now(),
            )
            with _lock:
                _task_events[task_id] = evt
                stale = [
                    t.id for t in store.list_agent_tasks(forge_id=self.forge_id)
                    if self.forge_id and t.status in ("pending", "claimed") and t.id not in _task_events
                ]
            for stale_id in stale:
                # Left by a previous process for a step that has since moved on.
                store.fail_agent_task(stale_id, "Superseded by a newer request after a server restart")
                broadcast_agent_event("forge_task_expired", {"forge_id": self.forge_id, "task_id": stale_id})
            store.create_agent_task(task)
            broadcast_agent_event("forge_task_created", {"forge_id": self.forge_id, "task": task.model_dump()})

        timeout = FORGE_AGENT_TIMEOUT_S
        # An adopted task keeps its original deadline so restarts never extend the wait.
        start_time = _parse_ts(task.created_at) or time.time()

        try:
            while not evt.is_set():
                if _shutdown.is_set():
                    raise AgentWaitAborted(f"Stopped waiting for agent task {task_id}: server shutting down")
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

        if _shutdown.is_set():
            t_row = store.get_agent_task(task_id)
            if not t_row or t_row.status != "completed":
                raise AgentWaitAborted(f"Stopped waiting for agent task {task_id}: server shutting down")

        completed_task = store.get_agent_task(task_id)
        if not completed_task or not completed_task.result:
            raise RuntimeError(f"Agent task {task_id} completed without a result payload")

        parsed = schema.model_validate_json(completed_task.result)
        # In agent mode, cost_usd is None because it runs on the user's external plan
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=None)
        return parsed, usage

    def _adopt_open_task(self, store, kind: str, json_schema: str, user_prompt: str, evt: threading.Event) -> Optional[AgentTask]:
        """Reuse a pending/claimed task left by a previous process for the same request.

        Matches on forge, kind and schema, preferring an identical prompt. For contract and
        reflection (one open request per forge at a time) a single open task of that kind is
        adopted even if the prompt text drifted. Registers ``evt`` atomically so two waiters
        never share one task.
        """
        if not self.forge_id:
            return None
        try:
            open_tasks = [
                t for t in store.list_agent_tasks(forge_id=self.forge_id)
                if t.status in ("pending", "claimed") and t.kind == kind and t.json_schema == json_schema
            ]
        except Exception as e:
            logger.debug(f"Could not list open agent tasks for {self.forge_id}: {e}")
            return None
        with _lock:
            free = [t for t in open_tasks if t.id not in _task_events]
            chosen = next((t for t in free if t.user_prompt == user_prompt), None)
            if chosen is None and kind in ("contract", "reflection") and len(free) == 1:
                chosen = free[0]
            if chosen is not None:
                _task_events[chosen.id] = evt
            return chosen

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
