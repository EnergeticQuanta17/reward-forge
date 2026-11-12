"""Shared application state — initialized once in application.py, imported everywhere."""
import asyncio
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from training.rl_manager import RLManager
    from explainability.handler import ExplainableAIHandler
    from jobs.queue_manager import JobQueueManager
    from app.websocket.connection_manager import ConnectionManager
    from database.session_store import SessionStore
    from database.policy_store import PolicyStore
    from database.lineage_store import LineageStore
    from database.forge_store import ForgeStore
    from forge.orchestrator import ForgeOrchestrator
    from redis import Redis

# These are set by app/application.py during app creation.
rl_manager: "RLManager" = None  # type: ignore[assignment]
explainable_ai_handler: "ExplainableAIHandler" = None  # type: ignore[assignment]
job_queue_manager: "JobQueueManager" = None  # type: ignore[assignment]
manager: "ConnectionManager" = None  # type: ignore[assignment]
redis_conn: "Redis" = None  # type: ignore[assignment]
session_store: "SessionStore" = None  # type: ignore[assignment]
policy_store: "PolicyStore" = None  # type: ignore[assignment]
lineage_store: "LineageStore" = None  # type: ignore[assignment]
forge_store: "ForgeStore" = None  # type: ignore[assignment]
forge_orchestrator: "ForgeOrchestrator" = None  # type: ignore[assignment]

# Main asyncio loop, captured at startup so worker threads can schedule broadcasts.
main_loop: Optional[asyncio.AbstractEventLoop] = None
