import asyncio
import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from redis import Redis

from core.config import (
    ALLOWED_ORIGINS,
    ALLOWED_ORIGIN_REGEX,
    MAX_CONCURRENT_SESSIONS,
    VIDEO_SAVE_PATH,
    EVALUATION_SAVE_PATH,
    REDIS_HOST,
    REDIS_PORT,
    REDIS_DB,
    REDIS_PASSWORD,
)
from training.rl_manager import RLManager
from explainability.handler import ExplainableAIHandler
from jobs.queue_manager import JobQueueManager
from app import state
from app.websocket.connection_manager import ConnectionManager
from database.session_store import get_session_store
from database.policy_store import get_policy_store
from database.lineage_store import get_lineage_store

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    # --- FastAPI instance ---
    app = FastAPI(
        title="RL Playground Backend",
        description="Reinforcement Learning Training Backend with WebSocket Support",
        version="1.0.0",
    )

    # --- CORS ---
    from app.security import ReadOnlyGateMiddleware, cors_origins_from_env
    app.add_middleware(ReadOnlyGateMiddleware)  # added first => runs inside CORS, so 403s still carry CORS headers
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_ORIGINS) + cors_origins_from_env(),
        allow_origin_regex=ALLOWED_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Static files ---
    logger.info(f"VIDEO SAVE_PATH: {VIDEO_SAVE_PATH}")
    os.makedirs(VIDEO_SAVE_PATH, exist_ok=True)
    os.makedirs("./metrics", exist_ok=True)
    os.makedirs(EVALUATION_SAVE_PATH, exist_ok=True)
    app.mount("/evaluations", StaticFiles(directory=EVALUATION_SAVE_PATH), name="evaluations")
    app.mount("/videos", StaticFiles(directory=VIDEO_SAVE_PATH), name="videos")
    app.mount("/metrics", StaticFiles(directory="./metrics"), name="metrics")

    # --- Shared state ---
    state.manager = ConnectionManager()
    state.rl_manager = RLManager(max_concurrent_sessions=MAX_CONCURRENT_SESSIONS)
    state.session_store = get_session_store()
    state.policy_store = get_policy_store()
    state.lineage_store = get_lineage_store()
    from database.forge_store import get_forge_store
    from forge.orchestrator import get_forge_orchestrator
    state.forge_store = get_forge_store()
    state.forge_orchestrator = get_forge_orchestrator()
    logger.info("SQLite session store initialized for Past Experiments feature")
    state.explainable_ai_handler = ExplainableAIHandler(state.rl_manager)
    state.redis_conn = Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, password=REDIS_PASSWORD, decode_responses=False)
    state.job_queue_manager = JobQueueManager(
        rl_manager=state.rl_manager,
        redis_conn=state.redis_conn,
        max_concurrent=3,
        broadcast_callback=_broadcast_job_message,
    )
    logger.info("Job Queue Manager initialized")

    # --- WebSocket endpoint ---
    from app.websocket.endpoint import websocket_endpoint
    app.websocket("/ws")(websocket_endpoint)

    # --- REST routers ---
    from app.api import health, sessions, environments, algorithms, models, xrl, jobs, policies, lineage, studies, forge, agent
    for router in [
        health.router,
        sessions.router,
        environments.router,
        algorithms.router,
        models.router,
        xrl.router,
        jobs.router,
        policies.router,
        lineage.router,
        studies.router,
        forge.router,
        agent.router,
    ]:
        app.include_router(router)

    # Direct route alias for forge capabilities without /api
    app.get("/forge/capabilities")(forge.get_capabilities)

    # --- Lifecycle events ---
    @app.on_event("startup")
    async def startup_event():
        logger.info("RL Playground Backend starting up...")
        loop = asyncio.get_running_loop()
        state.main_loop = loop
        state.rl_manager.set_main_event_loop(loop)
        from app.websocket.endpoint import start_redis_pubsub_listener
        start_redis_pubsub_listener(loop)
        try:
            await state.forge_orchestrator.resume_all()
        except Exception as e:
            logger.warning(f"Could not resume active forges on startup: {e}")
        try:
            from app.api.forge import resume_interrupted_drafts
            resume_interrupted_drafts()
        except Exception as e:
            logger.warning(f"Could not resume interrupted drafts on startup: {e}")
        logger.info("All systems initialized successfully")

    @app.on_event("shutdown")
    async def shutdown_event():
        logger.info("RL Playground Backend shutting down...")
        state.job_queue_manager.shutdown()
        state.rl_manager.shutdown()
        logger.info("Shutdown complete")

    return app


async def _broadcast_job_message(message: str):
    """Broadcast a message to all connected WebSocket clients."""
    await state.manager.broadcast_to_all(message)
