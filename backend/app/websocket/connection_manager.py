import asyncio
import uuid
import logging
from typing import Dict

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.session_connections: Dict[str, str] = {}  # session_id -> connection_id

    async def connect(self, websocket: WebSocket) -> str:
        await websocket.accept()
        connection_id = str(uuid.uuid4())
        self.active_connections[connection_id] = websocket
        logger.info(f"\033[32mWebSocket connected: {connection_id}\033[0m")
        return connection_id

    def disconnect(self, connection_id: str):
        if connection_id in self.active_connections:
            del self.active_connections[connection_id]

        # Remove session association
        session_to_remove = None
        for session_id, conn_id in self.session_connections.items():
            if conn_id == connection_id:
                session_to_remove = session_id
                break

        if session_to_remove:
            del self.session_connections[session_to_remove]
            from app import state
            if state.rl_manager:
                state.rl_manager.unregister_websocket_handler(session_to_remove)

        logger.info(f"WebSocket disconnected: {connection_id}")

    async def send_message(self, connection_id: str, message: str):
        if connection_id in self.active_connections:
            websocket = self.active_connections[connection_id]
            await websocket.send_text(message)

    # Upper bound for a single client send during a broadcast. A stalled client (backgrounded
    # tab, half-open TCP) must never hold up job/forge state transitions or other clients.
    BROADCAST_SEND_TIMEOUT_S = 2.0

    async def broadcast_to_all(self, message: str):
        """Send a text message to every connected client concurrently, dropping dead sockets.

        Each send is bounded by ``BROADCAST_SEND_TIMEOUT_S`` and all sends run in parallel,
        so the whole broadcast finishes within that bound no matter how many clients stall.
        """
        targets = list(self.active_connections.items())
        if not targets:
            return

        async def _send(connection_id: str, websocket: WebSocket):
            try:
                await asyncio.wait_for(websocket.send_text(message), timeout=self.BROADCAST_SEND_TIMEOUT_S)
            except Exception as e:
                logger.warning(f"Broadcast to {connection_id} failed or timed out, disconnecting: {e!r}")
                self.disconnect(connection_id)

        await asyncio.gather(*(_send(cid, ws) for cid, ws in targets), return_exceptions=True)

    def associate_session(self, session_id: str, connection_id: str):
        self.session_connections[session_id] = connection_id
