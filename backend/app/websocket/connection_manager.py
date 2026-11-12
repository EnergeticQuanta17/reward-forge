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

    async def broadcast_to_all(self, message: str):
        """Send a text message to every connected client, dropping dead sockets."""
        for connection_id, websocket in list(self.active_connections.items()):
            try:
                await websocket.send_text(message)
            except Exception as e:
                logger.debug(f"Broadcast to {connection_id} failed, disconnecting: {e}")
                self.disconnect(connection_id)

    def associate_session(self, session_id: str, connection_id: str):
        self.session_connections[session_id] = connection_id
