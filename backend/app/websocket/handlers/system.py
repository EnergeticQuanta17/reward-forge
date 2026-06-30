import logging
from datetime import datetime
from typing import Dict, Any

from utils.serialization import create_websocket_message
from utils.redis_utils import redis_manager
from app import state

logger = logging.getLogger(__name__)


def handle_received_session_id(session_id: str):
    if not redis_manager.session_id_exists(session_id):
        redis_manager.add_session_id(session_id)
        print(f"\033[32mNew session_id created: {session_id}\033[0m")


async def handle_get_system_status(connection_id: str, data: Dict[str, Any]):
    """Handle get system status request."""
    try:
        status = state.rl_manager.get_system_status()

        response = create_websocket_message("system_status", {
            "status": status
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to get system status: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_chart_config_request(connection_id: str, data: Dict[str, Any]):
    """Handle chart configuration request."""
    try:
        session_id = data.get("session_id")
        chart_type = data.get("chart_type")
        config_params = data.get("config", {})

        if not session_id or not chart_type:
            raise ValueError("Missing session_id or chart_type")

        handle_received_session_id(session_id)

        chart_config = state.rl_manager.handle_chart_config_request(
            session_id, chart_type, config_params
        )

        response = create_websocket_message("chart_config_response", {
            "session_id": session_id,
            "chart_type": chart_type,
            "config": chart_config
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to get chart configuration: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_export_data_request(connection_id: str, data: Dict[str, Any]):
    """Handle request for exporting training data."""
    try:
        session_id = data.get("session_id")
        export_format = data.get("format", "json")
        data_types = data.get("data_types", ["training_metrics", "model_params"])

        if not session_id:
            raise ValueError("Missing session_id")

        handle_received_session_id(session_id)

        export_data = state.rl_manager.export_training_data(
            session_id, export_format
        )

        response = create_websocket_message("export_data_response", {
            "session_id": session_id,
            "format": export_format,
            "data_types": data_types,
            "export_data": export_data,
            "timestamp": datetime.utcnow().isoformat()
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to export data: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to export data: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
