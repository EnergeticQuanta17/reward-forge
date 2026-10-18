import os
import base64
import logging
from typing import Dict, Any

from utils.serialization import create_websocket_message
from utils.redis_utils import redis_manager
from app import state

logger = logging.getLogger(__name__)


def handle_received_session_id(session_id: str):
    if not redis_manager.session_id_exists(session_id):
        redis_manager.add_session_id(session_id)
        print(f"\033[32mNew session_id created: {session_id}\033[0m")


async def handle_save_model(connection_id: str, data: Dict[str, Any]):
    """Handle save model request."""
    try:
        session_id = data.get("session_id")
        model_name = data.get("model_name")

        if not session_id or not model_name:
            raise ValueError("Missing session_id or model_name")

        handle_received_session_id(session_id)

        filepath = state.rl_manager.save_model(session_id, model_name)
        manifest = state.rl_manager.get_checkpoint_manifest_for_path(session_id, filepath)

        response = create_websocket_message("model_saved", {
            "session_id": session_id,
            "model_name": model_name,
            "filepath": filepath,
            "checkpoint_id": manifest.get("checkpoint_id") if manifest else None,
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to save model: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_save_model_package(connection_id: str, data: Dict[str, Any]):
    """Handle save model package request."""
    try:
        session_id = data.get("session_id")
        model_name = data.get("model_name")

        if not session_id or not model_name:
            raise ValueError("Missing session_id or model_name")

        handle_received_session_id(session_id)

        zip_filepath = state.rl_manager.save_model_package(session_id, model_name)

        with open(zip_filepath, "rb") as f:
            zip_data = base64.b64encode(f.read()).decode('utf-8')

        response = create_websocket_message("model_package_saved", {
            "session_id": session_id,
            "model_name": model_name,
            "zip_filepath": zip_filepath,
            "zip_filename": os.path.basename(zip_filepath),
            "zip_data": zip_data
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to save model package: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_load_model_package(connection_id: str, data: Dict[str, Any]):
    """Handle load model package request."""
    try:
        filename = data.get("filename")
        zip_data = data.get("zip_data")

        if not filename or not zip_data:
            raise ValueError("Missing filename or zip_data")

        zip_bytes = base64.b64decode(zip_data)

        temp_zip_path = f"./models/uploaded_{filename}"
        os.makedirs("./models", exist_ok=True)

        with open(temp_zip_path, "wb") as f:
            f.write(zip_bytes)

        session_id = state.rl_manager.load_model_package(temp_zip_path)

        response = create_websocket_message("model_loaded", {
            "session_id": session_id,
            "filename": filename,
            "config": state.rl_manager.get_model_config(session_id)
        })

        await state.manager.send_message(connection_id, response)

        try:
            os.remove(temp_zip_path)
        except Exception:
            pass

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to load model package: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_load_model(connection_id: str, data: Dict[str, Any]):
    """Handle load model request."""
    try:
        filepath = data.get("filepath")
        environment_id = data.get("environment_id")

        if not filepath or not environment_id:
            raise ValueError("Missing filepath or environment_id")

        session_id = state.rl_manager.load_model(filepath, environment_id)

        state.manager.associate_session(session_id, connection_id)

        response = create_websocket_message("model_loaded", {
            "session_id": session_id,
            "filepath": filepath,
            "environment_id": environment_id
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        error_response = create_websocket_message("error", {
            "message": f"Failed to load model: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
