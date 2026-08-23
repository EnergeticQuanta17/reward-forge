from typing import Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import state
from training.plugin_manager import plugin_manager
from utils.serialization import sanitize_data_for_json

router = APIRouter()


class RegisterPluginRequest(BaseModel):
    code: str = Field(..., description="Python source code defining the Gymnasium environment class")
    env_id: Optional[str] = Field(None, description="Optional custom environment specification ID (e.g. MyEnv-v0)")
    env_name: Optional[str] = Field(None, description="Optional human-readable environment display name")
    max_episode_steps: Optional[int] = Field(200, description="Max episode steps before truncation")


@router.get("/environments")
async def get_environments():
    """Get available environments via REST."""
    try:
        categories = state.rl_manager.environment_manager.get_environment_categories()
        available_envs = state.rl_manager.environment_manager.get_available_environments()

        return JSONResponse(content=sanitize_data_for_json({
            "categories": categories,
            "available_environments": available_envs
        }))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/environments/templates")
async def get_environment_templates():
    """Get built-in starter templates for custom environment plugins."""
    try:
        templates = plugin_manager.get_starter_templates()
        return JSONResponse(content=sanitize_data_for_json({
            "templates": templates
        }))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/environments/plugin")
async def register_environment_plugin(req: RegisterPluginRequest):
    """
    Validate, compile, run dry-run rollout tests, and dynamically register
    a custom Gymnasium environment plugin.
    """
    try:
        plugin_info = plugin_manager.validate_and_register_plugin(
            code=req.code,
            env_id=req.env_id,
            env_name=req.env_name,
            max_episode_steps=req.max_episode_steps or 200,
            persist=True,
            env_manager=state.rl_manager.environment_manager
        )
        return JSONResponse(content=sanitize_data_for_json({
            "success": True,
            "message": f"Successfully validated and registered plugin '{plugin_info['name']}' ({plugin_info['id']})",
            "plugin": plugin_info
        }))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error registering plugin: {str(e)}")


@router.get("/environments/custom")
async def list_custom_environments():
    """List all registered custom plugin environments."""
    try:
        plugins = plugin_manager.list_plugins()
        return JSONResponse(content=sanitize_data_for_json({
            "custom_environments": plugins
        }))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/environments/custom/{env_id}")
async def get_custom_environment(env_id: str):
    """Get metadata and source code for a custom environment plugin."""
    try:
        plugins = {p["id"]: p for p in plugin_manager.list_plugins()}
        if env_id not in plugins:
            raise HTTPException(status_code=404, detail=f"Custom environment '{env_id}' not found.")
        code = plugin_manager.get_plugin_code(env_id)
        return JSONResponse(content=sanitize_data_for_json({
            "plugin": plugins[env_id],
            "code": code
        }))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/environments/custom/{env_id}")
async def delete_custom_environment(env_id: str):
    """Delete a custom environment plugin and unregister it."""
    try:
        deleted = plugin_manager.delete_plugin(
            env_id=env_id,
            env_manager=state.rl_manager.environment_manager
        )
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Custom environment '{env_id}' not found.")
        return JSONResponse(content=sanitize_data_for_json({
            "success": True,
            "message": f"Custom environment '{env_id}' deleted successfully."
        }))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
