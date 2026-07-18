from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app import state
from utils.serialization import sanitize_data_for_json

router = APIRouter()


@router.get("/environments")
async def get_environments():
    """Get available environments via REST."""
    try:
        categories = state.rl_manager.environment_manager.get_environment_categories()
        available_envs = state.rl_manager.environment_manager.get_available_environments()

        # Gymnasium exposes unbounded Box spaces as +/-Infinity.  Starlette
        # correctly rejects those values, which previously made the entire
        # environment endpoint fail even for CartPole clients.
        return JSONResponse(content=sanitize_data_for_json({
            "categories": categories,
            "available_environments": available_envs
        }))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
