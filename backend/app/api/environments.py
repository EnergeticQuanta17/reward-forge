from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app import state

router = APIRouter()


@router.get("/environments")
async def get_environments():
    """Get available environments via REST."""
    try:
        categories = state.rl_manager.environment_manager.get_environment_categories()
        available_envs = state.rl_manager.environment_manager.get_available_environments()

        return JSONResponse(content={
            "categories": categories,
            "available_environments": available_envs
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
