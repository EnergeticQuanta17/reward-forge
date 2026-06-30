from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app import state

router = APIRouter()


@router.get("/models")
async def list_saved_models():
    """List saved models via REST."""
    try:
        models = state.rl_manager.algorithm_manager.list_saved_models()
        return JSONResponse(content={"models": models})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
