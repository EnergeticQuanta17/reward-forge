from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app import state

router = APIRouter()


@router.get("/algorithms")
async def get_algorithms():
    """Get available algorithms via REST."""
    try:
        algorithms = state.rl_manager.algorithm_manager.get_available_algorithms()
        return JSONResponse(content={"algorithms": algorithms})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
