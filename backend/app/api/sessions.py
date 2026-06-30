from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app import state

router = APIRouter()


@router.get("/sessions")
async def list_sessions():
    """List training sessions via REST."""
    try:
        sessions = state.rl_manager.list_sessions()
        return JSONResponse(content={"sessions": sessions})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions/{session_id}/status")
async def get_session_status(session_id: str):
    """Get session status via REST."""
    try:
        status = state.rl_manager.get_session_status(session_id)
        return JSONResponse(content={"status": status})
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
