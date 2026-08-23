from fastapi import APIRouter, HTTPException, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

from app import state

router = APIRouter()


class SessionRenameRequest(BaseModel):
    name: str


@router.get("/sessions")
async def list_sessions():
    """List all training sessions — active in-memory + persisted terminal rows."""
    try:
        sessions = state.rl_manager.list_sessions()
        return JSONResponse(content={"sessions": sessions})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get a single session summary — active in-memory or persisted in SQLite."""
    try:
        summary = state.rl_manager.get_session_summary(session_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
        return JSONResponse(content=summary)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/sessions/{session_id}")
@router.put("/sessions/{session_id}")
async def rename_session(session_id: str, request: SessionRenameRequest):
    """Rename a training session / experiment."""
    try:
        if not request.name.strip():
            raise HTTPException(status_code=400, detail="Experiment name cannot be empty")
        
        success = state.rl_manager.rename_session(session_id, request.name.strip())
        if not success:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
        
        summary = state.rl_manager.get_session_summary(session_id)
        return JSONResponse(content={"success": True, "message": "Experiment renamed", "session": summary})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a training session / experiment permanently."""
    try:
        success = state.rl_manager.delete_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
        return JSONResponse(content={"success": True, "message": f"Experiment {session_id} deleted"})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions/{session_id}/status")
async def get_session_status(session_id: str):
    """Get raw session status from in-memory dict only (legacy endpoint)."""
    try:
        status = state.rl_manager.get_session_status(session_id)
        return JSONResponse(content={"status": status})
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

