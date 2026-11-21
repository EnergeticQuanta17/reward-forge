import re
from fastapi import APIRouter, HTTPException, Body, Request
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from training.run_artifacts import RunArtifacts
from pydantic import BaseModel
from typing import Optional

from app import state

router = APIRouter()


class SessionRenameRequest(BaseModel):
    name: str


_HEAVY_ARTIFACT_KEYS = ("execution_start", "execution_identity")


def _list_summary(session):
    if not isinstance(session, dict):
        return session
    slim = {k: v for k, v in session.items() if k != "metrics_snapshot"}
    artifacts = slim.get("artifacts")
    if isinstance(artifacts, dict):
        slim["artifacts"] = {k: v for k, v in artifacts.items() if k not in _HEAVY_ARTIFACT_KEYS}
    return slim


@router.get("/sessions")
async def list_sessions(include_metrics: bool = False):
    """List all training sessions — active in-memory + persisted terminal rows.

    Heavy fields are omitted by default: per-episode metric arrays and the artifact
    provenance blobs (``execution_start`` embeds the full git patch, ~1.6 MB per run), which
    made this response ~80 MB with ~100 sessions. ``/sessions/{id}`` still returns everything;
    ``include_metrics=true`` restores the full list payload.
    """
    try:
        sessions = state.rl_manager.list_sessions()
        if not include_metrics:
            sessions = [_list_summary(s) for s in sessions]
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



@router.get("/sessions/{session_id}/runs/{run_id}/artifacts/{filename}")
async def get_run_artifact(session_id: str, run_id: str, filename: str, request: Request):
    try:
        path = RunArtifacts().file(session_id, run_id, filename)
        media = "video/mp4" if filename.endswith(".mp4") else "application/zip" if filename.endswith(".zip") else "application/json"
        # The installed Starlette FileResponse does not implement byte ranges.
        # Browsers need these for seeking in a persisted MP4.
        range_header = request.headers.get("range")
        if range_header:
            size = path.stat().st_size
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
            if not match or not any(match.groups()) or size == 0:
                raise HTTPException(status_code=416, detail="Invalid byte range", headers={"Content-Range": f"bytes */{size}"})
            first, last = match.groups()
            start = int(first) if first else max(0, size - int(last))
            end = min(int(last), size - 1) if first and last else size - 1
            if start >= size or start > end or (not first and int(last) == 0):
                raise HTTPException(status_code=416, detail="Unsatisfiable byte range", headers={"Content-Range": f"bytes */{size}"})
            def chunks():
                with path.open("rb") as stream:
                    stream.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk
            return StreamingResponse(chunks(), status_code=206, media_type=media, headers={
                "Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{size}",
                "Content-Length": str(end - start + 1),
            })
        return FileResponse(path, media_type=media, filename=filename if filename != "demo.mp4" else None, headers={"Accept-Ranges": "bytes"})
    except (ValueError, FileNotFoundError):
        raise HTTPException(status_code=404, detail="Run artifact not found")


def _live_loop_trace(session_id, run_id):
    manager = state.rl_manager
    session = manager.active_sessions.get(session_id)
    callback = manager.algorithm_manager.get_callback(session_id) if hasattr(manager.algorithm_manager, 'get_callback') else manager.algorithm_manager._session_callbacks.get(session_id)
    trace = getattr(callback, 'loop_trace', None)
    if session and session.run_id == run_id and trace and trace.metadata['run_id'] == run_id:
        return trace
    return None


@router.get('/loop-traces')
async def list_loop_traces():
    """List every persisted execution plus current executions, without merging runs."""
    runs = RunArtifacts().list_runs()
    manager = state.rl_manager
    for session_id, session in list(manager.active_sessions.items()):
        run_id = session.run_id
        trace = _live_loop_trace(session_id, run_id)
        if trace and session.state.value in {'training', 'paused', 'initializing'}:
            runs = [run for run in runs if (run['session_id'], run['run_id']) != (session_id, run_id)]
            runs.insert(0, dict(trace.metadata, live=True, trace_available=True))
    return {'runs': [dict(run, live=run.get('live', False), trace_available=bool(run.get('trace_available') or run.get('trace_url'))) for run in runs]}


@router.get('/sessions/{session_id}/runs/{run_id}/trace')
async def get_loop_trace(session_id: str, run_id: str):
    trace = _live_loop_trace(session_id, run_id)
    if trace:
        return trace.snapshot()
    try:
        import json
        return json.loads(RunArtifacts().file(session_id, run_id, 'trace.json').read_text())
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail='Step data unavailable for this run')
