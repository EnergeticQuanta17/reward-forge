from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app import state

router = APIRouter()


@router.get("/")
async def root():
    """Root endpoint."""
    return {"message": "RL Playground Backend API", "version": "1.0.0"}


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        status = state.rl_manager.get_system_status()
        return JSONResponse(content={
            "status": "healthy",
            "system_status": status
        })
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "unhealthy", "error": str(e)}
        )


@router.get("/api/health")
async def health_check_compat():
    """Compatibility health endpoint for clients expecting /api/health."""
    return await health_check()


@router.get("/api/gpu/telemetry")
async def gpu_telemetry():
    """Live GPU utilisation, VRAM and lock owner (training vs judge). available=false without a GPU."""
    from utils.gpu_telemetry import snapshot
    return await run_in_threadpool(snapshot)
