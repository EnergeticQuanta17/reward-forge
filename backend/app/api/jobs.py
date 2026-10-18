import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from utils.serialization import create_websocket_message
from jobs.models import CreateJobRequest, JobStatus
from app import state
from app.websocket.endpoint import broadcast_job_message

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/api/jobs")
async def create_job(request: dict):
    """Create a new training job and add to queue."""
    try:
        if not isinstance(request, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        required_fields = ["name", "environment", "algorithm", "episodes"]
        for field in required_fields:
            if field not in request or request[field] is None:
                raise HTTPException(status_code=400, detail=f"Missing required field: {field}")

        # Validate episodes
        try:
            episodes = int(request["episodes"])
            if episodes <= 0 or isinstance(request["episodes"], bool):
                raise HTTPException(status_code=400, detail="episodes must be a positive integer")
            request["episodes"] = episodes
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="episodes must be a valid integer")

        # Validate priority if specified
        if "priority" in request and request["priority"]:
            from jobs.models import JobPriority
            try:
                JobPriority(request["priority"])
            except ValueError:
                raise HTTPException(status_code=400, detail=f"'{request['priority']}' is not a valid JobPriority")

        job_request = CreateJobRequest.from_dict(request)
        job = state.job_queue_manager.create_job(job_request)

        await broadcast_job_message(create_websocket_message('job_created', job.to_dict()))

        return JSONResponse(content=job.to_dict())
    except HTTPException:
        raise
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error creating job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/jobs")
async def list_jobs(status: str = None):
    """List all jobs, optionally filtered by status."""
    try:
        status_filter = None
        if status:
            try:
                status_filter = JobStatus(status)
            except ValueError:
                raise HTTPException(status_code=400, detail=f"'{status}' is not a valid JobStatus")
        jobs = state.job_queue_manager.list_jobs(status_filter=status_filter)

        return JSONResponse(content={
            "jobs": [job.to_dict() for job in jobs],
            "total": len(jobs)
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Get a specific job by ID."""
    try:
        job = state.job_queue_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        return JSONResponse(content=job.to_dict())
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/api/jobs/{job_id}")
async def update_job_action(job_id: str, request: dict):
    """Perform action on a job (pause, resume, stop)."""
    try:
        action = request.get('action')
        if not action:
            raise HTTPException(status_code=400, detail="Missing 'action' parameter")

        job = state.job_queue_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        success = False
        if action == 'pause':
            success = await state.job_queue_manager.pause_job(job_id)
        elif action == 'resume':
            success = await state.job_queue_manager.resume_job(job_id)
        elif action == 'stop':
            success = await state.job_queue_manager.stop_job(job_id)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown action: {action}")

        if success:
            updated_job = state.job_queue_manager.get_job(job_id)
            await broadcast_job_message(create_websocket_message('job_updated', updated_job.to_dict()))
            return JSONResponse(content=updated_job.to_dict())
        else:
            raise HTTPException(status_code=400, detail=f"Failed to {action} job")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a job from the queue."""
    try:
        if job_id == "clear-all":
            count = await state.job_queue_manager.delete_all_jobs()
            await broadcast_job_message(create_websocket_message('all_jobs_cleared', {
                'count': count
            }))
            return JSONResponse(content={'count': count})

        success = state.job_queue_manager.delete_job(job_id)
        if success:
            await broadcast_job_message(create_websocket_message('job_deleted', {
                'job_id': job_id,
                'success': True
            }))
            return JSONResponse(content={'success': True})
        else:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found or cannot be deleted")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/jobs/reorder")
async def reorder_jobs(request: dict):
    """Reorder jobs in the queue (drag-and-drop)."""
    try:
        job_order = request.get('job_order', [])
        if not job_order:
            raise HTTPException(status_code=400, detail="Missing 'job_order' parameter")

        success = state.job_queue_manager.reorder_jobs(job_order)
        if success:
            await broadcast_job_message(create_websocket_message('jobs_reordered', {
                'success': True,
                'job_order': job_order
            }))
            return JSONResponse(content={'success': True, 'job_order': job_order})
        else:
            raise HTTPException(status_code=400, detail="Failed to reorder jobs")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reordering jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/jobs/clear-completed")
async def clear_completed_jobs():
    """Remove all completed and failed jobs from the queue."""
    try:
        count = state.job_queue_manager.clear_completed_jobs()
        await broadcast_job_message(create_websocket_message('completed_jobs_cleared', {
            'count': count
        }))
        return JSONResponse(content={'count': count})
    except Exception as e:
        logger.error(f"Error clearing completed jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/queue/stats")
async def get_queue_stats():
    """Get queue statistics and resource usage."""
    try:
        stats = state.job_queue_manager.get_queue_stats()
        return JSONResponse(content=stats.to_dict())
    except Exception as e:
        logger.error(f"Error getting queue stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/queue/max-concurrent")
async def update_max_concurrent(request: dict):
    """Update maximum concurrent jobs."""
    try:
        max_concurrent = request.get('max_concurrent')
        # Coerce to int so a JSON string ("3") or float (2.5) doesn't crash
        # the `<` comparison with a TypeError (which previously surfaced as
        # an HTTP 500).  Non-numeric strings raise ValueError -> 400.
        try:
            max_concurrent = int(max_concurrent)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid max_concurrent value")
        if max_concurrent < 1:
            raise HTTPException(status_code=400, detail="Invalid max_concurrent value")

        state.job_queue_manager.update_max_concurrent(max_concurrent)
        stats = state.job_queue_manager.get_queue_stats()

        await broadcast_job_message(create_websocket_message('queue_stats', stats.to_dict()))
        return JSONResponse(content={'max_concurrent': max_concurrent})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating max_concurrent: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/jobs/{job_id}/history")
async def get_job_history(job_id: str):
    """Get historical data for a completed job (for dashboard replay)."""
    try:
        history = state.job_queue_manager.get_job_history(job_id)
        if not history:
            raise HTTPException(status_code=404, detail=f"No history available for job {job_id}")

        return JSONResponse(content=history.to_dict())
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job history for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
