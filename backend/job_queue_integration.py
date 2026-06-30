"""
Job Queue Integration for main.py

This file contains all the code additions needed to integrate the Job Queue Manager
into main.py. Copy and paste these sections into the appropriate locations in main.py.

INSTRUCTIONS:
1. Add imports at the top of main.py
2. Initialize job_queue_manager after rl_manager
3. Add broadcast_callback helper function
4. Add REST API endpoints before startup events
5. Add WebSocket message handlers to MessageHandler class
6. Add message_handlers to routing dict
7. Update startup/shutdown events
8. Add Redis pub/sub listener
"""

# ============================================================================
# 1. ADD THESE IMPORTS AT THE TOP OF main.py (after existing imports)
# ============================================================================

"""
from redis import Redis
from job_models import Job, CreateJobRequest, JobStatus, JobPriority
from job_queue_manager import JobQueueManager
import threading
"""

# ============================================================================
# 2. INITIALIZE JOB QUEUE MANAGER (after line 70: explainable_ai_handler = ...)
# ============================================================================

"""
# Initialize Redis connection for job queue
redis_conn = Redis(host='localhost', port=6379, db=0, decode_responses=False)

# Broadcast callback for job queue manager
async def broadcast_job_message(message: str):
    '''Broadcast message to all connected WebSocket clients.'''
    for connection_id in list(manager.active_connections.keys()):
        try:
            await manager.send_message(connection_id, message)
        except Exception as e:
            logger.error(f"Error broadcasting to {connection_id}: {e}")

# Initialize Job Queue Manager
job_queue_manager = JobQueueManager(
    rl_manager=rl_manager,
    redis_conn=redis_conn,
    max_concurrent=3,  # Default max concurrent jobs
    broadcast_callback=broadcast_job_message
)

logger.info("Job Queue Manager initialized")
"""

# ============================================================================
# 3. ADD REDIS PUB/SUB LISTENER (after job_queue_manager initialization)
# ============================================================================

"""
# Redis pub/sub listener for job events from workers
def redis_pubsub_listener():
    '''Listen for job events published by RQ workers and broadcast via WebSocket.'''
    pubsub = redis_conn.pubsub()
    pubsub.subscribe('job_queue:events')

    logger.info("Redis pub/sub listener started")

    for message in pubsub.listen():
        if message['type'] == 'message':
            try:
                import json
                event = json.loads(message['data'])
                event_type = event.get('type')
                job_id = event.get('job_id')
                data = event.get('data', {})

                logger.debug(f"Received job event: {event_type} for job {job_id}")

                # Handle different event types
                if event_type == 'job_started':
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_started(job_id, data.get('session_id')),
                        asyncio.get_event_loop()
                    )
                elif event_type == 'job_updated':
                    metrics = data.get('metrics', {})
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_update(job_id, metrics),
                        asyncio.get_event_loop()
                    )
                elif event_type == 'job_completed':
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_completed(job_id, data.get('final_metrics', {})),
                        asyncio.get_event_loop()
                    )
                elif event_type == 'job_failed':
                    error = data.get('error', 'Unknown error')
                    asyncio.run_coroutine_threadsafe(
                        job_queue_manager.on_training_failed(job_id, error),
                        asyncio.get_event_loop()
                    )
            except Exception as e:
                logger.error(f"Error processing Redis pub/sub message: {e}")

# Start pub/sub listener in background thread
pubsub_thread = threading.Thread(target=redis_pubsub_listener, daemon=True)
pubsub_thread.start()
"""

# ============================================================================
# 4. ADD REST API ENDPOINTS (insert before "# Startup and shutdown events")
# ============================================================================

REST_ENDPOINTS = """
# ============================================================================
# JOB QUEUE REST API
# ============================================================================

@app.post("/api/jobs")
async def create_job(request: dict):
    '''Create a new training job and add to queue.'''
    try:
        job_request = CreateJobRequest(**request)
        job = job_queue_manager.create_job(job_request)

        # Broadcast job creation
        await broadcast_job_message(create_websocket_message('job_created', job.to_dict()))

        return JSONResponse(content=job.to_dict())
    except Exception as e:
        logger.error(f"Error creating job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs")
async def list_jobs(status: str = None):
    '''List all jobs, optionally filtered by status.'''
    try:
        status_filter = JobStatus(status) if status else None
        jobs = job_queue_manager.list_jobs(status_filter=status_filter)

        return JSONResponse(content={
            "jobs": [job.to_dict() for job in jobs],
            "total": len(jobs)
        })
    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    '''Get a specific job by ID.'''
    try:
        job = job_queue_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        return JSONResponse(content=job.to_dict())
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.patch("/api/jobs/{job_id}")
async def update_job_action(job_id: str, request: dict):
    '''Perform action on a job (pause, resume, stop).'''
    try:
        action = request.get('action')
        if not action:
            raise HTTPException(status_code=400, detail="Missing 'action' parameter")

        job = job_queue_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        success = False
        if action == 'pause':
            success = await job_queue_manager.pause_job(job_id)
        elif action == 'resume':
            success = await job_queue_manager.resume_job(job_id)
        elif action == 'stop':
            success = await job_queue_manager.stop_job(job_id)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown action: {action}")

        if success:
            updated_job = job_queue_manager.get_job(job_id)
            await broadcast_job_message(create_websocket_message('job_updated', updated_job.to_dict()))
            return JSONResponse(content=updated_job.to_dict())
        else:
            raise HTTPException(status_code=400, detail=f"Failed to {action} job")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    '''Delete a job from the queue.'''
    try:
        success = job_queue_manager.delete_job(job_id)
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


@app.post("/api/jobs/reorder")
async def reorder_jobs(request: dict):
    '''Reorder jobs in the queue (drag-and-drop).'''
    try:
        job_order = request.get('job_order', [])
        if not job_order:
            raise HTTPException(status_code=400, detail="Missing 'job_order' parameter")

        success = job_queue_manager.reorder_jobs(job_order)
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


@app.post("/api/jobs/clear-completed")
async def clear_completed_jobs():
    '''Remove all completed and failed jobs from the queue.'''
    try:
        count = job_queue_manager.clear_completed_jobs()
        await broadcast_job_message(create_websocket_message('completed_jobs_cleared', {
            'count': count
        }))
        return JSONResponse(content={'count': count})
    except Exception as e:
        logger.error(f"Error clearing completed jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/queue/stats")
async def get_queue_stats():
    '''Get queue statistics and resource usage.'''
    try:
        stats = job_queue_manager.get_queue_stats()
        return JSONResponse(content=stats.to_dict())
    except Exception as e:
        logger.error(f"Error getting queue stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/queue/max-concurrent")
async def update_max_concurrent(request: dict):
    '''Update maximum concurrent jobs.'''
    try:
        max_concurrent = request.get('max_concurrent')
        if max_concurrent is None or max_concurrent < 1:
            raise HTTPException(status_code=400, detail="Invalid max_concurrent value")

        job_queue_manager.update_max_concurrent(max_concurrent)
        stats = job_queue_manager.get_queue_stats()

        await broadcast_job_message(create_websocket_message('queue_stats', stats.to_dict()))
        return JSONResponse(content={'max_concurrent': max_concurrent})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating max_concurrent: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}/history")
async def get_job_history(job_id: str):
    '''Get historical data for a completed job (for dashboard replay).'''
    try:
        history = job_queue_manager.get_job_history(job_id)
        if not history:
            raise HTTPException(status_code=404, detail=f"No history available for job {job_id}")

        return JSONResponse(content=history.to_dict())
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job history for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
"""

# ============================================================================
# 5. ADD WEBSOCKET MESSAGE HANDLERS (add to MessageHandler class)
# ============================================================================

WEBSOCKET_HANDLERS = """
    @staticmethod
    async def handle_create_job(connection_id: str, data: Dict[str, Any]):
        '''Handle create job request via WebSocket.'''
        try:
            job_request = CreateJobRequest(**data)
            job = job_queue_manager.create_job(job_request)

            # Broadcast to all clients
            await broadcast_job_message(create_websocket_message('job_created', job.to_dict()))

        except Exception as e:
            logger.error(f"Error creating job: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to create job: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_start_watching_job(connection_id: str, data: Dict[str, Any]):
        '''Handle start watching job request (for streaming mode switch).'''
        try:
            job_id = data.get('job_id')
            if not job_id:
                raise ValueError("Missing job_id")

            job_queue_manager.start_watching_job(job_id, connection_id)

            # Immediately send current job state
            job = job_queue_manager.get_job(job_id)
            if job and job.sessionId:
                try:
                    session_status = rl_manager.get_session_status(job.sessionId)
                    # Send full update
                    await manager.send_message(connection_id, create_websocket_message('training_update', {
                        'session_id': job.sessionId,
                        'job_id': job_id,
                        'episode': job.currentEpisode,
                        'average_reward': job.averageReward,
                        'best_reward': job.bestReward,
                        'elapsed_time_seconds': job.timeElapsed,
                        'estimated_time_remaining_seconds': job.estimatedTimeRemaining
                    }))
                except Exception as e:
                    logger.warning(f"Could not get session status for job {job_id}: {e}")

            logger.info(f"Connection {connection_id} started watching job {job_id}")

        except Exception as e:
            logger.error(f"Error starting watch for job: {e}")
            error_response = create_websocket_message("error", {
                "message": f"Failed to start watching job: {str(e)}"
            })
            await manager.send_message(connection_id, error_response)

    @staticmethod
    async def handle_stop_watching_job(connection_id: str, data: Dict[str, Any]):
        '''Handle stop watching job request (switch back to lightweight mode).'''
        try:
            job_id = data.get('job_id')
            if not job_id:
                raise ValueError("Missing job_id")

            job_queue_manager.stop_watching_job(job_id, connection_id)
            logger.info(f"Connection {connection_id} stopped watching job {job_id}")

        except Exception as e:
            logger.error(f"Error stopping watch for job: {e}")
"""

# ============================================================================
# 6. ADD TO message_handlers DICT (after line 1328)
# ============================================================================

MESSAGE_HANDLERS_ADDITION = """
    "create_job": MessageHandler.handle_create_job,
    "start_watching_job": MessageHandler.handle_start_watching_job,
    "stop_watching_job": MessageHandler.handle_stop_watching_job,
"""

# ============================================================================
# 7. UPDATE STARTUP/SHUTDOWN EVENTS
# ============================================================================

STARTUP_SHUTDOWN_UPDATE = """
# Update @app.on_event("startup")
@app.on_event("startup")
async def startup_event():
    logger.info("RL Playground Backend starting up...")
    # Set the main event loop for thread-safe async operations
    rl_manager.set_main_event_loop()
    # Job queue manager is already initialized with Redis pub/sub listener running
    logger.info("All systems initialized successfully")

# Update @app.on_event("shutdown")
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("RL Playground Backend shutting down...")
    # Shutdown job queue manager first
    job_queue_manager.shutdown()
    # Then shutdown RL manager
    rl_manager.shutdown()
    logger.info("Shutdown complete")
"""

# ============================================================================
# SUMMARY OF CHANGES
# ============================================================================

SUMMARY = """
INTEGRATION SUMMARY
===================

Files Modified:
1. main.py - Added job queue REST API endpoints and WebSocket handlers

Files Added:
1. job_models.py - Data models for jobs, queue stats, etc.
2. job_queue_manager.py - Core job queue orchestration with RQ
3. job_worker.py - RQ worker script for executing training jobs
4. job_queue_integration.py - This integration guide

Dependencies Added (requirements.txt):
1. rq==1.15.1 - Redis Queue for job management
2. GPUtil==1.4.0 - GPU usage monitoring

Configuration Changes:
1. Updated utils/monitoring.py - Added CPU per-core tracking

Steps to Complete Integration:
===============================
1. Copy imports from section 1 to top of main.py
2. Copy initialization code from section 2 after explainable_ai_handler init
3. Copy Redis pub/sub listener from section 3 after job_queue_manager init
4. Copy REST endpoints from section 4 before startup events
5. Copy WebSocket handlers from section 5 into MessageHandler class
6. Add message handler entries from section 6 to message_handlers dict
7. Update startup/shutdown events as shown in section 7
8. Install new dependencies: pip install rq GPUtil

Starting RQ Workers:
====================
# Terminal 1: Start first worker
rq worker high normal low

# Terminal 2: Start second worker
rq worker high normal low

# Terminal 3: Start third worker (for max_concurrent=3)
rq worker high normal low

# Or start all 3 at once:
for i in {1..3}; do rq worker high normal low & done

Testing:
========
# Create a job via REST API
curl -X POST http://localhost:8000/api/jobs \\
  -H "Content-Type: application/json" \\
  -d '{
    "name": "Test Job",
    "environment": "CartPole-v1",
    "algorithm": "PPO",
    "episodes": 100,
    "priority": "normal"
  }'

# List all jobs
curl http://localhost:8000/api/jobs

# Get queue stats
curl http://localhost:8000/api/queue/stats
"""

if __name__ == "__main__":
    print(SUMMARY)
