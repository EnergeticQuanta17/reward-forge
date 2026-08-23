from fastapi import APIRouter, HTTPException, Query, Path

from utils.xrl_mock import list_episodes as xrl_list_episodes, generate_episode as xrl_generate_episode
from schemas.xrl import EpisodeData, EpisodeSummary, TimelineStep

router = APIRouter()


@router.get("/xrl/episodes", response_model=list[EpisodeSummary])
async def xrl_get_episodes(
    count: int = Query(default=5, ge=1, le=100),
    total_steps: int = Query(default=500, ge=1, le=5000)
):
    """List episode summaries for Explainable RL page."""
    try:
        return xrl_list_episodes(count=count, total_steps=total_steps)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/xrl/episodes/{episode_id}", response_model=EpisodeData)
async def xrl_get_episode(
    episode_id: int = Path(..., ge=1),
    total_steps: int = Query(default=500, ge=1, le=5000),
    include_explanations: bool = True
):
    """Get a full episode including timeline steps and optional explanations."""
    try:
        return xrl_generate_episode(episode_id=episode_id, total_steps=total_steps, include_explanations=include_explanations)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/xrl/episodes/{episode_id}/steps/{step}", response_model=TimelineStep)
async def xrl_get_episode_step(
    episode_id: int = Path(..., ge=1),
    step: int = Path(..., ge=1, le=5000),
    include_explanation: bool = True
):
    """Get a single timeline step for an episode."""
    try:
        from utils.xrl_mock import generate_timeline_step

        if step < 1:
            raise HTTPException(status_code=400, detail="step must be >= 1")
        return generate_timeline_step(step, include_explanation)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
