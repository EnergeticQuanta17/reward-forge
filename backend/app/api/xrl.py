from fastapi import APIRouter, HTTPException, Query, Path
from schemas.xrl import EpisodeData, EpisodeSummary, TimelineStep, WhatIfRequest, WhatIfResponse
from utils.xrl_mock import (
    list_episodes as xrl_list_episodes,
    generate_episode as xrl_generate_episode,
    generate_timeline_step as xrl_generate_timeline_step,
)
from app import state

router = APIRouter()


@router.get("/xrl/episodes", response_model=list[EpisodeSummary])
async def xrl_get_episodes(
    count: int = Query(default=5, ge=1, le=100),
    total_steps: int = Query(default=500, ge=1, le=5000)
):
    """List synthetic demonstration episode summaries; these are not learner evidence."""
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
    """Get a synthetic demonstration episode; this endpoint does not replay a learner."""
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
    """Get a synthetic demonstration timeline step, not a measured learner transition."""
    try:
        if step < 1:
            raise HTTPException(status_code=400, detail="step must be >= 1")
        return xrl_generate_timeline_step(step, include_explanation)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/xrl/what-if", response_model=WhatIfResponse)
async def xrl_evaluate_what_if(req: WhatIfRequest):
    """
    Counterfactual 'What-If' Evaluation Endpoint.
    Perturbs observation features and inspects how the agent's policy/Q-network adapts.
    """
    try:
        # Check if live session is available in state
        if req.session_id and state.rl_manager and state.explainable_ai_handler and req.session_id in state.rl_manager.active_sessions:
            result = state.explainable_ai_handler.evaluate_counterfactual(
                session_id=req.session_id,
                observation_input=req.observation,
                original_action=req.original_action,
            )
            return WhatIfResponse(**result)

        raise HTTPException(status_code=409, detail="A live session with a trained model is required for counterfactual evaluation")
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Counterfactual evaluation failed: {str(e)}")
