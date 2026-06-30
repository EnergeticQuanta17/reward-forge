from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class ActionRanking(BaseModel):
    rank: int
    action: int
    action_name: str
    q_value: float
    confidence: float
    percentage: int


class ExplanationData(BaseModel):
    algorithm: str
    chosen_action: int
    chosen_action_name: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    top_3_actions: List[ActionRanking]
    reasoning: str
    all_values: List[float]
    confidence_heatmap: List[List[float]]


class ObservationData(BaseModel):
    cart_position: float
    cart_velocity: float
    pole_angle: float
    pole_angular_velocity: float


class TimelineStep(BaseModel):
    step: int
    observation: ObservationData
    action: int
    reward: float
    explanation: Optional[ExplanationData] = None


class EpisodeData(BaseModel):
    episode_id: int
    total_steps: int
    total_reward: float
    steps: List[TimelineStep]


class EpisodeSummary(BaseModel):
    episode_id: int
    total_steps: int
    total_reward: float
