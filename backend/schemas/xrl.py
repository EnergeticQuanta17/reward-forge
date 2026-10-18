from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ActionRanking(BaseModel):
    rank: int
    action: int
    action_name: str
    q_value: float
    confidence: float
    percentage: int


class FeatureAttribution(BaseModel):
    index: int
    name: str
    value: float
    importance_pct: int
    impact: str  # "dominant_driver" | "stabilizing" | "accelerating" | "neutral"


class ExplanationData(BaseModel):
    algorithm: str
    chosen_action: int
    chosen_action_name: str
    confidence_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_semantics: str = "synthetic_demo"
    top_3_actions: List[ActionRanking]
    reasoning: str
    all_values: List[float]
    confidence_heatmap: List[List[float]]
    feature_attributions: Optional[List[FeatureAttribution]] = None
    is_pivotal: Optional[bool] = False
    pivotal_type: Optional[str] = None  # "critical_recovery" | "high_uncertainty" | "optimal_execution" | "neutral"
    entropy: Optional[float] = None


class ObservationData(BaseModel):
    cart_position: float
    cart_velocity: float
    pole_angle: float
    pole_angular_velocity: float


class TimelineStep(BaseModel):
    evidence_source: str = "synthetic_demo"
    step: int
    observation: ObservationData
    action: int
    reward: float
    explanation: Optional[ExplanationData] = None


class EpisodeData(BaseModel):
    evidence_source: str = "synthetic_demo"
    episode_id: int
    total_steps: int
    total_reward: float
    steps: List[TimelineStep]


class EpisodeSummary(BaseModel):
    evidence_source: str = "synthetic_demo"
    episode_id: int
    total_steps: int
    total_reward: float


class WhatIfRequest(BaseModel):
    session_id: Optional[str] = None
    observation: Dict[str, float]
    original_action: Optional[int] = None
    algorithm: Optional[str] = "DQN"


class WhatIfResponse(BaseModel):
    chosen_action: int
    chosen_action_name: str
    confidence_score: Optional[float] = None
    confidence_semantics: str = "unavailable"
    top_3_actions: List[ActionRanking]
    decision_shifted: bool
    shift_explanation: str
    feature_attributions: List[FeatureAttribution]
