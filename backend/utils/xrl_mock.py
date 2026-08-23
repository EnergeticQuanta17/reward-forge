from __future__ import annotations

import math
import random
from typing import Dict, List

from schemas.xrl import (
    ObservationData,
    TimelineStep,
    ExplanationData,
    ActionRanking,
    EpisodeData,
    EpisodeSummary,
    FeatureAttribution,
    WhatIfRequest,
    WhatIfResponse,
)


def _generate_observation(i: int) -> ObservationData:
    return ObservationData(
        cart_position=math.sin(i * 0.05) * 2,
        cart_velocity=math.cos(i * 0.03) * 3,
        pole_angle=math.sin(i * 0.08) * 0.3,
        pole_angular_velocity=math.cos(i * 0.06) * 2,
    )


def _generate_attributions(obs: ObservationData, action: int) -> List[FeatureAttribution]:
    abs_pole = abs(obs.pole_angle)
    abs_vel = abs(obs.pole_angular_velocity)
    abs_cart_pos = abs(obs.cart_position)
    abs_cart_vel = abs(obs.cart_velocity)

    total = abs_pole * 3.0 + abs_vel * 2.0 + abs_cart_pos * 0.5 + abs_cart_vel * 0.8 + 1e-5
    pct_pole = int((abs_pole * 3.0 / total) * 100)
    pct_vel = int((abs_vel * 2.0 / total) * 100)
    pct_cart_pos = int((abs_cart_pos * 0.5 / total) * 100)
    pct_cart_vel = max(0, 100 - (pct_pole + pct_vel + pct_cart_pos))

    return [
        FeatureAttribution(
            index=0,
            name="Cart Position",
            value=float(obs.cart_position),
            importance_pct=pct_cart_pos,
            impact="stabilizing" if abs_cart_pos < 1.0 else "neutral",
        ),
        FeatureAttribution(
            index=1,
            name="Cart Velocity",
            value=float(obs.cart_velocity),
            importance_pct=pct_cart_vel,
            impact="accelerating" if abs_cart_vel > 1.5 else "neutral",
        ),
        FeatureAttribution(
            index=2,
            name="Pole Angle",
            value=float(obs.pole_angle),
            importance_pct=pct_pole,
            impact="dominant_driver" if pct_pole >= 40 else "stabilizing",
        ),
        FeatureAttribution(
            index=3,
            name="Pole Angular Velocity",
            value=float(obs.pole_angular_velocity),
            importance_pct=pct_vel,
            impact="dominant_driver" if pct_vel >= 35 else "accelerating",
        ),
    ]


def _generate_explanation(i: int, action: int, obs: ObservationData) -> ExplanationData:
    confidence_score = 0.7 + random.random() * 0.28
    attributions = _generate_attributions(obs, action)

    # Determine pivotal moment status
    is_pivotal = False
    pivotal_type = "neutral"
    abs_pole = abs(obs.pole_angle)
    if abs_pole > 0.15:
        is_pivotal = True
        pivotal_type = "critical_recovery"
    elif confidence_score < 0.65:
        is_pivotal = True
        pivotal_type = "high_uncertainty"
    elif confidence_score > 0.92:
        is_pivotal = True
        pivotal_type = "optimal_execution"

    top_actions = [
        ActionRanking(
            rank=1,
            action=action,
            action_name="Push Cart Right" if action == 1 else "Push Cart Left",
            q_value=round(45.0 + random.random() * 15.0, 2),
            confidence=round(confidence_score, 2),
            percentage=int(confidence_score * 100),
        ),
        ActionRanking(
            rank=2,
            action=0 if action == 1 else 1,
            action_name="Push Cart Left" if action == 1 else "Push Cart Right",
            q_value=round(25.0 + random.random() * 10.0, 2),
            confidence=round(1.0 - confidence_score, 2),
            percentage=int((1.0 - confidence_score) * 100),
        ),
    ]

    heatmap = [[random.random() for _ in range(4)] for _ in range(4)]

    # Formulate tactical reasoning
    dominant = max(attributions, key=lambda a: a.importance_pct)
    reasoning = (
        f"Agent selected {'Push Cart Right' if action == 1 else 'Push Cart Left'} with "
        f"{int(confidence_score * 100)}% confidence. {dominant.name} ({dominant.value:.2f}) was the dominant driver "
        f"({dominant.importance_pct}% attribution) to stabilize balance."
    )

    entropy = round(-confidence_score * math.log(confidence_score + 1e-6) - (1.0 - confidence_score) * math.log(1.0 - confidence_score + 1e-6), 3)

    return ExplanationData(
        algorithm="DQN",
        chosen_action=action,
        chosen_action_name="Push Cart Right" if action == 1 else "Push Cart Left",
        confidence_score=round(confidence_score, 2),
        top_3_actions=top_actions,
        reasoning=reasoning,
        all_values=[top_actions[0].q_value, top_actions[1].q_value],
        confidence_heatmap=heatmap,
        feature_attributions=attributions,
        is_pivotal=is_pivotal,
        pivotal_type=pivotal_type,
        entropy=entropy,
    )


def generate_timeline_step(i: int, include_explanation: bool = True) -> TimelineStep:
    obs = _generate_observation(i)
    action = 1 if obs.pole_angle > 0 or obs.pole_angular_velocity > 0 else 0
    reward = 1.0
    explanation = _generate_explanation(i, action, obs) if include_explanation else None
    return TimelineStep(step=i, observation=obs, action=action, reward=reward, explanation=explanation)


def generate_episode(episode_id: int, total_steps: int = 500, include_explanations: bool = True) -> EpisodeData:
    steps: List[TimelineStep] = [
        generate_timeline_step(i, include_explanations) for i in range(1, total_steps + 1)
    ]
    total_reward = float(sum(s.reward for s in steps))
    return EpisodeData(
        episode_id=episode_id, total_steps=total_steps, total_reward=total_reward, steps=steps
    )


def list_episodes(count: int = 5, total_steps: int = 500) -> List[EpisodeSummary]:
    rng = random.Random(42)
    summaries: List[EpisodeSummary] = []
    for eid in range(1, count + 1):
        total_reward = float(sum(1 for _ in range(total_steps)) + rng.randint(-5, 5))
        summaries.append(
            EpisodeSummary(episode_id=eid, total_steps=total_steps, total_reward=total_reward)
        )
    return summaries


def evaluate_what_if_mock(req: WhatIfRequest) -> WhatIfResponse:
    obs_map = req.observation
    pole_angle = obs_map.get("pole_angle", obs_map.get("Pole Angle", 0.0))
    pole_vel = obs_map.get("pole_angular_velocity", obs_map.get("Pole Angular Velocity", obs_map.get("Pole Velocity At Tip", 0.0)))
    cart_pos = obs_map.get("cart_position", obs_map.get("Cart Position", 0.0))
    cart_vel = obs_map.get("cart_velocity", obs_map.get("Cart Velocity", 0.0))

    # Decision rule: positive tilt or angular momentum dictates Push Right (1)
    tilt_score = pole_angle * 2.5 + pole_vel * 1.2 + cart_pos * 0.2 + cart_vel * 0.1
    chosen_action = 1 if tilt_score > 0 else 0
    confidence = min(0.99, max(0.55, 0.5 + abs(tilt_score) * 0.4))
    action_name = "Push Cart Right" if chosen_action == 1 else "Push Cart Left"

    obs_data = ObservationData(
        cart_position=cart_pos,
        cart_velocity=cart_vel,
        pole_angle=pole_angle,
        pole_angular_velocity=pole_vel,
    )
    attributions = _generate_attributions(obs_data, chosen_action)

    decision_shifted = (req.original_action is not None) and (chosen_action != req.original_action)
    if decision_shifted:
        orig_name = "Push Cart Right" if req.original_action == 1 else "Push Cart Left"
        shift_explanation = (
            f"Perturbing state shifted the optimal action from '{orig_name}' to '{action_name}' "
            f"with {int(confidence * 100)}% confidence due to critical counter-torque requirement."
        )
    else:
        shift_explanation = (
            f"Agent reinforced '{action_name}' ({int(confidence * 100)}% confidence). "
            f"The policy remains stable under this observation perturbation."
        )

    top_actions = [
        ActionRanking(
            rank=1,
            action=chosen_action,
            action_name=action_name,
            q_value=round(48.0 + abs(tilt_score) * 10, 2),
            confidence=round(confidence, 2),
            percentage=int(confidence * 100),
        ),
        ActionRanking(
            rank=2,
            action=0 if chosen_action == 1 else 1,
            action_name="Push Cart Left" if chosen_action == 1 else "Push Cart Right",
            q_value=round(22.0 - abs(tilt_score) * 5, 2),
            confidence=round(1.0 - confidence, 2),
            percentage=int((1.0 - confidence) * 100),
        ),
    ]

    return WhatIfResponse(
        chosen_action=chosen_action,
        chosen_action_name=action_name,
        confidence_score=round(confidence, 2),
        top_3_actions=top_actions,
        decision_shifted=decision_shifted,
        shift_explanation=shift_explanation,
        feature_attributions=attributions,
    )
