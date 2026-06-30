from __future__ import annotations

import math
import random
from typing import List

from schemas.xrl import (
    ObservationData,
    TimelineStep,
    ExplanationData,
    ActionRanking,
    EpisodeData,
    EpisodeSummary,
)


def _generate_observation(i: int) -> ObservationData:
    return ObservationData(
        cart_position=math.sin(i * 0.05) * 2,
        cart_velocity=math.cos(i * 0.03) * 3,
        pole_angle=math.sin(i * 0.08) * 0.3,
        pole_angular_velocity=math.cos(i * 0.06) * 2,
    )


def _generate_explanation(i: int, action: int, obs: ObservationData) -> ExplanationData:
    confidence_score = 0.7 + random.random() * 0.3
    top_actions = [
        ActionRanking(
            rank=1,
            action=action,
            action_name="Push Right" if action == 1 else "Push Left",
            q_value=1.2 + random.random() * 0.5,
            confidence=0.6 + random.random() * 0.4,
            percentage=60 + random.randint(0, 39),
        ),
        ActionRanking(
            rank=2,
            action=0 if action == 1 else 1,
            action_name="Push Left" if action == 1 else "Push Right",
            q_value=0.8 + random.random() * 0.4,
            confidence=0.2 + random.random() * 0.3,
            percentage=20 + random.randint(0, 29),
        ),
        ActionRanking(
            rank=3,
            action=2,
            action_name="Do Nothing",
            q_value=0.1 + random.random() * 0.2,
            confidence=0.05 + random.random() * 0.1,
            percentage=5 + random.randint(0, 9),
        ),
    ]

    heatmap = [[random.random() for _ in range(4)] for _ in range(4)]

    return ExplanationData(
        algorithm="DQN",
        chosen_action=action,
        chosen_action_name="Push Right" if action == 1 else "Push Left",
        confidence_score=confidence_score,
        top_3_actions=top_actions,
        reasoning=(
            f"Chose '{'Push Right' if action == 1 else 'Push Left'}' at step {i} "
            f"because the cart position ({obs.cart_position:.2f}) and pole angle ({obs.pole_angle:.2f}) "
            f"indicate this action will maximize future reward."
        ),
        all_values=[0.8, 1.2, 0.1],
        confidence_heatmap=heatmap,
    )


def generate_timeline_step(i: int, include_explanation: bool = True) -> TimelineStep:
    obs = _generate_observation(i)
    action = 1 if random.random() > 0.5 else 0
    reward = (10 if random.random() > 0.5 else -10) if random.random() > 0.7 else 1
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
    # We don't generate all steps for listing; provide lightweight summaries
    rng = random.Random(42)
    summaries: List[EpisodeSummary] = []
    for eid in range(1, count + 1):
        # Fake total reward deterministically per episode
        total_reward = 0.0
        # approximate reward: mostly 1s plus occasional +/-10; this is just a heuristic
        total_reward = float(
            sum(1 for _ in range(total_steps)) + rng.randint(-50, 50)
        )
        summaries.append(
            EpisodeSummary(episode_id=eid, total_steps=total_steps, total_reward=total_reward)
        )
    return summaries
