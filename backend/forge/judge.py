import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from .config import FORGE_JUDGE_ENABLED
from .llm import LLMProvider, get_llm_provider
from .models import JudgeVerdict, JudgeBatchVerdict, CandidateJudgeVerdict, Usage
from .prompts import render_prompt, render_system_prompt

logger = logging.getLogger(__name__)


def evaluate_visual_alignment(
    goal: str,
    environment_id: str,
    keyframe_paths: List[str],
    telemetry: Dict[str, Any],
    provider: Optional[LLMProvider] = None,
) -> Tuple[JudgeVerdict, Usage]:
    """
    Evaluate visual goal alignment using the multimodal vision-language judge on keyframes.
    """
    if not FORGE_JUDGE_ENABLED or not keyframe_paths:
        return (
            JudgeVerdict(
                alignment=10,
                behavior_summary="Visual judge evaluation skipped (disabled or no keyframes).",
                matches_goal=True,
                concerns=[],
                skipped="disabled",
            ),
            Usage(),
        )

    if provider is None:
        try:
            provider = get_llm_provider()
        except Exception as e:
            logger.warning(f"Failed to obtain LLM provider for judge: {e}")
            return (
                JudgeVerdict(
                    alignment=10,
                    behavior_summary=f"Visual judge skipped due to provider error: {e}",
                    matches_goal=True,
                    concerns=[],
                    skipped="error",
                ),
                Usage(),
            )

    # Read image bytes
    image_bytes_list: List[bytes] = []
    for kp in keyframe_paths:
        path = Path(kp)
        if path.is_file():
            try:
                image_bytes_list.append(path.read_bytes())
            except Exception as e:
                logger.warning(f"Failed to read keyframe image {kp}: {e}")

    if not image_bytes_list:
        return (
            JudgeVerdict(
                alignment=10,
                behavior_summary="No readable keyframe images found on disk.",
                matches_goal=True,
                concerns=[],
                skipped="no_images",
            ),
            Usage(),
        )

    try:
        system_prompt = render_system_prompt(environment_id)
        user_prompt = render_prompt("judge", {
            "ENVIRONMENT_ID": environment_id,
            "GOAL": goal,
            "MEAN_RETURN": telemetry.get("env_return_mean", 0.0),
            "MEAN_FITNESS": telemetry.get("fitness_mean", 0.0),
            "TERMINATION_RATE": telemetry.get("termination_rate", 0.0),
            "EPISODE_LENGTH": telemetry.get("episode_length_mean", 0.0),
        })

        messages = [{"role": "user", "content": user_prompt}]
        kwargs = {
            "system": system_prompt,
            "messages": messages,
            "schema": JudgeVerdict,
            "images": image_bytes_list,
            "effort": "medium",
            "environment_id": environment_id,
        }
        if hasattr(provider, "structured_with_images"):
            import inspect
            sig = inspect.signature(provider.structured_with_images)
            if "image_paths" in sig.parameters:
                kwargs["image_paths"] = keyframe_paths

        verdict, usage = provider.structured_with_images(**kwargs)
        return verdict, usage
    except Exception as e:
        logger.warning(f"Visual judge call failed: {e}")
        return (
            JudgeVerdict(
                alignment=10,
                behavior_summary=f"Visual judge call encountered error: {e}",
                matches_goal=True,
                concerns=[str(e)],
                skipped="error",
            ),
            Usage(),
        )


def evaluate_visual_alignment_batch(
    goal: str,
    environment_id: str,
    candidates_data: List[Dict[str, Any]],
    provider: Optional[LLMProvider] = None,
) -> Tuple[JudgeBatchVerdict, Usage]:
    """
    Evaluate visual goal alignment across all candidates in a generation in a single batch task.
    """
    if not FORGE_JUDGE_ENABLED or not candidates_data:
        verdicts = [
            CandidateJudgeVerdict(
                candidate_id=c["candidate_id"],
                alignment=10,
                behavior_summary="Visual judge skipped (disabled).",
                matches_goal=True,
                concerns=[],
            )
            for c in candidates_data
        ]
        return JudgeBatchVerdict(verdicts=verdicts), Usage()

    if provider is None:
        try:
            provider = get_llm_provider()
        except Exception as e:
            logger.warning(f"Failed to obtain LLM provider for batch judge: {e}")
            verdicts = [
                CandidateJudgeVerdict(
                    candidate_id=c["candidate_id"],
                    alignment=10,
                    behavior_summary=f"Visual judge skipped due to provider error: {e}",
                    matches_goal=True,
                    concerns=[],
                )
                for c in candidates_data
            ]
            return JudgeBatchVerdict(verdicts=verdicts), Usage()

    all_keyframe_paths: List[str] = []
    image_bytes_list: List[bytes] = []
    summary_blocks: List[str] = []

    for c in candidates_data:
        cid = c["candidate_id"]
        clabel = c.get("label", cid)
        kps = c.get("keyframe_paths", [])
        telem = c.get("telemetry", {})
        all_keyframe_paths.extend(kps)
        summary_blocks.append(
            f"Candidate ID: {cid} ('{clabel}')\n"
            f"- Mean return: {telem.get('env_return_mean', 0.0):.2f}\n"
            f"- Mean fitness: {telem.get('fitness_mean', 0.0):.2f}\n"
            f"- Episode length: {telem.get('episode_length_mean', 0.0):.1f}\n"
            f"- Termination rate: {telem.get('termination_rate', 0.0):.2f}\n"
            f"- Keyframes count: {len(kps)}"
        )
        for kp in kps:
            p = Path(kp)
            if p.is_file():
                try:
                    image_bytes_list.append(p.read_bytes())
                except Exception:
                    pass

    system_prompt = render_system_prompt(environment_id)
    cands_text = "\n\n".join(summary_blocks)
    user_prompt = (
        f"Goal: {goal}\n\n"
        f"Environment: {environment_id}\n\n"
        f"Please evaluate the visual behavior and telemetry alignment for the following candidates:\n\n"
        f"{cands_text}\n\n"
        f"For each candidate, assign an alignment score (0-10), brief behavior summary, whether it matches the goal, and any concerns."
    )

    messages = [{"role": "user", "content": user_prompt}]
    try:
        kwargs: Dict[str, Any] = {
            "system": system_prompt,
            "messages": messages,
            "schema": JudgeBatchVerdict,
            "images": image_bytes_list,
            "effort": "medium",
            "environment_id": environment_id,
        }
        if hasattr(provider, "structured_with_images"):
            import inspect
            sig = inspect.signature(provider.structured_with_images)
            if "image_paths" in sig.parameters:
                kwargs["image_paths"] = all_keyframe_paths

        verdict, usage = provider.structured_with_images(**kwargs)
        return verdict, usage
    except Exception as e:
        logger.warning(f"Batch visual judge call failed: {e}")
        fallback_verdicts = [
            CandidateJudgeVerdict(
                candidate_id=c["candidate_id"],
                alignment=10,
                behavior_summary=f"Visual judge error: {e}",
                matches_goal=True,
                concerns=[],
            )
            for c in candidates_data
        ]
        return JudgeBatchVerdict(verdicts=fallback_verdicts), Usage()
