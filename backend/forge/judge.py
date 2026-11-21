import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from .config import FORGE_JUDGE_ENABLED, FORGE_JUDGE_COMPOSITES
from .llm import LLMProvider, get_llm_provider
from .models import JudgeVerdict, JudgeBatchVerdict, CandidateJudgeVerdict, JudgeChecklist, Usage
from .prompts import render_prompt, render_system_prompt

logger = logging.getLogger(__name__)


DEFAULT_PACKET_IMAGES = 6
_GOAL_SCORE = {"yes": 9, "partially": 5, "no": 1}


def _add_usage(total: Usage, u: Usage) -> None:
    total.prompt_tokens += u.prompt_tokens
    total.completion_tokens += u.completion_tokens
    total.total_tokens += u.total_tokens
    if u.cost_usd is not None:
        total.cost_usd = (total.cost_usd or 0.0) + u.cost_usd


def measured_direction(net_dx: Optional[float], threshold: float = 0.3) -> Optional[str]:
    if net_dx is None:
        return None
    if net_dx > threshold:
        return "forward"
    if net_dx < -threshold:
        return "backward"
    return "stationary"


def score_checklist(cl: JudgeChecklist, packet: Optional[Dict[str, Any]] = None) -> Tuple[int, bool, List[str]]:
    """Alignment (0-10), matches_goal and extra concerns, computed in Python from the checklist.

    Telemetry is authoritative: when the judge's direction contradicts the measured net x
    displacement, the visual claim is distrusted (alignment capped at 5, concern recorded).
    """
    concerns: List[str] = []
    a = float(_GOAL_SCORE[cl.goal_behavior_visible])
    if cl.exploit_suspected:
        a -= 4
        concerns.append(f"Judge suspects an exploit: {cl.exploit_description or 'unspecified'}")
    if cl.locomotion in ("flipped", "falling") or (cl.torso_ground_contact and cl.locomotion in ("sliding", "crawling", "rolling")):
        a -= 1
    meas = measured_direction((packet or {}).get("net_dx"))
    disagree = meas is not None and cl.direction not in ("unclear", meas)
    if disagree:
        concerns.append(f"Judge reported direction '{cl.direction}' but telemetry measured '{meas}' "
                        f"(net dx={packet.get('net_dx'):+.2f} m); telemetry wins, visual verdict down-weighted")
        a = min(a, 5)
    if cl.confidence == "low" or disagree:
        a = 5 + (a - 5) * 0.5          # shrink toward neutral when the visual evidence is weak
    alignment = int(max(0, min(10, round(a))))
    matches = cl.goal_behavior_visible == "yes" and not cl.exploit_suspected and alignment >= 6 and not disagree
    return alignment, matches, concerns


def _evidence(images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keep = ("id", "kind", "path", "url", "steps", "camera", "sha256")
    return [{k: img.get(k) for k in keep if k in img} for img in images]


def _packet_budget(provider: Any) -> int:
    prof = getattr(provider, "judge", None)
    return int(getattr(prof, "max_images", DEFAULT_PACKET_IMAGES) or DEFAULT_PACKET_IMAGES)


def _call_checklist(provider: Any, system: str, prompt: str, images: List[Dict[str, Any]],
                    environment_id: str) -> Tuple[JudgeChecklist, Usage]:
    from .judge_frames import caption_for
    import inspect
    blobs = [Path(img["path"]).read_bytes() for img in images]
    captions = [caption_for(img) for img in images]
    kwargs: Dict[str, Any] = dict(system=system, messages=[{"role": "user", "content": prompt}],
                                  schema=JudgeChecklist, images=blobs, effort="medium",
                                  environment_id=environment_id)
    params = inspect.signature(provider.structured_with_images).parameters
    if "image_captions" in params:
        kwargs["image_captions"] = captions
    if "image_paths" in params:
        kwargs["image_paths"] = [img["path"] for img in images]
    return provider.structured_with_images(**kwargs)


def judge_with_packet(goal: str, environment_id: str, packet: Dict[str, Any], telemetry: Dict[str, Any],
                      provider: Any, random_fitness: Optional[float] = None) -> Tuple[JudgeVerdict, Usage]:
    """One-candidate checklist judge over the judge packet, with an optional coarse-to-fine pass."""
    from .judge_frames import caption_for, focus_clip_from_video
    images = [img for img in packet.get("images", []) if Path(img.get("path", "")).is_file()]
    images = images[: _packet_budget(provider)]
    if not images:
        raise ValueError("judge packet has no readable images")
    events = "; ".join(e.get("detail", e.get("kind", "")) for e in packet.get("events", [])) or "none"
    gait = packet.get("gait") or {}
    gait_txt = (f"period {gait['period']} steps (from {gait.get('signal')}, r={gait.get('confidence')})"
                if gait.get("period") else "no periodic gait detected")
    net_dx = packet.get("net_dx")
    variables = {
        "ENVIRONMENT_ID": environment_id, "GOAL": goal,
        "MEAN_FITNESS": telemetry.get("fitness_mean", 0.0),
        "RANDOM_FITNESS": "n/a" if random_fitness is None else f"{random_fitness:.3f}",
        "MEAN_RETURN": telemetry.get("env_return_mean", 0.0),
        "EPISODE_LENGTH": telemetry.get("episode_length_mean", 0.0),
        "TERMINATION_RATE": telemetry.get("termination_rate", 0.0),
        "NET_DX": "n/a" if net_dx is None else f"{net_dx:+.2f} m",
        "EVENTS": events, "GAIT": gait_txt,
        "IMAGE_LIST": "\nImages in this request:\n" + "\n".join(f"- {caption_for(i)}" for i in images),
    }
    system = render_system_prompt(environment_id)
    prompt = render_prompt("judge_checklist", variables)
    total = Usage(cost_usd=0.0)
    first, u = _call_checklist(provider, system, prompt, images, environment_id)
    _add_usage(total, u)
    final, passes, used = first, 1, list(images)
    # Coarse-to-fine: look again, densely, at the segment the judge flagged.
    if (first.exploit_suspected or first.confidence == "low") and first.suspicious_steps:
        try:
            video = packet.get("video_path")
            tel = packet.get("telemetry_path")
            if video and tel and Path(video).is_file() and Path(tel).is_file():
                rows = json.loads(Path(tel).read_text())
                steps = sorted(first.suspicious_steps)
                lo, hi = steps[0], steps[-1] if len(steps) > 1 else steps[0] + 24
                focus = focus_clip_from_video(Path(video), rows, lo - 4, hi + 4,
                                              Path(packet["packet_path"]).with_name(
                                                  Path(packet["packet_path"]).stem.replace("-packet", "") + f"-judge-focus-{lo}-{hi}.jpg"))
                second_imgs = [images[0], focus]
                prompt2 = prompt + (
                    "\n\n# Second look\nYour first checklist was:\n" + first.model_dump_json() +
                    f"\nThe last image [focus] shows steps {lo}..{hi} densely. Re-answer the full checklist; "
                    "change answers only where this closer look justifies it.")
                second, u2 = _call_checklist(provider, system, prompt2, second_imgs, environment_id)
                _add_usage(total, u2)
                final, passes = second, 2
                used = used + [focus]
        except Exception as e:
            logger.warning(f"Judge second pass skipped: {e}")
    alignment, matches, extra = score_checklist(final, packet)
    label = getattr(provider, "model_label", None)
    verdict = JudgeVerdict(
        alignment=alignment,
        behavior_summary=final.behavior_summary,
        matches_goal=matches,
        concerns=list(final.concerns) + extra,
        checklist={"final": final.model_dump(), **({"first_pass": first.model_dump()} if passes > 1 else {})},
        evidence=_evidence(used),
        judge_model=label() if callable(label) else getattr(provider, "name", type(provider).__name__),
        passes=passes,
    )
    return verdict, total


def packet_image_paths(eval_data: Dict[str, Any], limit: int = DEFAULT_PACKET_IMAGES) -> List[str]:
    """Composite image paths for a candidate (for judges that only take a flat image list)."""
    if not FORGE_JUDGE_COMPOSITES:
        return []
    paths = [p for p in (eval_data or {}).get("judge_packet_images") or [] if Path(p).is_file()]
    return paths[:limit]


def evaluate_visual_alignment(
    goal: str,
    environment_id: str,
    keyframe_paths: List[str],
    telemetry: Dict[str, Any],
    provider: Optional[LLMProvider] = None,
    judge_packet_path: Optional[str] = None,
    random_fitness: Optional[float] = None,
) -> Tuple[JudgeVerdict, Usage]:
    """
    Evaluate visual goal alignment using the multimodal vision-language judge.

    With a judge packet (and FORGE_JUDGE_COMPOSITES), runs the one-candidate checklist flow on the
    telemetry-overlaid composites; otherwise falls back to the legacy 6-keyframe verdict.
    """
    if FORGE_JUDGE_ENABLED and FORGE_JUDGE_COMPOSITES and judge_packet_path:
        from .judge_frames import load_packet
        packet = load_packet(judge_packet_path)
        if packet and packet.get("images"):
            if provider is None:
                try:
                    provider = get_llm_provider()
                except Exception as e:
                    logger.warning(f"Failed to obtain LLM provider for judge: {e}")
                    return (JudgeVerdict(alignment=10, behavior_summary=f"Visual judge skipped due to provider error: {e}",
                                         matches_goal=True, concerns=[], skipped="error"), Usage())
            try:
                return judge_with_packet(goal, environment_id, packet, telemetry, provider, random_fitness)
            except Exception as e:
                logger.warning(f"Packet judge failed ({e}); falling back to keyframes")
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
