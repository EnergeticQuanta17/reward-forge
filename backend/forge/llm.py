import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Protocol, Type, TypeVar, Tuple, List, Dict, Any, Optional
from pydantic import BaseModel

from .config import FORGE_LLM_PROVIDER, FORGE_LLM_MODEL, LLM_PRICING
from .models import (
    Usage,
    GoalContractDraft,
    ReflectionDraft,
    RewardCandidateDraft,
    JudgeVerdict,
    JudgeChecklist,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMProvider(Protocol):
    """Protocol for LLM structured output generation."""

    def structured(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        effort: str = "high",
        environment_id: str = "CartPole-v1",
    ) -> Tuple[T, Usage]:
        """Generate structured response conforming to schema."""
        ...

    def structured_with_images(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        images: List[bytes],
        effort: str = "medium",
        environment_id: str = "CartPole-v1",
    ) -> Tuple[T, Usage]:
        """Generate structured response with image inputs."""
        ...


class FakeProvider:
    """Deterministic offline provider returning valid fixtures without network calls."""

    def __init__(self, fixtures_path: Optional[str] = None):
        if fixtures_path is None:
            fixtures_path = str(Path(__file__).parent / "fixtures" / "fake_responses.json")
        self.fixtures_path = fixtures_path
        with open(fixtures_path, "r") as f:
            self.fixtures = json.load(f)

    def _get_env_fixtures(self, environment_id: str) -> Dict[str, Any]:
        if environment_id in self.fixtures:
            return self.fixtures[environment_id]
        return self.fixtures.get("CartPole-v1", {})

    def structured(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        effort: str = "high",
        environment_id: str = "CartPole-v1",
    ) -> Tuple[T, Usage]:
        env_data = self._get_env_fixtures(environment_id)
        # Offline fixtures make no LLM calls: report zero usage and zero cost.
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=0.0)

        if schema is GoalContractDraft:
            return schema.model_validate(env_data["contract"]), usage
        elif schema is ReflectionDraft:
            reflection = self._bind_candidate_ids(env_data["reflection"], messages)
            return schema.model_validate(reflection), usage
        elif schema is RewardCandidateDraft:
            cand_dict = env_data["contract"]["candidates"][0]
            return schema.model_validate(cand_dict), usage
        elif schema is JudgeChecklist:
            # direction "unclear" so the offline fixture never contradicts measured telemetry.
            return (
                schema.model_validate({
                    "direction": "unclear", "upright": True, "locomotion": "other",
                    "torso_ground_contact": False, "goal_behavior_visible": "yes",
                    "exploit_suspected": False, "exploit_description": "",
                    "behavior_summary": f"Offline fixture verdict for {environment_id} (no model call)",
                    "concerns": [], "evidence": ["img0"], "confidence": "medium", "suspicious_steps": [],
                }),
                usage,
            )
        elif schema is JudgeVerdict:
            return (
                schema.model_validate({
                    "alignment": 9,
                    "behavior_summary": f"Good alignment with goal in {environment_id}",
                    "matches_goal": True,
                    "concerns": [],
                }),
                usage,
            )
        else:
            raise ValueError(f"FakeProvider has no mock data for schema: {schema}")

    @staticmethod
    def _bind_candidate_ids(reflection: Dict[str, Any], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Replace fixture placeholders (cand_0, cand_1, …) with the real candidate ids from the prompt,
        so verdict chips and lineage point at candidates that actually exist."""
        import copy
        import re

        text = " ".join(
            m.get("content", "") if isinstance(m.get("content"), str)
            else " ".join(p.get("text", "") for p in m.get("content", []) if isinstance(p, dict))
            for m in messages
        )
        real_ids: List[str] = []
        for match in re.findall(r"\bforge_[0-9a-zA-Z]+_c_g\d+_\d+\b", text):
            if match not in real_ids:
                real_ids.append(match)

        if not real_ids:
            return reflection  # no candidate context in the prompt (e.g. unit tests): leave as-is

        def resolve(placeholder: Optional[str]) -> Optional[str]:
            if not placeholder:
                return placeholder
            m = re.fullmatch(r"cand_(\d+)", placeholder)
            if not m:
                return placeholder
            idx = int(m.group(1))
            return real_ids[idx] if idx < len(real_ids) else None

        out = copy.deepcopy(reflection)
        per_candidate = []
        for v in out.get("per_candidate", []):
            cid = v.get("candidate_id")
            rid = resolve(cid) or cid
            if rid:
                per_candidate.append({**v, "candidate_id": rid})
        out["per_candidate"] = per_candidate or out.get("per_candidate", [])
        for c in out.get("next_candidates", []):
            c["parent_candidate_id"] = resolve(c.get("parent_candidate_id"))
        return out

    def structured_with_images(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        images: List[bytes],
        effort: str = "medium",
        environment_id: str = "CartPole-v1",
    ) -> Tuple[T, Usage]:
        return self.structured(
            system=system,
            messages=messages,
            schema=schema,
            effort=effort,
            environment_id=environment_id,
        )


class AnthropicProvider:
    """Anthropic Claude API provider with structured output support."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        import anthropic
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")
        self.model = model or os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL)
        self.client = anthropic.Anthropic(api_key=self.api_key)

    def structured(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        effort: str = "high",
        environment_id: str = "CartPole-v1",
    ) -> Tuple[T, Usage]:
        import anthropic

        retries = 3
        backoff = 2.0

        # Enable prompt caching on system prompt block
        system_blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

        # Output effort configuration if supported
        output_config = {"effort": effort} if effort else None

        for attempt in range(retries):
            try:
                # Use client.messages.parse for type-safe schema generation
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "max_tokens": 16000,
                    "system": system_blocks,
                    "messages": messages,
                    "output_format": schema,
                }
                if output_config:
                    kwargs["output_config"] = output_config

                try:
                    response = self.client.messages.parse(**kwargs)
                except Exception as parse_err:
                    # If output_config is rejected by specific model/tier, retry without it
                    if output_config and "output_config" in str(parse_err):
                        kwargs.pop("output_config", None)
                        response = self.client.messages.parse(**kwargs)
                    else:
                        raise parse_err

                if response.stop_reason == "refusal":
                    stop_details = getattr(response, "stop_details", None)
                    category = getattr(stop_details, "category", None) if stop_details else None
                    raise RuntimeError(f"Anthropic model refused request (category: {category or 'unspecified'})")

                parsed = response.parsed_output
                if parsed is None:
                    raise RuntimeError("No parsed structured output returned from Anthropic")

                in_toks = getattr(response.usage, "input_tokens", 0) or 0
                out_toks = getattr(response.usage, "output_tokens", 0) or 0
                cache_read_toks = getattr(response.usage, "cache_read_input_tokens", 0) or 0
                tot_toks = in_toks + out_toks

                pricing = LLM_PRICING.get(self.model) or LLM_PRICING.get("default", {"input": 4.0, "output": 20.0, "cache_read": 0.40})
                uncached_in = max(0, in_toks - cache_read_toks)
                cost = (
                    uncached_in * pricing["input"]
                    + cache_read_toks * pricing.get("cache_read", pricing["input"] * 0.1)
                    + out_toks * pricing["output"]
                ) / 1_000_000.0

                usage = Usage(
                    prompt_tokens=in_toks,
                    completion_tokens=out_toks,
                    total_tokens=tot_toks,
                    cost_usd=round(cost, 5),
                )
                return parsed, usage

            except anthropic.RateLimitError as e:
                logger.warning(f"Rate limited by Anthropic API (attempt {attempt+1}/{retries}): {e}")
                if attempt == retries - 1:
                    raise
                time.sleep(backoff)
                backoff *= 2.0
            except anthropic.APIConnectionError as e:
                logger.warning(f"Connection error to Anthropic API (attempt {attempt+1}/{retries}): {e}")
                if attempt == retries - 1:
                    raise
                time.sleep(backoff)
                backoff *= 2.0
            except anthropic.APIStatusError as e:
                logger.error(f"Anthropic API status error: {e}")
                raise

        raise RuntimeError("Failed to obtain structured response from Anthropic provider")

    def structured_with_images(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        images: List[bytes],
        effort: str = "medium",
        environment_id: str = "CartPole-v1",
    ) -> Tuple[T, Usage]:
        # Inject images into user message
        content = []
        for img_bytes in images:
            b64_data = base64.b64encode(img_bytes).decode("utf-8")
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64_data,
                },
            })

        for msg in messages:
            if msg.get("role") == "user":
                if isinstance(msg.get("content"), str):
                    content.append({"type": "text", "text": msg["content"]})
                elif isinstance(msg.get("content"), list):
                    content.extend(msg["content"])

        multimodal_messages = [{"role": "user", "content": content}]
        return self.structured(
            system=system,
            messages=multimodal_messages,
            schema=schema,
            effort=effort,
            environment_id=environment_id,
        )


def get_llm_provider(provider_type: Optional[str] = None, forge_id: Optional[str] = None) -> LLMProvider:
    """Factory for LLM providers."""
    p_type = provider_type or os.getenv("FORGE_LLM_PROVIDER", FORGE_LLM_PROVIDER)
    if p_type.lower() == "fake":
        return FakeProvider()
    elif p_type.lower() == "anthropic":
        return AnthropicProvider()
    elif p_type.lower() == "local":
        from .local_provider import LocalOpenAIProvider
        return LocalOpenAIProvider()
    elif p_type.lower() in ("agent", "mcp-agent"):
        from .agent_bridge import AgentBridgeProvider
        return AgentBridgeProvider(forge_id=forge_id or "")
    else:
        raise ValueError(f"Unknown LLM provider: {p_type}")
