"""``FORGE_LLM_PROVIDER=local``: judge + designer on a local OpenAI-compatible server.

* Designer calls (``structured``: contract, reflection, repair) use the designer profile with
  thinking ON. Judge calls (``structured_with_images``) use the judge profile with thinking OFF.
* Thinking off -> ``response_format`` json_schema (llama.cpp compiles it to a GBNF grammar, vLLM
  uses structured outputs). Thinking on -> grammar only if the profile says the server applies it
  after the reasoning block; otherwise the schema goes into the prompt and the JSON is extracted.
* Every answer is validated with pydantic; invalid output gets up to ``MAX_REPAIR_ROUNDS`` repair
  retries with the validation errors fed back.
* The server lifecycle (start, health, stop, GPU lock) lives in ``local_server``; call
  ``end_generation()`` when a generation's model work is done.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from .config import MAX_REPAIR_ROUNDS
from .local_models import ModelProfile, designer_profile, judge_profile
from .local_server import LocalModelManager, LocalServerError, get_manager
from .models import Usage

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LocalOutputError(RuntimeError):
    pass


def request_timeout_s() -> float:
    try:
        return float(os.getenv("FORGE_LOCAL_REQUEST_TIMEOUT_S", "900"))
    except ValueError:
        return 900.0


def extract_json(text: str) -> Any:
    """Return the first JSON object in ``text`` (reasoning blocks and code fences ignored)."""
    if text is None:
        raise ValueError("empty response")
    cleaned = _THINK_RE.sub("", text)
    # An unterminated <think> (truncated output) -> keep what follows the last </think> if any.
    if "</think>" in cleaned.lower():
        cleaned = cleaned[cleaned.lower().rfind("</think>") + len("</think>"):]
    decoder = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object found in model output")


def encode_image(img_bytes: bytes, max_side: int) -> str:
    """Base64 JPEG data URL, downscaled so the long side is at most ``max_side``."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(img_bytes))
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
        if im.mode != "RGB":
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        img_bytes = buf.getvalue()
    except Exception as e:  # pragma: no cover - fall back to the original bytes
        logger.debug("Image re-encode skipped: %s", e)
    return "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")


class LocalOpenAIProvider:
    """LLMProvider over a local OpenAI-compatible endpoint, with model lifecycle management."""

    name = "local"

    def __init__(self, judge: Optional[ModelProfile] = None, designer: Optional[ModelProfile] = None,
                 manager: Optional[LocalModelManager] = None):
        self.judge = judge or judge_profile()
        self.designer = designer or designer_profile()
        self.manager = manager or get_manager()
        self.calls: List[Dict[str, Any]] = []   # provenance of each call (profile, thinking, attempts)

    # -- provenance -----------------------------------------------------------------------
    def model_label(self) -> str:
        if self.judge.id == self.designer.id:
            return self.judge.label()
        return f"designer={self.designer.label()}, judge={self.judge.label()}"

    def end_generation(self) -> None:
        self.manager.end_generation()

    # -- LLMProvider ------------------------------------------------------------------------
    def structured(self, *, system: str, messages: List[Dict[str, Any]], schema: Type[T],
                   effort: str = "high", environment_id: str = "CartPole-v1") -> Tuple[T, Usage]:
        return self._run(self.designer, system, messages, schema, thinking=True,
                         max_tokens=self.designer.max_tokens_designer, environment_id=environment_id)

    def structured_with_images(self, *, system: str, messages: List[Dict[str, Any]], schema: Type[T],
                               images: List[bytes], effort: str = "medium",
                               environment_id: str = "CartPole-v1",
                               image_captions: Optional[List[str]] = None) -> Tuple[T, Usage]:
        prof = self.judge
        if images and not prof.supports_images:
            raise LocalOutputError(f"Judge profile {prof.id} does not support images")
        images = list(images)[: prof.max_images]
        content: List[Dict[str, Any]] = []
        for i, img in enumerate(images):
            if image_captions and i < len(image_captions) and image_captions[i]:
                content.append({"type": "text", "text": image_captions[i]})
            content.append({"type": "image_url", "image_url": {"url": encode_image(img, prof.image_max_side)}})
        for msg in messages:
            if msg.get("role") == "user":
                if isinstance(msg.get("content"), str):
                    content.append({"type": "text", "text": msg["content"]})
                elif isinstance(msg.get("content"), list):
                    content.extend(msg["content"])
        return self._run(prof, system, [{"role": "user", "content": content}], schema, thinking=False,
                         max_tokens=prof.max_tokens_judge, environment_id=environment_id)

    # -- core -------------------------------------------------------------------------------
    def _run(self, prof: ModelProfile, system: str, messages: List[Dict[str, Any]], schema: Type[T],
             thinking: bool, max_tokens: int, environment_id: Optional[str] = None) -> Tuple[T, Usage]:
        base_url = self.manager.ensure(prof, environment_id=environment_id)
        use_grammar = (not thinking) or prof.grammar_with_thinking
        json_schema = schema.model_json_schema()
        sys_text = system
        if not use_grammar:
            sys_text += ("\n\nRespond with ONE JSON object that validates against this JSON Schema. "
                         "No prose outside the JSON.\n" + json.dumps(json_schema))
        convo: List[Dict[str, Any]] = [{"role": "system", "content": sys_text}] + [dict(m) for m in messages]
        usage = Usage(cost_usd=0.0)
        last_err = ""
        attempts = 1 + max(0, int(MAX_REPAIR_ROUNDS))
        base_convo = convo
        for attempt in range(attempts):
            body = self._body(prof, convo, schema.__name__, json_schema, thinking, use_grammar, max_tokens)
            text, u, finish = self._post(base_url, body)
            usage.prompt_tokens += u.get("prompt_tokens", 0) or 0
            usage.completion_tokens += u.get("completion_tokens", 0) or 0
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
            if finish == "length":
                # Output cut off at max_tokens (usually a runaway thinking block). Parsing a truncated
                # answer can pick up an inner object (e.g. just "fitness"), so never parse it. Retry the
                # original request with thinking off and the JSON-schema grammar, which always fits.
                last_err = (f"output truncated at max_tokens={max_tokens} "
                            f"(thinking={'on' if thinking else 'off'})")
                logger.warning("Local model %s: %s for %s (attempt %d/%d); retrying with thinking off "
                               "and grammar", prof.id, last_err, schema.__name__, attempt + 1, attempts)
                thinking, use_grammar = False, True
                convo = [{"role": "system", "content": system}] + [dict(m) for m in base_convo[1:]]
                continue
            try:
                parsed = schema.model_validate(extract_json(text))
                self.calls.append({"profile": prof.id, "schema": schema.__name__, "thinking": thinking,
                                   "grammar": use_grammar, "attempts": attempt + 1})
                return parsed, usage
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:2000]
                logger.warning("Local model %s returned invalid %s (attempt %d/%d): %s",
                               prof.id, schema.__name__, attempt + 1, attempts, last_err[:300])
                convo = convo + [
                    {"role": "assistant", "content": (text or "")[-4000:]},
                    {"role": "user", "content": (
                        f"Your previous answer was not a valid {schema.__name__} object. Errors:\n{last_err}\n"
                        "Return ONLY the corrected JSON object.")},
                ]
        raise LocalOutputError(f"Local model {prof.id} produced no valid {schema.__name__} after "
                               f"{attempts} attempts: {last_err[:500]}")

    def _body(self, prof: ModelProfile, convo: List[Dict[str, Any]], name: str, json_schema: Dict[str, Any],
              thinking: bool, use_grammar: bool, max_tokens: int) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": prof.model_name, "messages": convo, "max_tokens": max_tokens,
                                "stream": False}
        body.update(prof.sampling_thinking if thinking else prof.sampling_plain)
        if use_grammar:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": name, "schema": json_schema, "strict": True}}
        if prof.thinking_method == "chat_template_kwargs":
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        elif prof.thinking_method == "ollama_think":
            body["think"] = bool(thinking)
        elif prof.thinking_method == "prompt_suffix":
            last = body["messages"][-1]
            tag = " /think" if thinking else " /no_think"
            if isinstance(last.get("content"), str):
                body["messages"] = body["messages"][:-1] + [{**last, "content": last["content"] + tag}]
            else:
                body["messages"] = body["messages"][:-1] + [
                    {**last, "content": list(last["content"]) + [{"type": "text", "text": tag}]}]
        return body

    def _post(self, base_url: str, body: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
        try:
            r = requests.post(f"{base_url}/chat/completions", json=body, timeout=request_timeout_s())
        except requests.RequestException as e:
            raise LocalServerError(f"Local model request failed: {e}") from e
        if r.status_code != 200:
            raise LocalServerError(f"Local model returned HTTP {r.status_code}: {r.text[:500]}")
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return msg.get("content") or "", data.get("usage") or {}, choice.get("finish_reason") or "stop"
