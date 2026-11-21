"""Registry of local model profiles for the ``local`` forge provider.

A profile says how to obtain and serve one model behind an OpenAI-compatible API. Judge and
designer each pick a profile by id (``FORGE_LOCAL_JUDGE_MODEL`` / ``FORGE_LOCAL_DESIGNER_MODEL``);
the same id for both loads the model once. Add or override profiles without code changes via a
YAML/JSON file named by ``FORGE_LOCAL_MODELS_FILE`` (a mapping ``{profile_id: {field: value}}``;
fields merge over a built-in profile with the same id, or define a new one).

Sizes below were read from the Hugging Face API on 2026-11-19 (GiB). VRAM math for a headless
16 GiB RTX 5070 Ti is in .claude/plans/workstation/local-model-provider.md.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SERVER_TYPES = ("llama.cpp", "vllm", "ollama", "external")
THINKING_METHODS = ("chat_template_kwargs", "ollama_think", "prompt_suffix", "none")
DEFAULT_PORT = 8081  # the frontend dev server uses 8080
DEFAULT_PROFILE = "qwen3.8-27b-q3kxl"


@dataclass
class ModelProfile:
    id: str
    server: str = "llama.cpp"                 # llama.cpp | vllm | ollama | external
    model_name: str = ""                      # "model" field sent in requests
    hf_repo: Optional[str] = None
    gguf_file: Optional[str] = None
    mmproj: Optional[str] = None
    quant: Optional[str] = None
    weights_gib: Optional[float] = None
    ctx: int = 32768
    launch_args: List[str] = field(default_factory=list)   # extra server args
    command: Optional[List[str]] = None       # full command override ({port}, {host}, {ctx} placeholders)
    base_url: Optional[str] = None            # external/ollama endpoint (…/v1)
    supports_images: bool = True
    thinking_method: str = "chat_template_kwargs"
    grammar_with_thinking: bool = False       # send json_schema grammar while thinking is on?
    sampling_thinking: Dict[str, Any] = field(default_factory=lambda: {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
    sampling_plain: Dict[str, Any] = field(default_factory=lambda: {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
    max_tokens_judge: int = 1500
    max_tokens_designer: int = 12000
    # Judge image budget (composites are resized to image_max_side on the long edge).
    max_images: int = 6
    image_max_side: int = 768
    tokens_per_image_est: int = 600
    notes: str = ""

    @property
    def is_managed(self) -> bool:
        """True when RL Studio starts/stops the server process itself."""
        return self.server in ("llama.cpp", "vllm")

    def label(self) -> str:
        return f"{self.id} ({self.quant})" if self.quant else self.id


_LLAMA_COMMON = ["--jinja", "-ngl", "99", "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                 "--reasoning-format", "deepseek", "--parallel", "1"]

BUILTIN_PROFILES: Dict[str, Dict[str, Any]] = {
    # Default: strongest Qwen3.8-27B quant that fits fully in 16 GiB with a 32k q8_0 KV cache.
    "qwen3.8-27b-q3kxl": dict(
        server="llama.cpp", model_name="qwen3.8-27b", hf_repo="unsloth/Qwen3.8-27B-GGUF",
        gguf_file="Qwen3.8-27B-UD-Q3_K_XL.gguf", mmproj="mmproj-F16.gguf", quant="UD-Q3_K_XL",
        weights_gib=12.24, ctx=32768, launch_args=list(_LLAMA_COMMON),
        notes="~15.5 GiB est. total at 32k ctx; headless 16 GiB card only."),
    # ~1 GiB more headroom (e.g. if anything else touches the GPU).
    "qwen3.8-27b-iq3s": dict(
        server="llama.cpp", model_name="qwen3.8-27b", hf_repo="unsloth/Qwen3.8-27B-GGUF",
        gguf_file="Qwen3.8-27B-UD-IQ3_S.gguf", mmproj="mmproj-F16.gguf", quant="UD-IQ3_S",
        weights_gib=11.21, ctx=32768, launch_args=list(_LLAMA_COMMON)),
    # 4-bit quality; does NOT fit fully -> some layers on CPU (slower). Tune -ngl to ~15 GiB used.
    "qwen3.8-27b-iq4xs-offload": dict(
        server="llama.cpp", model_name="qwen3.8-27b", hf_repo="unsloth/Qwen3.8-27B-GGUF",
        gguf_file="Qwen3.8-27B-UD-IQ4_XS.gguf", mmproj="mmproj-F16.gguf", quant="UD-IQ4_XS",
        weights_gib=13.37, ctx=32768,
        launch_args=[a if a != "99" else "56" for a in _LLAMA_COMMON],
        notes="partial CPU offload (-ngl 56); start lower if OOM."),
    # Most mature fallback (published video benchmarks). UD-Q3_K_XL is 13.48 GiB -> use UD-IQ3_XXS.
    "qwen3.6-27b-iq3xxs": dict(
        server="llama.cpp", model_name="qwen3.6-27b", hf_repo="unsloth/Qwen3.6-27B-GGUF",
        gguf_file="Qwen3.6-27B-UD-IQ3_XXS.gguf", mmproj="mmproj-F16.gguf", quant="UD-IQ3_XXS",
        weights_gib=11.17, ctx=32768, launch_args=list(_LLAMA_COMMON)),
    # Fast small model at 8-bit (8.87 GiB) - weaker physical reasoning, much faster.
    "qwen3.5-9b-q8": dict(
        server="llama.cpp", model_name="qwen3.5-9b", hf_repo="unsloth/Qwen3.5-9B-GGUF",
        gguf_file="Qwen3.5-9B-Q8_0.gguf", mmproj="mmproj-F16.gguf", quant="Q8_0",
        weights_gib=8.87, ctx=32768, launch_args=list(_LLAMA_COMMON), max_images=8),
    # vLLM template (native video path; repo/quant not verified here - check before use).
    "qwen3.5-9b-vllm-fp8": dict(
        server="vllm", model_name="Qwen/Qwen3.5-9B-FP8", hf_repo="Qwen/Qwen3.5-9B-FP8", quant="FP8",
        ctx=32768, grammar_with_thinking=True,
        launch_args=["--max-model-len", "32768", "--gpu-memory-utilization", "0.90",
                     "--limit-mm-per-prompt", '{"image":12}', "--reasoning-parser", "qwen3"],
        notes="template: verify the repo exists and your vLLM build has sm_120 kernels."),
    # Ollama daemon (not started by RL Studio; models unloaded with keep_alive=0).
    "ollama": dict(
        server="ollama", model_name=os.getenv("FORGE_OLLAMA_MODEL", "qwen3.6:27b"),
        base_url="http://127.0.0.1:11434/v1", thinking_method="ollama_think",
        notes="Ollama's published 27B Q4_K_M quants are larger than 16 GB; pick a model that fits."),
    # Anything already running and OpenAI-compatible (LM Studio, a remote box, a hand-run llama-server).
    "external": dict(
        server="external", model_name="", base_url=None, thinking_method="chat_template_kwargs"),
}


def _load_override_file(path: str) -> Dict[str, Dict[str, Any]]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"FORGE_LOCAL_MODELS_FILE not found: {p}")
    text = p.read_text()
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("FORGE_LOCAL_MODELS_FILE must contain a mapping {profile_id: {...}}")
    return data


def all_profiles() -> Dict[str, Dict[str, Any]]:
    profiles = copy.deepcopy(BUILTIN_PROFILES)
    override = os.getenv("FORGE_LOCAL_MODELS_FILE")
    if override:
        for pid, spec in _load_override_file(override).items():
            profiles[pid] = {**profiles.get(pid, {}), **(spec or {})}
    return profiles


def get_profile(profile_id: Optional[str] = None) -> ModelProfile:
    pid = profile_id or DEFAULT_PROFILE
    profiles = all_profiles()
    if pid not in profiles:
        raise ValueError(f"Unknown local model profile {pid!r}. Known: {sorted(profiles)}")
    spec = dict(profiles[pid])
    known = {f.name for f in fields(ModelProfile)}
    unknown = set(spec) - known
    if unknown:
        raise ValueError(f"Profile {pid!r} has unknown fields: {sorted(unknown)}")
    prof = ModelProfile(id=pid, **spec)
    if prof.server not in SERVER_TYPES:
        raise ValueError(f"Profile {pid!r}: server must be one of {SERVER_TYPES}")
    if prof.thinking_method not in THINKING_METHODS:
        raise ValueError(f"Profile {pid!r}: thinking_method must be one of {THINKING_METHODS}")
    if prof.server == "external":
        prof.base_url = os.getenv("FORGE_LOCAL_BASE_URL", prof.base_url or "")
        prof.model_name = os.getenv("FORGE_LOCAL_MODEL_NAME", prof.model_name or "local")
        if not prof.base_url:
            raise ValueError("The 'external' profile needs FORGE_LOCAL_BASE_URL (e.g. http://127.0.0.1:8081/v1)")
    return prof


def judge_profile() -> ModelProfile:
    return get_profile(os.getenv("FORGE_LOCAL_JUDGE_MODEL") or DEFAULT_PROFILE)


def designer_profile() -> ModelProfile:
    return get_profile(os.getenv("FORGE_LOCAL_DESIGNER_MODEL") or os.getenv("FORGE_LOCAL_JUDGE_MODEL") or DEFAULT_PROFILE)


def local_port() -> int:
    try:
        return int(os.getenv("FORGE_LOCAL_PORT", str(DEFAULT_PORT)))
    except ValueError:
        return DEFAULT_PORT
