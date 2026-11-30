"""Public read-only gate, admin token check and tiny in-memory rate limiter.

Environment:
  RLS_PUBLIC_READONLY=1   mutating REST routes and WS messages need the admin token
  RLS_ADMIN_TOKEN=...     the token (Authorization: Bearer <token>, or ?token= on WS)
  RLS_CORS_ORIGINS=a,b    comma list of allowed CORS origins
  RLS_LLM_RATE_LIMIT=N    LLM-calling requests allowed per window per client (default 10)
  RLS_LLM_RATE_WINDOW=S   window seconds (default 3600)

Environment variables are read at request time so tests and operators can toggle them.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

# WebSocket message types that only read state. Everything else needs the token
# when RLS_PUBLIC_READONLY is on.
WS_READONLY_TYPES = {
    "auth",
    "get_environments", "get_algorithms", "get_environment_details",
    "get_algorithm_details", "validate_hyperparameters", "get_config_statistics",
    "get_session_status", "list_sessions", "get_system_status", "chart_config_request",
    "get_step_frame", "start_watching_job", "stop_watching_job",
    "list_reward_policies", "get_reward_templates", "load_reward_template",
    "load_reward_policy",
}

# REST paths that call an LLM (rate limited even for the admin).
LLM_PATHS = [re.compile(r"^/api/forge/draft/?$"), re.compile(r"^/api/forge/[^/]+/start/?$")]


def readonly_enabled() -> bool:
    return os.getenv("RLS_PUBLIC_READONLY", "").strip().lower() in {"1", "true", "yes"}


def admin_token() -> str:
    return os.getenv("RLS_ADMIN_TOKEN", "")


def token_ok(candidate: Optional[str]) -> bool:
    """Constant-time compare. An unset admin token means nobody is authorised."""
    expected = admin_token()
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate.encode(), expected.encode())


def bearer_from_header(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    parts = value.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def cors_origins_from_env() -> list[str]:
    raw = os.getenv("RLS_CORS_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


class RateLimiter:
    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window: float, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = RateLimiter()


def _client_key(scope) -> str:
    headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
    fwd = headers.get("cf-connecting-ip") or headers.get("x-forwarded-for", "").split(",")[0].strip()
    if fwd:
        return fwd
    client = scope.get("client")
    return client[0] if client else "unknown"


async def _send_json(send, status: int, body: dict, extra_headers=None):
    payload = json.dumps(body).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]
    headers += extra_headers or []
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": payload})


class ReadOnlyGateMiddleware:
    """Pure ASGI middleware (does not buffer bodies, does not touch WebSockets)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        method = scope["method"].upper()
        path = scope["path"]
        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        authed = token_ok(bearer_from_header(headers.get("authorization")))

        if readonly_enabled() and method not in SAFE_METHODS and not authed:
            return await _send_json(send, 403, {
                "detail": "This is a public read-only deployment. Starting runs or changing data requires the owner token."
            })

        if method == "POST" and any(p.match(path) for p in LLM_PATHS):
            limit = int(os.getenv("RLS_LLM_RATE_LIMIT", "10"))
            window = float(os.getenv("RLS_LLM_RATE_WINDOW", "3600"))
            if not rate_limiter.allow(f"llm:{_client_key(scope)}", limit, window):
                return await _send_json(send, 429, {"detail": "Rate limit exceeded for LLM-backed endpoints."},
                                        [(b"retry-after", str(int(window)).encode())])
        return await self.app(scope, receive, send)
