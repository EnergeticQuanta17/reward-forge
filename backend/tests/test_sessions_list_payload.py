"""/sessions omits per-episode metric arrays unless asked (they made the list response ~80 MB)."""
import asyncio
import json

from app import state
from app.api import sessions as sessions_api


class _FakeManager:
    def list_sessions(self):
        return [{"session_id": "s1", "status": "completed", "metrics_snapshot": {"episode_rewards": [1.0] * 5},
                 "artifacts": {"video_url": "/v.mp4", "execution_start": {"source": {"patch": "x" * 100}}, "execution_identity": {}}}]


def _call(monkeypatch, **kwargs):
    monkeypatch.setattr(state, "rl_manager", _FakeManager())
    response = asyncio.run(sessions_api.list_sessions(**kwargs))
    return json.loads(response.body)


def test_list_sessions_omits_metrics_by_default(monkeypatch):
    body = _call(monkeypatch)
    assert body["sessions"][0]["session_id"] == "s1"
    assert "metrics_snapshot" not in body["sessions"][0]
    assert body["sessions"][0]["artifacts"] == {"video_url": "/v.mp4"}


def test_list_sessions_includes_metrics_on_request(monkeypatch):
    body = _call(monkeypatch, include_metrics=True)
    assert body["sessions"][0]["metrics_snapshot"]["episode_rewards"] == [1.0] * 5
