import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.security import ReadOnlyGateMiddleware, rate_limiter, cors_origins_from_env


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    rate_limiter.reset()
    for k in ("RLS_PUBLIC_READONLY", "RLS_ADMIN_TOKEN", "RLS_LLM_RATE_LIMIT", "RLS_CORS_ORIGINS"):
        monkeypatch.delenv(k, raising=False)


def make_client():
    app = FastAPI()
    app.add_middleware(ReadOnlyGateMiddleware)

    @app.get("/api/forge")
    def lst():
        return {"ok": True}

    @app.post("/api/forge/{fid}/start")
    def start(fid: str):
        return {"started": fid}

    @app.post("/api/forge/draft")
    def draft():
        return {"drafted": True}

    @app.delete("/api/forge/{fid}")
    def rm(fid: str):
        return {"deleted": fid}

    return TestClient(app)


def test_open_when_flag_off():
    c = make_client()
    assert c.delete("/api/forge/x").status_code == 200


def test_readonly_blocks_mutations(monkeypatch):
    monkeypatch.setenv("RLS_PUBLIC_READONLY", "1")
    monkeypatch.setenv("RLS_ADMIN_TOKEN", "s3cret")
    c = make_client()
    assert c.get("/api/forge").status_code == 200
    for r in (c.post("/api/forge/draft"), c.delete("/api/forge/x"), c.post("/api/forge/a/start")):
        assert r.status_code == 403
    assert c.delete("/api/forge/x", headers={"Authorization": "Bearer wrong"}).status_code == 403
    assert c.delete("/api/forge/x", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_unset_admin_token_locks_everyone_out(monkeypatch):
    monkeypatch.setenv("RLS_PUBLIC_READONLY", "1")
    c = make_client()
    assert c.post("/api/forge/draft", headers={"Authorization": "Bearer "}).status_code == 403


def test_llm_rate_limit(monkeypatch):
    monkeypatch.setenv("RLS_LLM_RATE_LIMIT", "2")
    c = make_client()
    assert c.post("/api/forge/draft").status_code == 200
    assert c.post("/api/forge/draft").status_code == 200
    r = c.post("/api/forge/draft")
    assert r.status_code == 429 and "retry-after" in r.headers
    assert c.get("/api/forge").status_code == 200


def test_cors_env(monkeypatch):
    monkeypatch.setenv("RLS_CORS_ORIGINS", "https://a.pages.dev/, https://b.example")
    assert cors_origins_from_env() == ["https://a.pages.dev", "https://b.example"]


def test_websocket_gate(monkeypatch):
    from app import state
    from app.websocket.connection_manager import ConnectionManager
    from app.websocket.endpoint import websocket_endpoint

    monkeypatch.setenv("RLS_PUBLIC_READONLY", "1")
    monkeypatch.setenv("RLS_ADMIN_TOKEN", "s3cret")
    monkeypatch.setattr(state, "manager", ConnectionManager(), raising=False)
    app = FastAPI()
    app.websocket("/ws")(websocket_endpoint)
    c = TestClient(app)

    with c.websocket_connect("/ws") as ws:
        ws.send_text('{"type":"start_training","data":{}}')
        msg = ws.receive_json()
        assert msg["type"] == "error" and "owner token" in msg["data"]["message"]
        ws.send_text('{"type":"auth","data":{"token":"nope"}}')
        assert ws.receive_json()["data"]["authenticated"] is False
        ws.send_text('{"type":"auth","data":{"token":"s3cret"}}')
        assert ws.receive_json()["data"]["authenticated"] is True

    with c.websocket_connect("/ws?token=s3cret") as ws:
        ws.send_text('{"type":"nonexistent_type","data":{}}')
        assert "Unknown message type" in ws.receive_json()["data"]["message"]
