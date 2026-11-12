import json
import os
import tempfile
import threading
import time
import pytest
from fastapi.testclient import TestClient

from app.application import create_app
from database.forge_store import get_forge_store, ForgeRecord, AgentTask, utc_now
import app.api.agent as agent_api_module


@pytest.fixture
def app_and_store():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "agent_api_test.db")
        store = get_forge_store(db_path)
        app = create_app()
        app.state.forge_store = store
        client = TestClient(app)
        yield client, store


def test_heartbeat_updates_capabilities(app_and_store):
    client, store = app_and_store

    # Initial capabilities: not connected
    cap_res = client.get("/api/forge/capabilities")
    assert cap_res.status_code == 200
    caps = cap_res.json()
    assert "engines" in caps
    assert caps["engines"]["agent"]["connected"] is False

    # Send heartbeat
    hb_res = client.post(
        "/api/agent/heartbeat",
        json={"client_name": "claude-code", "client_version": "2.1.0"},
    )
    assert hb_res.status_code == 200
    assert hb_res.json()["connected"] is True

    # Capabilities should now show agent connected
    cap_res2 = client.get("/api/forge/capabilities")
    caps2 = cap_res2.json()
    assert caps2["engines"]["agent"]["connected"] is True
    assert caps2["engines"]["agent"]["client"] == "claude-code 2.1.0"


def test_token_enforcement(app_and_store, monkeypatch):
    client, store = app_and_store

    monkeypatch.setattr(agent_api_module, "RL_STUDIO_AGENT_TOKEN", "super-secret-token")

    # Unauthorized request without header
    res_unauth = client.get("/api/agent/tasks")
    assert res_unauth.status_code == 401

    # Unauthorized request with wrong header
    res_wrong = client.get("/api/agent/tasks", headers={"X-Agent-Token": "wrong-token"})
    assert res_wrong.status_code == 401

    # Authorized request with correct header
    res_auth = client.get("/api/agent/tasks", headers={"X-Agent-Token": "super-secret-token"})
    assert res_auth.status_code == 200
    assert res_auth.json() == []


def test_wait_long_poll_timeout_and_task_arrival(app_and_store):
    client, store = app_and_store

    forge_id = "forge_wait_test"
    store.create_forge(
        ForgeRecord(
            id=forge_id,
            goal="Balance pole",
            environment_id="CartPole-v1",
            status="drafting",
        )
    )

    # 1. Test timeout when no task arrives
    start = time.time()
    wait_res = client.get(f"/api/agent/forges/{forge_id}/wait?until=task&timeout_s=1")
    duration = time.time() - start
    assert wait_res.status_code == 200
    data = wait_res.json()
    assert data["timeout"] is True
    assert data["has_pending_task"] is False
    assert duration >= 1.0

    # 2. Test when task is created in background while waiting
    def add_task_later():
        time.sleep(0.5)
        task = AgentTask(
            id="task_arrived",
            forge_id=forge_id,
            kind="contract",
            status="pending",
            system_prompt="sys",
            user_prompt="prompt",
            json_schema="{}",
            created_at=utc_now(),
        )
        store.create_agent_task(task)

    thread = threading.Thread(target=add_task_later, daemon=True)
    thread.start()

    wait_res2 = client.get(f"/api/agent/forges/{forge_id}/wait?until=task&timeout_s=3")
    assert wait_res2.status_code == 200
    data2 = wait_res2.json()
    assert data2["timeout"] is False
    assert data2["has_pending_task"] is True
    assert len(data2["tasks"]) >= 1
    assert data2["tasks"][0]["id"] == "task_arrived"
