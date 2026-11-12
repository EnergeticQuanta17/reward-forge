import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone, timedelta
import pytest
from fastapi.testclient import TestClient

from app.application import create_app
from database.forge_store import get_forge_store, ForgeStore, utc_now
from forge.agent_bridge import AgentBridgeProvider, AgentTimeout
from forge.models import (
    ForgeRecord,
    GoalContractDraft,
    FitnessSpec,
    RewardCandidateDraft,
    RewardTerm,
    AgentTask,
)
import forge.agent_bridge as agent_bridge_module


@pytest.fixture
def app_and_store():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "forge_bridge_test.db")
        store = get_forge_store(db_path)
        app = create_app()
        app.state.forge_store = store
        client = TestClient(app)
        yield client, store


def _make_valid_contract_dict():
    return {
        "interpretation": "Keep the pole balanced vertically near the track center.",
        "ambiguities": [],
        "fitness": {
            "description": "Pole balance duration",
            "per_step_expression": "1.0",
            "aggregate": "sum",
            "direction": "maximize",
        },
        "candidates": [
            {
                "label": "Center Balancer",
                "strategy": "Stay centered and keep pole upright",
                "base_reward_mode": "replace",
                "terms": [
                    {
                        "name": "pole_angle",
                        "expression": "1.0 - abs(obs[2]) / 0.209",
                        "weight": 1.0,
                        "intent": "Keep upright",
                    }
                ],
            }
        ],
    }


def test_submit_unblocks_structured(app_and_store):
    client, store = app_and_store

    forge_id = "forge_bridge_01"
    store.create_forge(
        ForgeRecord(
            id=forge_id,
            goal="Balance pole",
            environment_id="CartPole-v1",
            status="drafting",
        )
    )

    provider = AgentBridgeProvider(forge_id=forge_id)

    result_box = []
    error_box = []

    def run_structured():
        try:
            res, usage = provider.structured(
                system="You are a reward engineer.",
                messages=[{"role": "user", "content": "Design a reward contract for CartPole."}],
                schema=GoalContractDraft,
                environment_id="CartPole-v1",
            )
            result_box.append((res, usage))
        except Exception as e:
            error_box.append(e)

    thread = threading.Thread(target=run_structured, daemon=True)
    thread.start()

    # Wait for task to be created in DB
    task = None
    for _ in range(50):
        tasks = store.list_agent_tasks(forge_id=forge_id, status="pending")
        if tasks:
            task = tasks[0]
            break
        time.sleep(0.05)

    assert task is not None
    assert task.kind == "contract"

    # Claim the task via API
    claim_res = client.post(f"/api/agent/tasks/{task.id}/claim", json={"claimed_by": "test-agent"})
    assert claim_res.status_code == 200

    # Submit valid result via API
    valid_payload = _make_valid_contract_dict()
    submit_res = client.post(
        f"/api/agent/tasks/{task.id}/submit",
        json={"result": valid_payload, "model": "claude-3-7-sonnet"},
    )
    assert submit_res.status_code == 200
    assert submit_res.json()["ok"] is True

    thread.join(timeout=5.0)
    assert not thread.is_alive(), "Provider thread hung and did not unblock"
    assert not error_box, f"Provider raised error: {error_box}"
    assert len(result_box) == 1

    contract, usage = result_box[0]
    assert isinstance(contract, GoalContractDraft)
    assert contract.fitness.direction == "maximize"
    assert usage.cost_usd is None  # agent runs cost null

    # Verify forge provenance updated
    forge = store.get_forge(forge_id)
    assert forge.llm_provider == "mcp-agent"
    assert "claude-3-7-sonnet" in forge.llm_model
    assert forge.model_self_reported is True


def test_schema_invalid_submit_keeps_claimed(app_and_store):
    client, store = app_and_store
    forge_id = "forge_bridge_02"
    store.create_forge(
        ForgeRecord(
            id=forge_id,
            goal="Balance pole",
            environment_id="CartPole-v1",
            status="drafting",
        )
    )

    task = AgentTask(
        id="task_schema_err",
        forge_id=forge_id,
        kind="contract",
        status="pending",
        system_prompt="sys",
        user_prompt="prompt",
        json_schema=json.dumps(GoalContractDraft.model_json_schema()),
        created_at=utc_now(),
    )
    store.create_agent_task(task)

    # Claim task
    client.post(f"/api/agent/tasks/{task.id}/claim", json={"claimed_by": "test-agent"})

    # Submit missing required 'fitness' field
    invalid_schema_payload = {"candidates": []}
    res = client.post(
        f"/api/agent/tasks/{task.id}/submit",
        json={"result": invalid_schema_payload},
    )
    assert res.status_code == 422
    data = res.json()
    assert "errors" in data
    assert any("JSON schema validation error" in e for e in data["errors"])

    # Task must still be claimed so agent can retry
    t_after = store.get_agent_task(task.id)
    assert t_after.status == "claimed"
    assert t_after.attempts == 1


def test_dsl_invalid_submit_returns_itemized_errors(app_and_store):
    client, store = app_and_store
    forge_id = "forge_bridge_03"
    store.create_forge(
        ForgeRecord(
            id=forge_id,
            goal="Balance pole",
            environment_id="CartPole-v1",
            status="drafting",
        )
    )

    task = AgentTask(
        id="task_dsl_err",
        forge_id=forge_id,
        kind="contract",
        status="pending",
        system_prompt="sys",
        user_prompt="prompt",
        json_schema=json.dumps(GoalContractDraft.model_json_schema()),
        created_at=utc_now(),
    )
    store.create_agent_task(task)
    client.post(f"/api/agent/tasks/{task.id}/claim", json={"claimed_by": "test-agent"})

    # Payload with obs[99] (CartPole only has 4 observations 0..3)
    bad_dsl_payload = _make_valid_contract_dict()
    bad_dsl_payload["candidates"][0]["terms"][0]["expression"] = "1.0 - abs(obs[99])"

    res = client.post(
        f"/api/agent/tasks/{task.id}/submit",
        json={"result": bad_dsl_payload},
    )
    assert res.status_code == 422
    data = res.json()
    assert "errors" in data
    assert any("out of bounds" in e or "obs[99]" in e or "Observation index 99" in e for e in data["errors"])

    # Task remains claimed
    t_after = store.get_agent_task(task.id)
    assert t_after.status == "claimed"


def test_timeout_raises_agent_timeout(app_and_store, monkeypatch):
    _, store = app_and_store
    forge_id = "forge_bridge_04"
    store.create_forge(
        ForgeRecord(
            id=forge_id,
            goal="Balance pole",
            environment_id="CartPole-v1",
            status="drafting",
        )
    )

    # Monkeypatch FORGE_AGENT_TIMEOUT_S to 0.5s for fast test
    monkeypatch.setattr(agent_bridge_module, "FORGE_AGENT_TIMEOUT_S", 0.5)

    provider = AgentBridgeProvider(forge_id=forge_id)

    with pytest.raises(AgentTimeout) as exc_info:
        provider.structured(
            system="sys",
            messages=[{"role": "user", "content": "hi"}],
            schema=GoalContractDraft,
            environment_id="CartPole-v1",
        )

    assert "expired" in str(exc_info.value)

    # Task in DB marked expired
    tasks = store.list_agent_tasks(forge_id=forge_id)
    assert len(tasks) == 1
    assert tasks[0].status == "expired"


def test_cancel_forge_cancels_tasks(app_and_store):
    _, store = app_and_store
    forge_id = "forge_bridge_05"
    store.create_forge(
        ForgeRecord(
            id=forge_id,
            goal="Balance pole",
            environment_id="CartPole-v1",
            status="drafting",
        )
    )

    task = AgentTask(
        id="task_cancel_test",
        forge_id=forge_id,
        kind="contract",
        status="pending",
        system_prompt="sys",
        user_prompt="prompt",
        json_schema="{}",
        created_at=utc_now(),
    )
    store.create_agent_task(task)

    # Cancel the forge
    store.update_forge_status(forge_id, "cancelled")

    # Task should now be cancelled
    t_after = store.get_agent_task(task.id)
    assert t_after.status == "cancelled"


def test_stale_claim_is_requeued(app_and_store):
    _, store = app_and_store
    forge_id = "forge_bridge_06"
    store.create_forge(
        ForgeRecord(
            id=forge_id,
            goal="Balance pole",
            environment_id="CartPole-v1",
            status="drafting",
        )
    )

    # Create task claimed 15 minutes ago
    old_time = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat().replace("+00:00", "Z")
    task = AgentTask(
        id="task_stale_test",
        forge_id=forge_id,
        kind="contract",
        status="claimed",
        system_prompt="sys",
        user_prompt="prompt",
        json_schema="{}",
        created_at=old_time,
        claimed_at=old_time,
        claimed_by="dead-agent",
    )
    store.create_agent_task(task)
    # Manually update status and claimed_at to preserve old time
    with store._lock:
        conn = store._connect()
        try:
            conn.execute(
                "UPDATE agent_tasks SET status = 'claimed', claimed_at = ? WHERE id = ?",
                (old_time, task.id),
            )
            conn.commit()
        finally:
            conn.close()

    # Listing pending tasks runs stale reclaim logic
    pending = store.list_agent_tasks(forge_id=forge_id, status="pending")
    assert len(pending) == 1
    assert pending[0].id == task.id
    assert pending[0].status == "pending"
    assert pending[0].claimed_by is None
