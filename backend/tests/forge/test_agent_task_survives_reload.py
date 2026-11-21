"""Agent tasks must survive a server reload: waiters are released, rows stay open and are re-adopted."""
import threading
import time

import pytest

from database.forge_store import get_forge_store
from forge import agent_bridge
from forge.agent_bridge import AgentBridgeProvider, AgentWaitAborted
from forge.models import ForgeRecord, ReflectionDraft, RewardCandidateDraft, RewardTerm


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = get_forge_store(str(tmp_path / "forge_reload.db"))
    from app import state
    monkeypatch.setattr(state, "forge_store", s, raising=False)
    monkeypatch.setattr(agent_bridge, "broadcast_agent_event", lambda *a, **k: None)
    agent_bridge._shutdown.clear()
    yield s
    agent_bridge._shutdown.clear()


def _call(provider, out):
    try:
        out["result"] = provider.structured(
            system="sys", messages=[{"role": "user", "content": "reflect on gen 0"}], schema=ReflectionDraft
        )
    except Exception as e:  # noqa: BLE001
        out["error"] = e


def _wait_for_open_task(store, forge_id):
    for _ in range(100):
        tasks = [t for t in store.list_agent_tasks(forge_id=forge_id) if t.status in ("pending", "claimed")]
        if tasks:
            return tasks
        time.sleep(0.02)
    raise AssertionError("no open task")


def test_abort_releases_waiter_but_keeps_task_open_and_readopts(store):
    store.create_forge(ForgeRecord(id="forge_reload", goal="goal text here", environment_id="CartPole-v1", status="running"))
    provider = AgentBridgeProvider(forge_id="forge_reload")

    first: dict = {}
    t1 = threading.Thread(target=_call, args=(provider, first), daemon=True)
    t1.start()
    task = _wait_for_open_task(store, "forge_reload")[0]
    store.claim_agent_task(task.id, "claude-code")

    agent_bridge.abort_all_waiters()  # simulated hot reload
    t1.join(timeout=5)
    assert not t1.is_alive()
    assert isinstance(first.get("error"), AgentWaitAborted)
    assert store.get_agent_task(task.id).status == "claimed"  # agent can still submit

    agent_bridge._shutdown.clear()  # "new process"
    second: dict = {}
    t2 = threading.Thread(target=_call, args=(provider, second), daemon=True)
    t2.start()
    time.sleep(0.2)
    open_tasks = _wait_for_open_task(store, "forge_reload")
    assert [t.id for t in open_tasks] == [task.id]  # re-adopted, not duplicated

    payload = ReflectionDraft(
        analysis="ok",
        next_candidates=[RewardCandidateDraft(label="A", strategy="s", terms=[RewardTerm(name="term_a", expression="1.0", weight=1.0)])],
    ).model_dump_json()
    store.complete_agent_task(task.id, payload)
    agent_bridge.notify_task_completed(task.id)
    t2.join(timeout=5)
    assert "error" not in second, second.get("error")
    assert second["result"][0].analysis == "ok"
