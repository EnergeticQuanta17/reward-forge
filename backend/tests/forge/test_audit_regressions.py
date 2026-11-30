"""Regression tests for bugs found in the Playwright UX audit (.claude/plans/ux-e2e-audit.md)."""
import os
import time

import pytest
from fastapi.testclient import TestClient

os.environ["FORGE_LLM_PROVIDER"] = "fake"

from app.application import create_app
from database.forge_store import get_forge_store
from forge.models import ForgeRecord
from forge.report import build_report_data, generate_markdown_report


@pytest.fixture
def client(tmp_path):
    get_forge_store(str(tmp_path / "forge_audit.db"))
    app = create_app()
    with TestClient(app) as c:  # context manager runs startup (sets state.main_loop)
        yield c


def _draft(client, env="CartPole-v1"):
    res = client.post(
        "/api/forge/draft",
        json={"goal": "Keep the pole balanced near the center of the track.", "environment_id": env, "preset": "quick", "engine": "fake"},
    )
    assert res.status_code == 200, res.text
    forge_id = res.json()["id"]
    for _ in range(100):
        forge = client.get(f"/api/forge/{forge_id}").json()
        if forge["status"] == "awaiting_approval":
            return forge
        time.sleep(0.05)
    raise AssertionError("draft did not finish")


def test_b01_forge_events_reach_websocket_clients(client):
    """B01: forge events broadcast from a worker thread must arrive on /ws."""
    with client.websocket_connect("/ws") as ws:
        from app.api.forge import _broadcast_forge

        _broadcast_forge("forge_updated", {"id": "forge_ws_probe", "status": "running"})
        msg = ws.receive_json()
        assert msg["type"] == "forge_updated"
        assert msg["data"]["id"] == "forge_ws_probe"


def test_b09_start_requires_awaiting_approval(client, monkeypatch):
    """B09: /start returns 409 for forges that are not awaiting approval."""
    store = get_forge_store()
    store.create_forge(ForgeRecord(id="forge_done_b09", goal="already finished forge", environment_id="CartPole-v1", status="completed"))
    res = client.post("/api/forge/forge_done_b09/start")
    assert res.status_code == 409


def test_b13_b14_b16_patch_validates_and_estimates_baseline(client):
    forge = _draft(client)
    # B16: a real random-policy fitness estimate is computed at draft time.
    assert isinstance(forge["settings"].get("random_baseline_fitness"), float)

    cands = forge["contract"]["candidates"]
    # B13: intent is optional.
    cands[0]["terms"].append({"name": "extra_term", "expression": "1.0", "weight": 0.5})
    ok = client.patch(f"/api/forge/{forge['id']}/contract", json={"candidates": cands})
    assert ok.status_code == 200, ok.text

    # B14: out-of-range observation index is rejected at save time with an itemized error.
    cands[1]["terms"][0]["expression"] = "obs[99]"
    bad = client.patch(f"/api/forge/{forge['id']}/contract", json={"candidates": cands})
    assert bad.status_code == 422
    detail = bad.json()["detail"]
    assert isinstance(detail, list) and detail[0]["loc"] == ["candidates", 1]


def test_b06_markdown_report_never_claims_validation_for_null_result():
    forge = ForgeRecord(
        id="forge_null_result",
        goal="Keep the pole balanced near the center.",
        environment_id="CartPole-v1",
        status="completed",
        engine="fake",
        llm_provider="fake",
        llm_model="fake-fixture",
        validation={
            "baseline": {"estimate": 500.0, "confidence_interval": {"lower": 500.0, "upper": 500.0}, "independent_training_runs": 3},
            "treatment": {"estimate": 500.0, "confidence_interval": {"lower": 500.0, "upper": 500.0}, "independent_training_runs": 3},
            "comparison": {
                "comparable": True,
                "estimate": 0.0,
                "confidence_interval": {"lower": 0.0, "upper": 0.0},
                "paired_training_seeds": 3,
                "claim_ready": False,
            },
        },
    )
    md = generate_markdown_report(build_report_data(forge))
    assert "validated across multiple" not in md
    assert "N/A" not in md.split("## 3.")[1].split("## 4.")[0]
    assert "reference only" in md.lower() and "beat the default" not in md.lower()
    assert "500.00" in md
    assert "Caveat" in md  # both arms at the ceiling
    assert "offline fixture" in md


def test_b07_fixture_promotion_is_exploratory(client):
    from app.api.forge import _verification_status

    forge = ForgeRecord(id="f", goal="goal text here", environment_id="CartPole-v1", status="completed", engine="fake", llm_model="fake-fixture")
    assert _verification_status(forge) == "exploratory"
    forge = ForgeRecord(
        id="f2", goal="goal text here", environment_id="CartPole-v1", status="completed", engine="anthropic", llm_provider="anthropic",
        validation={"comparison": {"claim_ready": True, "confidence_interval": {"lower": 5.0, "upper": 9.0}}},
    )
    assert _verification_status(forge) == "verified"
