import os
import tempfile
import zipfile
import io
import pytest
from fastapi.testclient import TestClient

os.environ["FORGE_LLM_PROVIDER"] = "fake"

from app.application import create_app
from database.forge_store import get_forge_store
from database.policy_store import PolicyStore
from forge.models import RewardCandidate, RewardTerm
from app import state


@pytest.fixture
def client():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "forge_test.db")
        policy_db_path = os.path.join(tmpdir, "policy_test.db")
        store = get_forge_store(db_path)
        test_policy_store = PolicyStore(policy_db_path)
        app = create_app()
        # Ensure app and global state use isolated test stores
        app.state.forge_store = store
        app.state.policy_store = test_policy_store
        orig_policy_store = getattr(state, "policy_store", None)
        orig_forge_store = getattr(state, "forge_store", None)
        state.policy_store = test_policy_store
        state.forge_store = store
        yield TestClient(app)
        state.policy_store = orig_policy_store
        state.forge_store = orig_forge_store


def test_capabilities_endpoint(client):
    res = client.get("/api/forge/capabilities")
    assert res.status_code == 200
    data = res.json()
    assert "provider" in data
    assert "supported_envs" in data
    assert "CartPole-v1" in data["supported_envs"]
    assert "presets" in data
    assert data["provider_ready"] is True


def test_draft_and_contract_patch_flow(client):
    import time
    # 1. Draft
    draft_res = client.post("/api/forge/draft", json={
        "goal": "Keep the pole perfectly vertical and avoid track edges.",
        "environment_id": "CartPole-v1",
        "preset": "quick",
    })
    assert draft_res.status_code == 200
    forge = draft_res.json()
    forge_id = forge["id"]
    assert forge["status"] in ("drafting", "awaiting_approval")

    # Wait for async drafting to complete
    for _ in range(50):
        res = client.get(f"/api/forge/{forge_id}")
        if res.json()["status"] == "awaiting_approval":
            forge = res.json()
            break
        time.sleep(0.1)
    assert forge["status"] == "awaiting_approval"
    assert forge["contract"] is not None
    assert len(forge["contract"]["candidates"]) > 0

    # 2. Patch contract
    patch_res = client.patch(f"/api/forge/{forge_id}/contract", json={
        "fitness": {
            "description": "Custom edited fitness",
            "per_step_expression": "1.0",
            "aggregate": "sum",
            "direction": "maximize",
        }
    })
    assert patch_res.status_code == 200
    patched_forge = patch_res.json()
    assert patched_forge["contract"]["fitness"]["description"] == "Custom edited fitness"

    # 3. Get detail
    get_res = client.get(f"/api/forge/{forge_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == forge_id

    # 4. List forges
    list_res = client.get("/api/forge")
    assert list_res.status_code == 200
    assert len(list_res.json()) >= 1


def test_report_and_showcase_endpoints(client):
    # Create a draft first
    draft_res = client.post("/api/forge/draft", json={
        "goal": "Hop forward as fast as possible along track.",
        "environment_id": "Hopper-v5",
        "preset": "quick",
    })
    assert draft_res.status_code == 200
    forge_id = draft_res.json()["id"]

    # Add an evaluated candidate to store so reports are populated
    store = state.forge_store
    cand = RewardCandidate(
        id="c_top",
        forge_id=forge_id,
        generation=0,
        label="Winning Hop Strategy",
        strategy="Hop forward with high energy",
        terms=[RewardTerm(name="forward_vel", expression="info['x_velocity']", weight=2.0, intent="Forward speed")],
        status="evaluated",
        score=850.0,
    )
    store.save_candidate(cand)

    # Report JSON
    json_res = client.get(f"/api/forge/{forge_id}/report.json")
    assert json_res.status_code == 200
    r_data = json_res.json()
    assert r_data["forge_id"] == forge_id
    assert r_data["best_candidate"] is not None

    # Report Markdown
    md_res = client.get(f"/api/forge/{forge_id}/report.md")
    assert md_res.status_code == 200
    assert "# Reward Forge Report" in md_res.text
    assert "Winning Hop Strategy" in md_res.text

    # Showcase zip bundle
    showcase_res = client.get(f"/api/forge/{forge_id}/showcase")
    assert showcase_res.status_code == 200
    assert showcase_res.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(showcase_res.content)) as zf:
        names = zf.namelist()
        assert "report.json" in names
        assert "report.md" in names

    # Promote endpoint
    promote_res = client.post(f"/api/forge/{forge_id}/candidates/c_top/promote")
    assert promote_res.status_code == 200
    p_data = promote_res.json()
    assert p_data["status"] == "promoted"
    assert "policy_id" in p_data


def test_fitness_only_patch_not_blocked_by_unrepaired_draft_candidates(client):
    """Regression (gflow job 99): PATCH {fitness} on Brax-Hopper failed because the drafted candidates used
    Gymnasium obs indices (prev_obs[13], size 11). Fitness-only edits must validate just the fitness; the
    orchestrator repairs candidates at search start."""
    import time
    from forge.validator import validate_fitness_static, validate_candidate_static
    from forge.models import FitnessSpec, RewardCandidateDraft, RewardTerm

    bad = RewardCandidateDraft(label="bad", strategy="gym indices",
                               terms=[RewardTerm(name="x_progress", expression="obs[13] - prev_obs[13]", weight=1.0)])
    assert validate_candidate_static(bad, "Brax-Hopper")  # out of bounds: the pre-fix blocker

    ok = FitnessSpec(description="back", per_step_expression="-info['x_position']", aggregate="final")
    assert validate_fitness_static(ok, "Brax-Hopper") == []
    broken = FitnessSpec(description="bad", per_step_expression="obs[13]", aggregate="final")
    assert any(e.startswith("Fitness:") for e in validate_fitness_static(broken, "Brax-Hopper"))

    res = client.post("/api/forge/draft", json={"goal": "Keep the pole vertical.", "environment_id": "CartPole-v1", "preset": "quick"})
    forge_id = res.json()["id"]
    for _ in range(50):
        f = client.get(f"/api/forge/{forge_id}").json()
        if f["status"] == "awaiting_approval":
            break
        time.sleep(0.1)
    store = state.forge_store
    rec = store.get_forge(forge_id)
    rec.contract.candidates[0].terms[0].expression = "obs[99]"
    store.update_forge(rec)
    fit = {"description": "ok", "per_step_expression": "1.0", "aggregate": "sum", "direction": "maximize"}
    assert client.patch(f"/api/forge/{forge_id}/contract", json={"fitness": fit}).status_code == 200
    bad_fit = {**fit, "per_step_expression": "obs[99]"}
    assert client.patch(f"/api/forge/{forge_id}/contract", json={"fitness": bad_fit}).status_code == 422
