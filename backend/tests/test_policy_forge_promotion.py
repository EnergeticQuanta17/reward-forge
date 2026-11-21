"""Reward Forge promotion must produce a policy record the policy API and UI can consume.

Regression for forge-promoted policies crashing /policies/<id> because the record had no
``model``/``known_limitations`` and the policy endpoints assumed every revision had them.
All numbers below are test fixtures.
"""
import hashlib
import io
import json
import os
import tempfile
import zipfile

import pytest
from fastapi.testclient import TestClient

import training.run_artifacts as run_artifacts_module
from app import state
from app.application import create_app
from database.forge_store import get_forge_store
from database.policy_store import PolicyStore
from forge.models import RewardCandidate, RewardTerm
from training.run_artifacts import RunArtifacts


@pytest.fixture
def client(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr(run_artifacts_module, "RUN_SAVE_PATH", os.path.join(tmpdir, "runs"))
        store = get_forge_store(os.path.join(tmpdir, "forge.db"))
        policies = PolicyStore(os.path.join(tmpdir, "policies.db"))
        app = create_app()
        app.state.forge_store = store
        app.state.policy_store = policies
        monkeypatch.setattr(state, "policy_store", policies, raising=False)
        monkeypatch.setattr(state, "forge_store", store, raising=False)
        yield TestClient(app)


def _draft(client):
    response = client.post("/api/forge/draft", json={
        "goal": "Hop forward as fast as possible along track.",
        "environment_id": "Hopper-v5",
        "preset": "quick",
    })
    assert response.status_code == 200
    return response.json()["id"]


def _candidate(forge_id, cid, *, digest=None, session_ids=()):
    evaluation = {"seeds": [42, 43], "episodes": [{"seed": 42}, {"seed": 43}]}
    if digest:
        evaluation["checkpoint_sha256"] = digest
    return RewardCandidate(
        id=cid, forge_id=forge_id, generation=0, label="Fixture hop", strategy="fixture",
        terms=[RewardTerm(name="forward_vel", expression="info['x_velocity']", weight=1.0, intent="fixture")],
        status="evaluated", score=1.5, evaluation=evaluation, session_ids=list(session_ids),
    )


def _save_run(session_id, run_id, payload=b"fixture-model-bytes"):
    def save_model(path):
        with open(path, "wb") as handle:
            handle.write(payload)
    RunArtifacts().save(session_id, run_id, save_model, {"environment_id": "Hopper-v5"}, {})
    return hashlib.sha256(payload).hexdigest()


def test_forge_promotion_without_checkpoint_is_consumable(client):
    forge_id = _draft(client)
    state.forge_store.save_candidate(_candidate(forge_id, "c_nockpt"))

    promoted = client.post(f"/api/forge/{forge_id}/candidates/c_nockpt/promote")
    assert promoted.status_code == 200
    policy_id = promoted.json()["policy_id"]

    policy = client.get(f"/api/policies/{policy_id}").json()
    revision = policy["latest_revision"]
    assert "model" not in revision  # never invent a package format we cannot vouch for
    assert revision["source"]["checkpoint_digest"] is None
    assert "checkpoint_path" not in revision["source"]
    assert revision["seed_set"] == [42, 43]
    assert any("No checkpoint file" in item for item in revision["known_limitations"])

    listing = client.get("/api/policies").json()
    assert [item["id"] for item in listing["policies"]] == [policy_id]

    evaluation = client.post(f"/api/policies/{policy_id}/evaluations", json={"seeds": [0], "threshold": 1.0, "max_steps": 10})
    assert evaluation.status_code == 409
    assert "no recorded checkpoint" in evaluation.json()["detail"]

    bundle = client.get(f"/api/policies/{policy_id}/bundle")
    assert bundle.status_code == 200
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["model_included"] is False
        assert manifest["model"] is None
        assert "Native format: not recorded" in archive.read("README.md").decode()


def test_forge_promotion_binds_matching_run_checkpoint(client):
    forge_id = _draft(client)
    digest = _save_run("sess-fixture", "run-fixture")
    state.forge_store.save_candidate(_candidate(forge_id, "c_ckpt", digest=digest, session_ids=["sess-fixture"]))
    # A candidate whose recorded digest does not match the file on disk must not be bound.
    state.forge_store.save_candidate(_candidate(forge_id, "c_stale", digest="0" * 64, session_ids=["sess-fixture"]))

    policy_id = client.post(f"/api/forge/{forge_id}/candidates/c_ckpt/promote").json()["policy_id"]
    revision = client.get(f"/api/policies/{policy_id}").json()["latest_revision"]
    assert revision["source"]["checkpoint_digest"] == digest
    assert revision["source"]["run_artifact"] == {"session_id": "sess-fixture", "run_id": "run-fixture"}
    assert revision["model"]["format"] == "stable-baselines3-zip"

    bundle = client.get(f"/api/policies/{policy_id}/bundle")
    assert bundle.status_code == 200
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["model_included"] is True
        assert archive.read(manifest["model_path"]) == b"fixture-model-bytes"

    stale_id = client.post(f"/api/forge/{forge_id}/candidates/c_stale/promote").json()["policy_id"]
    stale = client.get(f"/api/policies/{stale_id}").json()["latest_revision"]
    assert "model" not in stale and stale["source"]["checkpoint_digest"] is None


def test_forge_promoted_policy_previews_candidate_rollout(client, monkeypatch, tmp_path):
    import app.api.policies as policies_api

    monkeypatch.setattr(policies_api, "VIDEO_SAVE_PATH", str(tmp_path))
    (tmp_path / "forge-eval-fixture.mp4").write_bytes(b"fixture")
    (tmp_path / "forge-eval-fixture-frame-0.jpg").write_bytes(b"fixture")
    forge_id = _draft(client)
    cand = _candidate(forge_id, "c_media")
    cand.evaluation.update({
        "video_url": "/videos/forge-eval-fixture.mp4",
        "keyframe_urls": ["/videos/forge-eval-fixture-frame-0.jpg"],
        "env_return_mean": 12.5,
    })
    state.forge_store.save_candidate(cand)
    client.post(f"/api/forge/{forge_id}/candidates/c_media/promote")

    preview = client.get("/api/policies").json()["policies"][0]["latest_revision"]["preview"]
    assert preview["replay_url"] == "/videos/forge-eval-fixture.mp4"
    assert preview["thumbnail_url"] == "/videos/forge-eval-fixture-frame-0.jpg"
    assert preview["evaluation"]["gate_decision"] == "inconclusive"
