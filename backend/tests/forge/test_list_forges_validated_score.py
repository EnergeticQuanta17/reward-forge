"""Run-list cards expose the validated (multi-seed) score, not just the search score.

Fixture data only — these numbers are synthetic and never shown to users.
"""
from database.forge_store import ForgeStore
from forge.models import ForgeRecord


def _store(tmp_path):
    return ForgeStore(db_path=str(tmp_path / "forge.db"))


def test_list_includes_validated_score_when_validation_exists(tmp_path):
    store = _store(tmp_path)
    store.create_forge(ForgeRecord(id="forge_fixture_v", goal="fixture", environment_id="CartPole-v1", status="completed", engine="fake"))
    store.save_validation(
        "forge_fixture_v",
        baseline={"estimate": 1.0, "per_training_seed": [1, 1, 1]},
        treatment={"estimate": 2.5, "per_training_seed": [2, 3, 2.5]},
        comparison={"paired_training_seeds": 3, "claim_ready": False},
    )
    (item,) = store.list_forges()
    assert item["validated_score"] == 2.5
    assert item["baseline_score"] == 1.0
    assert item["validation_seeds"] == 3
    assert item["claim_ready"] is False
    assert "treatment_json" not in item


def test_list_validated_fields_are_none_without_validation(tmp_path):
    store = _store(tmp_path)
    store.create_forge(ForgeRecord(id="forge_fixture_nv", goal="fixture", environment_id="CartPole-v1", engine="fake"))
    (item,) = store.list_forges()
    assert item["validated_score"] is None
    assert item["validation_seeds"] is None
    assert item["claim_ready"] is None
