import os
import tempfile

from database.forge_store import ForgeStore
from forge.models import FitnessSpec, HackingFlag, RewardCandidate, RewardTerm
from forge.orchestrator import best_meets_threshold
from forge.report import winner_caveats


def _cand(cid, score, flags=()):
    return RewardCandidate(
        id=cid, forge_id="f", label=cid, strategy="s",
        terms=[RewardTerm(name="t_1", expression="1.0", weight=1.0)],
        status="evaluated", score=score,
        flags=[HackingFlag(code=c, severity=sev, evidence="x") for c, sev in flags],
    )


def _fit(direction="maximize", threshold=100.0):
    return FitnessSpec(description="d", per_step_expression="1.0", aggregate="mean",
                       direction=direction, success_threshold=threshold)


def test_threshold_met_maximize_and_minimize():
    assert best_meets_threshold([_cand("a", 50), _cand("b", 120)], _fit())
    assert not best_meets_threshold([_cand("a", 50)], _fit())
    assert best_meets_threshold([_cand("a", 5)], _fit("minimize", 10.0))
    assert not best_meets_threshold([_cand("a", 50)], _fit("minimize", 10.0))


def test_threshold_ignores_high_flagged_and_missing_threshold():
    assert not best_meets_threshold([_cand("a", 500, [("hacking", "high")])], _fit())
    assert best_meets_threshold([_cand("a", 500, [("x", "warn")])], _fit())
    assert not best_meets_threshold([_cand("a", 500)], _fit(threshold=None))


def test_winner_caveats_flagged_and_below_random():
    flagged = _cand("a", 10, [("vlm_misaligned", "high")])
    notes = winner_caveats(flagged, "maximize", 20.0)
    assert any("flagged" in n and "vlm_misaligned" in n for n in notes)
    assert any("not better than random" in n for n in notes)
    assert winner_caveats(_cand("b", 30), "maximize", 20.0) == []
    assert winner_caveats(_cand("b", 30), "minimize", 20.0) != []


def test_heartbeat_prefers_named_client_over_unknown():
    with tempfile.TemporaryDirectory() as d:
        store = ForgeStore(os.path.join(d, "forge.db"))
        store.record_agent_heartbeat("claude-code", "2.1")
        store.record_agent_heartbeat("unknown-mcp-client", "")
        assert store.get_agent_heartbeat()["client_name"] == "claude-code"
