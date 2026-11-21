"""Validation re-tests the top two search candidates and keeps the better one on fresh seeds."""
from types import SimpleNamespace

from forge.orchestrator import choose_validated_winner, pick_finalists


def _c(cid, score, high=False):
    flags = [SimpleNamespace(severity="high")] if high else []
    return SimpleNamespace(id=cid, score=score, flags=flags)


def test_pick_finalists_skips_flagged_runner_up():
    ranked = [_c("a", 0.9), _c("b", 0.8, high=True), _c("c", 0.7)]
    assert [c.id for c in pick_finalists(ranked)] == ["a", "c"]


def test_pick_finalists_single_candidate():
    assert [c.id for c in pick_finalists([_c("a", 1.0)])] == ["a"]


def test_choose_validated_winner_prefers_validation_mean():
    a, b = _c("a", 0.9), _c("b", 0.6)
    chosen, _ = choose_validated_winner([(a, {"estimate": 0.2}), (b, {"estimate": 0.5})], "maximize")
    assert chosen.id == "b"
    chosen, _ = choose_validated_winner([(a, {"estimate": 0.2}), (b, {"estimate": 0.5})], "minimize")
    assert chosen.id == "a"


def test_choose_validated_winner_ignores_missing_estimate():
    a, b = _c("a", 0.9), _c("b", 0.6)
    chosen, _ = choose_validated_winner([(a, {"estimate": 0.2}), (b, {"estimate": None})], "maximize")
    assert chosen.id == "a"
