"""Milestone funnel, exploit checks, tie-break ranking, plateau stop and the multi-seed average (pure Python)."""
import json
from pathlib import Path

import pytest

from forge.diagnostics import compute_diagnostics, rank_candidates
from forge.domain_randomization import select_survivors
from forge.feedback import build_generation_feedback, funnel_line
from forge.designer import funnel_section
from forge.models import FitnessSpec, RewardCandidate, RewardCandidateDraft, RewardTerm
from forge.orchestrator import pick_finalists, search_stop_candidate
from forge.search_control import average_evals, generation_best, plateau_reached, resolve_plateau, resolve_search_seeds
from gpu_worker.funnel import FUNNEL_WEIGHT, exploit_stats, funnel_stats, milestone_terms

PEG_JSON = Path(__file__).resolve().parents[2] / "scripts" / "forge_goals" / "aloha-peg-insertion.fitness.json"
MS = [{"name": n, "description": n, "expression": "1.0"} for n in ("a", "b", "c", "d")]


def _sums(**cols):
    return {f"ms_{k}": [x * FUNNEL_WEIGHT for x in v] for k, v in cols.items()}


def test_funnel_depth_counts_only_leading_consecutive_milestones():
    # ep0: a,b reached (depth 2); ep1: a and c but not b (depth 1); ep2: nothing; ep3: all four
    ts = _sums(a=[5, 3, 0, 9], b=[2, 0, 0, 4], c=[0, 7, 0, 1], d=[0, 0, 0, 1])
    out = funnel_stats(ts, MS, horizon=10, n_episodes=4)
    assert out["funnel_depth_mean"] == pytest.approx((2 + 1 + 0 + 4) / 4 / 4)
    rates = {m["name"]: m["reached_rate"] for m in out["milestones"]}
    assert rates == {"a": 0.75, "b": 0.5, "c": 0.5, "d": 0.25}     # reached_rate ignores order
    assert {m["name"]: m["time_fraction"] for m in out["milestones"]}["a"] == pytest.approx(17 / 10 / 4, abs=1e-4)


def test_funnel_without_milestones_and_exploit_rates():
    assert funnel_stats({}, [], 10, 4) == {"milestones": [], "funnel_depth_mean": None}
    chk = [{"name": "x", "description": "d"}]
    ts = {"xc_x": [0.0, FUNNEL_WEIGHT, 3 * FUNNEL_WEIGHT, 0.0]}
    assert exploit_stats(ts, chk, 4) == [{"name": "x", "description": "d", "rate": 0.5}]
    names = [t["name"] for t in milestone_terms(MS[:1], [{"name": "x", "expression": "0.0"}])]
    assert names == ["ms_a", "xc_x"]


def _fit(checks=None, ms=None):
    return FitnessSpec(description="d", per_step_expression="x", aggregate="final", success_threshold=0.5,
                       milestones=ms, exploit_checks=checks)


def _cand(cid, score, funnel=None, progress=None, flags=()):
    ev = {k: v for k, v in (("funnel_depth_mean", funnel), ("progress_mean", progress)) if v is not None}
    return RewardCandidate(id=cid, forge_id="f", label=cid, strategy="s", status="evaluated", score=score,
                           terms=[RewardTerm(name="tt", expression="1.0", weight=1.0)], evaluation=ev, flags=list(flags))


def test_exploit_check_above_max_rate_is_a_high_flag_and_excludes_finalist():
    fit = _fit(checks=[{"name": "table_insertion", "description": "pushed in on the table", "expression": "1.0",
                        "max_rate": 0.2}])
    draft = RewardCandidateDraft(label="l", strategy="s", terms=[RewardTerm(name="tt", expression="1.0", weight=1.0)])

    def run(rate):
        ev = {"episodes": [{"fitness": 0.0, "length": 10}], "exploit_checks": [{"name": "table_insertion", "rate": rate}]}
        return compute_diagnostics(ev, draft, fit, max_steps=10)[1]

    assert [f for f in run(0.2) if f.code == "exploit_check"] == []          # at the limit: allowed
    flags = [f for f in run(0.3) if f.code == "exploit_check"]
    assert len(flags) == 1 and flags[0].severity == "high"
    assert "table_insertion" in flags[0].evidence and "pushed in on the table" in flags[0].evidence
    cheater = _cand("cheater", 0.9, flags=flags)
    honest1, honest2 = _cand("h1", 0.5), _cand("h2", 0.4)
    ranked = rank_candidates([cheater, honest1, honest2])
    assert [c.id for c in ranked] == ["h1", "h2", "cheater"]
    assert [c.id for c in pick_finalists(ranked, 3)] == ["h1", "h2"]      # the flagged top scorer is never a finalist
    assert [c.id for c in pick_finalists(rank_candidates([cheater, honest1]), 2)] == ["h1"]


def test_halving_tiebreak_fitness_then_funnel_then_progress_then_id():
    scores = {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0}
    funnel = {"a": 0.25, "b": 0.5, "c": 0.5, "d": 0.0}
    progress = {"a": 0.9, "b": 0.1, "c": 0.3, "d": 0.99}
    kept, dropped = select_survivors(scores, "maximize", progress, funnel)
    assert kept == ["c", "b"] and dropped == ["a", "d"]            # funnel beats progress; progress beats id
    kept, _ = select_survivors({"a": 0.0, "b": 0.0, "z": 0.1}, "maximize", None, {"a": 1.0})
    assert kept == ["z", "a"]                                       # fitness first
    kept, _ = select_survivors({"b": 0.0, "a": 0.0}, "maximize")
    assert kept == ["a"]                                            # id last
    kept, _ = select_survivors({"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.5}, "minimize", None, {"b": 0.1, "c": 0.3})
    assert kept == ["c", "b"]


def test_ranking_and_best_use_funnel_when_all_fitness_is_zero():
    cs = [_cand("a", 0.0, 0.25, 0.9), _cand("b", 0.0, 0.75, 0.1), _cand("c", 0.0, 0.75, 0.5), _cand("d", 0.0)]
    assert [c.id for c in rank_candidates(cs)] == ["c", "b", "a", "d"]
    assert generation_best(cs) == (0.0, 0.75)
    fit = _fit()
    assert fit.direction == "maximize"
    import os
    os.environ["FORGE_STOP_SCORE"] = "0.0"
    try:
        assert search_stop_candidate(cs).id == "c"                  # same ordering as the ranking
    finally:
        del os.environ["FORGE_STOP_SCORE"]


def test_plateau_stop():
    h = [(0.0, 0.25), (0.0, 0.5), (0.0, 0.5), (0.0, 0.5)]
    assert not plateau_reached(h, None) and not plateau_reached(h, 0)
    assert plateau_reached(h, 2)                                    # gens 2,3 did not improve on gen 1
    assert not plateau_reached(h, 3)
    assert not plateau_reached([(0.0, 0.25), (0.0, 0.5), (0.0, 0.75)], 1)   # funnel keeps rising: tied fitness
    assert plateau_reached([(0.5, 0.0), (0.505, 0.0), (0.509, 0.0)], 2)     # +0.01 or less is not an improvement
    assert not plateau_reached([(0.5, 0.0), (0.52, 0.0), (0.54, 0.0)], 1)
    assert not plateau_reached([(0.5, 0.0), (0.4, 0.0)], 2)                 # fewer generations than patience
    assert plateau_reached([(0.5, 0.5), (0.5, 0.25), (0.4, 0.9)], 2)        # lower fitness never counts, even deeper


def test_resolve_settings_env_and_preset(monkeypatch):
    for k in ("FORGE_SEARCH_SEEDS", "FORGE_PLATEAU_PATIENCE", "FORGE_PLATEAU_MIN_DELTA"):
        monkeypatch.delenv(k, raising=False)
    assert resolve_search_seeds({}) == 1 and resolve_search_seeds({"search_seeds": 3}) == 3
    assert resolve_plateau({}) == (None, 0.01)
    monkeypatch.setenv("FORGE_SEARCH_SEEDS", "2")
    monkeypatch.setenv("FORGE_PLATEAU_PATIENCE", "2")
    monkeypatch.setenv("FORGE_PLATEAU_MIN_DELTA", "0.05")
    assert resolve_search_seeds({"search_seeds": 3}) == 2 and resolve_plateau({}) == (2, 0.05)


def test_average_evals_means_and_single_seed_identity():
    f = lambda e: e.get("fit")  # noqa: E731
    e1 = {"fit": 0.2, "funnel_depth_mean": 0.5, "progress_mean": 0.1,
          "milestones": [{"name": "a", "description": "d", "reached_rate": 1.0, "time_fraction": 0.2}],
          "exploit_checks": [{"name": "x", "description": "d", "rate": 0.4}]}
    e2 = {"fit": 0.0, "funnel_depth_mean": 0.25, "progress_mean": 0.3,
          "milestones": [{"name": "a", "description": "d", "reached_rate": 0.5, "time_fraction": 0.0}],
          "exploit_checks": [{"name": "x", "description": "d", "rate": 0.0}]}
    one = average_evals([e1], f)
    assert one["fitness"] == 0.2 and one["milestones"] == e1["milestones"] and one["exploit_checks"] == e1["exploit_checks"]
    two = average_evals([e1, e2], f)
    assert two["fitness"] == pytest.approx(0.1) and two["funnel_depth_mean"] == pytest.approx(0.375)
    assert two["milestones"][0]["reached_rate"] == 0.75 and two["exploit_checks"][0]["rate"] == 0.2


def test_feedback_and_designer_prompt_show_the_funnel():
    spec = json.loads(PEG_JSON.read_text())
    fit = FitnessSpec(**spec)
    ev = {"episodes": [{}] * 10, "funnel_depth_mean": 0.3,
          "milestones": [{"name": m["name"], "description": m["description"], "reached_rate": r, "time_fraction": 0.1}
                         for m, r in zip(spec["milestones"], (1.0, 0.6, 0.1, 0.0))],
          "exploit_checks": [{"name": "thrown", "description": "d", "rate": 0.1}]}
    assert funnel_line(ev).startswith("  steps reached: reached 10/10, lifted 6/10, lined_up 1/10, inserted 0/10")
    assert "thrown 10%" in funnel_line(ev)
    c = _cand("a", 0.0, 0.3)
    c.evaluation = ev
    text = build_generation_feedback([c], fit)
    assert "steps reached: reached 10/10" in text and "Funnel this generation" in text
    sec = funnel_section(fit)
    assert "1. `reached`" in sec and "4. `inserted`" in sec and "staged" in sec and "table_insertion" in sec
    assert funnel_section(_fit()) == ""


def test_peg_fitness_json_parses():
    fit = FitnessSpec(**json.loads(PEG_JSON.read_text()))
    assert [m.name for m in fit.milestones] == ["reached", "lifted", "lined_up", "inserted"]
    assert [x.name for x in fit.exploit_checks] == ["table_insertion", "thrown"]
    assert all(x.max_rate == 0.2 for x in fit.exploit_checks)


def test_milestone_models_reject_bad_input():
    base = dict(description="d", per_step_expression="x", aggregate="final")
    with pytest.raises(ValueError):
        FitnessSpec(**base, milestones=[{"name": "Bad Name", "description": "d", "expression": "1.0"}])
    with pytest.raises(ValueError):
        FitnessSpec(**base, milestones=[{"name": f"m{i}", "description": "d", "expression": "1.0"} for i in range(9)])
    with pytest.raises(ValueError):
        FitnessSpec(**base, milestones=[{"name": "aa", "description": "d", "expression": "1.0"}] * 2)
    with pytest.raises(ValueError):
        FitnessSpec(**base, exploit_checks=[{"name": "aa", "description": "d", "expression": "1.0", "max_rate": 1.5}])


def test_validator_accepts_peg_fitness_and_rejects_bad_milestone():
    from forge.validator import validate_fitness_static
    env = "Playground-AlohaSinglePegInsertion"
    fit = FitnessSpec(**json.loads(PEG_JSON.read_text()))
    try:
        errs = validate_fitness_static(fit, env)
    except Exception as e:  # noqa: BLE001  env model / schema unavailable on this machine
        pytest.skip(f"state schema unavailable: {e}")
    if errs and "no named state" in errs[0]:
        pytest.skip(f"state schema unavailable: {errs[:1]}")
    assert errs == []
    bad = fit.model_copy(update={"milestones": [fit.milestones[0].model_copy(update={"expression": 'state["nope_xyz"] > 1'})]})
    assert any(e.startswith("Milestone 'reached'") for e in validate_fitness_static(bad, env))


def test_draft_with_fixed_fitness_tells_the_designer_and_keeps_the_spec_exactly():
    from forge.designer import draft_contract
    from forge.llm import FakeProvider

    class Spy(FakeProvider):
        prompts = []

        def structured(self, *, system, messages, **kw):
            self.prompts.append(messages[0]["content"])
            return super().structured(system=system, messages=messages, **kw)

    fit = FitnessSpec(**json.loads(PEG_JSON.read_text()))
    spy = Spy()
    contract, _ = draft_contract("Insert the peg into the socket in mid-air", "CartPole-v1", 3, provider=spy, fitness=fit)
    assert contract.fitness == fit and contract.fitness is not fit          # the LLM's own proposal is overwritten
    prompt = spy.prompts[0]
    assert fit.per_step_expression in prompt and "lined_up" in prompt and "table_insertion" in prompt
    assert "steps of the task" in prompt.lower()
    no_fit, _ = draft_contract("Balance the pole upright", "CartPole-v1", 3, provider=Spy())
    assert no_fit.fitness.per_step_expression != fit.per_step_expression


def test_draft_api_validates_and_stores_the_fixed_fitness(monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import forge as api
    from forge.models import DraftForgeRequest
    assert DraftForgeRequest(goal="g" * 12, environment_id="x", fitness=json.loads(PEG_JSON.read_text())).fitness.milestones
    monkeypatch.setattr(api, "_run_draft_in_thread", lambda *a, **k: None)   # drafting itself is covered above
    from main import create_app
    client = TestClient(create_app())
    env = next(e for e in api.FORGE_SUPPORTED_ENVS if e.startswith("Playground-"))
    bad = {**json.loads(PEG_JSON.read_text()), "per_step_expression": 'state["nope_xyz"] > 1'}
    r = client.post("/api/forge/draft", json={"goal": "Insert the peg in mid-air", "environment_id": env, "engine": "fake", "fitness": bad})
    assert r.status_code == 422 and any("Fitness" in str(x) for x in r.json()["detail"])
