"""Eureka-style generation feedback, judge-flags-everything ranking, presets, env facts, validation storage."""
import json

from database.forge_store import ForgeStore
from forge.config import PRESETS, preset_config
from forge.diagnostics import judge_uninformative, rank_candidates
from forge.env_facts import episode_facts, termination_note
from forge.feedback import build_generation_feedback
from forge.models import Diagnostics, FitnessSpec, ForgeRecord, HackingFlag, JudgeVerdict, RewardCandidate, RewardTerm
from forge.orchestrator import best_meets_threshold, pick_finalists
from forge.prompts import render_system_prompt


def _cand(cid, score, flags=(), judge=True, long_expr=False):
    expr = "clip(state['up_z'], 0, 1)" + (" + 0" * 400 if long_expr else "")
    return RewardCandidate(
        id=cid, forge_id="f", label=f"L{cid}", strategy="strategy text", status="evaluated", score=score,
        terms=[RewardTerm(name="upright", expression=expr[:400], weight=2.0),
               RewardTerm(name="speed", expression="-state['base_lin_vel'][0]", weight=5.0)],
        evaluation={"horizon": 1000, "episodes": [{"term_sums": {"upright": 90.0, "speed": 10.0}, "fitness": score},
                                                  {"term_sums": {"upright": 110.0, "speed": 20.0}, "fitness": score}]},
        diagnostics=Diagnostics(fitness_mean=score, fitness_std=0.1, episode_length_mean=45.0, termination_rate=1.0),
        flags=[HackingFlag(code=c, severity="high", evidence="e " * 50) for c in flags],
        judge=JudgeVerdict(alignment=2, behavior_summary="collapses " * 30, matches_goal=False, concerns=["falls"]) if judge else None)


FIT = FitnessSpec(description="d", per_step_expression="x", aggregate="mean")


def test_feedback_contains_terms_contributions_episode_stats_and_judge():
    text = build_generation_feedback([_cand("a", 0.5, ["vlm_misaligned"])], FIT, horizon=1000)
    assert "upright: 2 * clip(state['up_z'], 0, 1)" in text          # expression + weight
    assert "upright=+100" in text and "(87%)" in text                 # mean per-term contribution and share
    assert "episode_len=45/1000" in text and "termination_rate=1.00" in text
    assert "judge: alignment=2/10" in text and "vlm_misaligned" in text


def test_feedback_respects_budget():
    cands = [_cand(str(i), 0.1 * i, ["vlm_misaligned"], long_expr=True) for i in range(8)]
    text = build_generation_feedback(cands, FIT, budget_chars=3000)
    assert len(text) <= 3000 + 400  # budget plus the trailing notes block


def test_judge_flagging_everything_is_uninformative_and_ranking_uses_fitness():
    cands = [_cand("a", 0.1, ["vlm_misaligned"]), _cand("b", 0.9, ["vlm_misaligned"]), _cand("c", 0.5, ["vlm_misaligned"])]
    assert judge_uninformative(cands)
    assert [c.id for c in rank_candidates(cands)] == ["b", "c", "a"]
    assert len(pick_finalists(rank_candidates(cands))) == 2          # runner-up is not skipped for the judge flag
    assert "judge flagged EVERY candidate" in build_generation_feedback(cands, FIT, judge_uninformative=True)


def test_judge_flag_still_demotes_when_it_discriminates():
    cands = [_cand("a", 0.9, ["vlm_misaligned"]), _cand("b", 0.1, [])]
    assert not judge_uninformative(cands)
    assert [c.id for c in rank_candidates(cands)] == ["b", "a"]


def test_objective_high_flags_still_demote_when_judge_is_uninformative():
    cands = [_cand("a", 0.9, ["vlm_misaligned", "early_termination_exploit"]), _cand("b", 0.1, ["vlm_misaligned"])]
    assert [c.id for c in rank_candidates(cands)] == ["b", "a"]


def test_best_meets_threshold_ignores_uninformative_judge_flag():
    fit = FitnessSpec(description="d", per_step_expression="x", aggregate="mean", success_threshold=0.5)
    assert best_meets_threshold([_cand("a", 0.9, ["vlm_misaligned"]), _cand("b", 0.1, ["vlm_misaligned"])], fit)


def test_presets_default_to_five_validation_seeds_and_eureka_halves():
    assert all(p["validation_seeds"] >= 5 for p in PRESETS.values())
    e = preset_config("eureka")
    assert e["candidates"] == 8 and e["generations"] == 4 and e["successive_halving"] is True
    assert preset_config("quick")["candidates"] == 3
    assert preset_config("quick", {"candidates": 5})["candidates"] == 5
    assert preset_config("nope")["candidates"] == PRESETS["standard"]["candidates"]


def test_env_facts_cover_termination_replace_mode_and_dt():
    assert "up_z < -0.25" in termination_note("Playground-Go1Handstand")
    facts = episode_facts("Playground-Go1JoystickFlatTerrain")
    assert "DROPS the env's own reward" in facts and "multiplied by the control timestep dt" in facts
    assert "dt" not in episode_facts("CartPole-v1").split("GPU envs")[-1]
    assert "Episodes end when the trunk is upside down" in render_system_prompt("Playground-Go1Handstand")


def test_validation_arms_roundtrip_and_old_rows_load(tmp_path):
    db = str(tmp_path / "forge.db")
    store = ForgeStore(db_path=db)
    store.create_forge(ForgeRecord(id="f_new", goal="fixture goal text", environment_id="CartPole-v1", engine="fake"))
    store.save_validation("f_new", {"estimate": 1.0, "arm": "fitness_direct"}, {"estimate": 2.0},
                          {"claim_ready": False, "primary_arm": "fitness_direct", "primary_is_reference": False,
                           "arms": {"fitness_direct": {}}},
                          baselines={"fitness_direct": {"estimate": 1.0}, "default": {"estimate": -3.0}})
    v = store.get_validation("f_new")
    assert set(v["baselines"]) == {"fitness_direct", "default"}
    # a database written before the column existed still opens and loads
    import sqlite3
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE old_v AS SELECT forge_id, baseline_json, treatment_json, comparison_json, created_at FROM forge_validation")
    conn.execute("DROP TABLE forge_validation")
    conn.execute("ALTER TABLE old_v RENAME TO forge_validation")
    conn.commit(); conn.close()
    store2 = ForgeStore(db_path=db)
    assert store2.get_validation("f_new")["baselines"] is None
    items = {i["id"]: i for i in store2.list_forges()}
    assert items["f_new"]["baseline_arm"] == "fitness_direct"


def test_halving_rungs_from_preset_only_on_gpu_envs_and_contract_wins():
    from forge.models import FitnessSpec, GoalContractDraft, HalvingSpec, RewardCandidateDraft
    from forge.orchestrator import halving_rungs
    cand = RewardCandidateDraft(label="c", strategy="s", terms=[RewardTerm(name="t1", expression="0.0", weight=1.0)])
    fit = FitnessSpec(description="d", per_step_expression="x", aggregate="mean")

    def forge(env, sh=None):
        return ForgeRecord(id="f", goal="goal text here", environment_id=env,
                           contract=GoalContractDraft(interpretation="-", fitness=fit, candidates=[cand], successive_halving=sh))
    eureka = preset_config("eureka")
    assert halving_rungs(forge("Playground-Go1JoystickFlatTerrain"), eureka) == 3
    assert halving_rungs(forge("CartPole-v1"), eureka) is None
    assert halving_rungs(forge("Playground-Go1JoystickFlatTerrain"), preset_config("quick")) is None
    assert halving_rungs(forge("Playground-Go1JoystickFlatTerrain", HalvingSpec(enabled=False)), eureka) is None
    assert halving_rungs(forge("Playground-Go1JoystickFlatTerrain", HalvingSpec(enabled=True, rungs=2)), preset_config("quick")) == 2
