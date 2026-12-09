"""Domain randomisation contract fields, robustness report section and successive halving (main venv; no JAX/GPU)."""
import asyncio
import os
import tempfile
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

os.environ["FORGE_LLM_PROVIDER"] = "fake"

from forge import domain_randomization as D
from forge.models import (DomainRandomizationSpec, FitnessSpec, ForgeRecord, GoalContractDraft, HalvingSpec,
                          PushSpec, RewardCandidate, RewardCandidateDraft, RewardTerm)
from forge.orchestrator import ForgeOrchestrator, contract_dr, job_hyperparameters, pick_finalists
from forge.report import build_gpu_options_section, generate_markdown_report
from training.backends.brax_mjx import build_job_spec

GO1 = "Playground-Go1JoystickFlatTerrain"
G1 = "Playground-G1JoystickFlatTerrain"


# ---- contract model
def test_dr_spec_validates_ranges():
    spec = DomainRandomizationSpec(friction=[0.4, 1.0], mass_scale=[0.9, 1.1],
                                   push=PushSpec(magnitude_range=[0.1, 2.0]))
    assert not spec.is_empty() and spec.push.interval_range_s == [5.0, 10.0]
    assert DomainRandomizationSpec().is_empty()
    for bad in ({"friction": [1.0, 0.4]}, {"friction": [0.4]}, {"mass_scale": [0.1, 1.1]}, {"mass_scale": [0.9, 3.0]},
                {"push": {"magnitude_range": [2.0, 1.0]}}, {"push": {"magnitude_range": [0.1, 9.0]}}):
        with pytest.raises(ValidationError):
            DomainRandomizationSpec(**bad)


def test_contract_roundtrips_new_optional_fields():
    c = GoalContractDraft(interpretation="x", fitness=FitnessSpec(description="d", per_step_expression="1.0",
                                                                  aggregate="mean"),
                          candidates=[RewardCandidateDraft(label="a", strategy="s",
                                                           terms=[RewardTerm(name="tt", expression="1.0", weight=1.0)])],
                          domain_randomization=DomainRandomizationSpec(friction=[0.5, 1.0]),
                          successive_halving=HalvingSpec(enabled=True))
    again = GoalContractDraft(**c.model_dump())
    assert again.domain_randomization.friction == [0.5, 1.0] and again.successive_halving.enabled
    legacy = GoalContractDraft(interpretation="x", fitness=c.fitness, candidates=c.candidates)
    assert legacy.domain_randomization is None and legacy.successive_halving is None


# ---- validation: unsupported envs reject, never silently ignore
def test_validation_per_family():
    ok = D.validate_domain_randomization
    assert ok(DomainRandomizationSpec(friction=[0.4, 1.0], mass_scale=[0.9, 1.1]), GO1) == []
    assert ok(DomainRandomizationSpec(friction=[0.4, 1.0], push=PushSpec(magnitude_range=[0.1, 1.0])), G1) == []
    assert ok(DomainRandomizationSpec(push=PushSpec(magnitude_range=[0.1, 1.0])), "Playground-ApolloJoystickFlatTerrain") == []
    assert ok(None, "CartPole-v1") == [] and ok(DomainRandomizationSpec(), "Hopper-v5") == []
    errs = ok(DomainRandomizationSpec(push=PushSpec(magnitude_range=[0.1, 1.0])), GO1)
    assert len(errs) == 1 and "push is not supported" in errs[0] and "G1JoystickFlatTerrain" in errs[0]
    assert "GPU (mjx)" in ok(DomainRandomizationSpec(friction=[0.4, 1.0]), "Hopper-v5")[0]
    assert "not supported" in ok(DomainRandomizationSpec(friction=[0.4, 1.0]), "Brax-Hopper")[0]
    for env in ("Playground-SpotFlatTerrainJoystick", "Playground-PandaPickCube", "Playground-LeapCubeReorient",
                "Playground-CheetahRun"):
        e = ok(DomainRandomizationSpec(mass_scale=[0.9, 1.1]), env)
        assert e and "mass_scale is not supported" in e[0], env


def test_halving_validation():
    assert D.validate_halving(HalvingSpec(enabled=False), "CartPole-v1") == []
    assert "GPU (mjx)" in D.validate_halving(HalvingSpec(enabled=True), "CartPole-v1")[0]
    assert D.validate_halving(HalvingSpec(enabled=True), GO1, 4) == []
    assert "at least 2" in D.validate_halving(HalvingSpec(enabled=True), GO1, 1)[0]


# ---- halving schedule
def test_plan_rungs_geometric_and_capped():
    p = D.plan_rungs(4_000_000, 4, 3)
    assert [r["cumulative_steps"] for r in p] == [1_000_000, 2_000_000, 4_000_000]
    assert [r["increment_steps"] for r in p] == [1_000_000, 1_000_000, 2_000_000]
    assert len(D.plan_rungs(4_000_000, 3, 4)) == 2          # 3 candidates: 3 -> 2 -> 1 needs only floor(log2 3)+1 = 2
    assert len(D.plan_rungs(4_000_000, 8, 4)) == 4
    assert D.plan_rungs(1_000, 1, 3) is None


def test_select_survivors_keeps_top_half_with_direction():
    scores = {"a": 1.0, "b": 5.0, "c": 3.0, "d": 4.0, "e": 2.0}
    assert D.select_survivors(scores) == (["b", "d", "c"], ["e", "a"])
    assert D.select_survivors(scores, "minimize")[0] == ["a", "e", "c"]
    assert D.select_survivors({"x": 1.0}) == (["x"], [])


def test_aggregate_robustness_means_and_worst_case():
    def rb(n, w):
        return {"label": "L", "dr_config": {"friction": [0.4, 1.0]}, "protocol": {"seeds": [1], "horizon": 5},
                "scenarios": [{"name": "nominal", "params": {}, "mean_return_native": n, "mean_length": 5,
                               "termination_rate": 0.0},
                              {"name": "friction_low", "params": {"friction": 0.4}, "mean_return_native": w,
                               "mean_length": 4, "termination_rate": 0.5}]}
    agg = D.aggregate_robustness([rb(10.0, 6.0), rb(20.0, 8.0), None])
    assert agg["n_runs"] == 2 and agg["nominal_return"] == 15.0 and agg["worst_case"] == "friction_low"
    assert agg["worst_case_return"] == 7.0 and agg["retained_fraction"] == pytest.approx(7.0 / 15.0, abs=1e-3)
    assert D.aggregate_robustness([]) is None


# ---- job plumbing
def _forge(dr=None, halving=None):
    contract = GoalContractDraft(
        interpretation="x", fitness=FitnessSpec(description="d", per_step_expression="1.0", aggregate="mean"),
        candidates=[RewardCandidateDraft(label="a", strategy="s",
                                         terms=[RewardTerm(name="tt", expression="1.0", weight=1.0)])],
        domain_randomization=dr, successive_halving=halving)
    return ForgeRecord(id="forge_x", goal="g" * 12, environment_id=GO1, contract=contract)


def test_job_hyperparameters_carry_dr_and_gate_robustness():
    f = _forge(DomainRandomizationSpec(friction=[0.4, 1.0]))
    assert contract_dr(f) == f.contract.domain_randomization.model_dump()
    hp = job_hyperparameters(f)
    assert hp["domain_randomization"]["friction"] == [0.4, 1.0] and hp["robustness_eval"] is True
    assert job_hyperparameters(f, robustness=False)["robustness_eval"] is False
    assert job_hyperparameters(_forge()) is None and contract_dr(_forge(DomainRandomizationSpec())) is None
    off = DomainRandomizationSpec(friction=[0.4, 1.0], robustness_eval=False)
    assert job_hyperparameters(_forge(off))["robustness_eval"] is False


def test_build_job_spec_passes_dr_and_resume():
    spec = build_job_spec(gpu_env_id=GO1, reward_spec=None, total_timesteps=1000, seed=1, output_dir="/x",
                          domain_randomization={"friction": [0.4, 1.0]},
                          resume={"params_path": "/p.msgpack", "steps_before": 500}, robustness=False)
    assert spec["domain_randomization"] == {"friction": [0.4, 1.0]} and spec["robustness"] is False
    assert spec["resume"] == {"params_path": "/p.msgpack", "steps_before": 500}
    plain = build_job_spec(gpu_env_id=GO1, reward_spec=None, total_timesteps=1000, seed=1, output_dir="/x")
    assert not {"domain_randomization", "resume", "robustness"} & set(plain)


# ---- orchestrator: successive halving
class FakeStore:
    def __init__(self):
        self.saved = []

    def save_candidate(self, c):
        self.saved.append(c.id)

    def update_forge(self, f):
        pass


class FakeQM:
    def __init__(self):
        self.requests = []
        self.n = 0

    def create_job(self, req):
        self.n += 1
        self.requests.append(req)
        return SimpleNamespace(id=f"job{self.n}", sessionId=f"sess{self.n}", status="completed", req=req)

    def get_job(self, jid):
        return SimpleNamespace(id=jid, sessionId=f"sess{jid[3:]}")


def _cand(i, job_id):
    return RewardCandidate(id=f"forge_x_c_g0_{i}", forge_id="forge_x", generation=0, label=f"c{i}", strategy="s",
                           terms=[RewardTerm(name="tt", expression="1.0", weight=1.0)], status="queued",
                           job_ids=[job_id], policy_id=f"pol{i}")


def test_run_halving_eliminates_and_resumes_survivors(tmp_path):
    forge = _forge(DomainRandomizationSpec(friction=[0.4, 1.0]), HalvingSpec(enabled=True))
    store, qm = FakeStore(), FakeQM()
    orch = ForgeOrchestrator(forge_store=store, queue_manager=qm, lineage_store=object())
    cands = [_cand(i, f"job{100 + i}") for i in range(4)]
    fitness = {"forge_x_c_g0_0": 1.0, "forge_x_c_g0_1": 4.0, "forge_x_c_g0_2": 3.0, "forge_x_c_g0_3": 2.0}

    def fake_eval(job):  # the fixed fitness of the candidate whose latest job this is
        cid = next(c.id for c in cands if c.job_ids[-1] == job.id)
        p = tmp_path / f"{job.id}.msgpack"
        p.write_bytes(b"x")
        return {"fitness_mean": fitness[cid], "params_msgpack": str(p)}

    orch._job_evaluation = fake_eval

    async def fake_wait(job_ids, timeout=0):
        return {j: {"success": True} for j in job_ids}

    orch._wait_for_jobs = fake_wait
    plan = D.plan_rungs(4_000_000, 4, 3)
    marks = asyncio.run(orch._run_halving(forge, 0, cands, plan, {"eval_episodes": 3}, 4_000_000))

    assert len(qm.requests) == 3                                           # 2 survivors at rung 1, 1 at rung 2
    r1, r2 = qm.requests[:2], qm.requests[2:]
    assert {r.tags["candidate_id"] for r in r1} == {"forge_x_c_g0_1", "forge_x_c_g0_2"}   # top half by fitness
    assert all(r.totalTimesteps == 1_000_000 and r.tags["rung"] == "1" for r in r1)
    assert all(r.hyperparameters["resume_steps_before"] == 1_000_000 for r in r1)
    assert all(r.hyperparameters["resume_params_path"].endswith(".msgpack") for r in r1)
    assert all(r.hyperparameters["robustness_eval"] is False for r in r1)           # robustness only on the last rung
    assert all(r.hyperparameters["domain_randomization"]["friction"] == [0.4, 1.0] for r in r1)
    assert r2[0].tags["candidate_id"] == "forge_x_c_g0_1" and r2[0].totalTimesteps == 2_000_000
    assert r2[0].hyperparameters["resume_steps_before"] == 2_000_000 and r2[0].hyperparameters["robustness_eval"] is True
    assert r2[0].seed != r1[0].seed
    assert marks["forge_x_c_g0_0"]["eliminated"] and marks["forge_x_c_g0_0"]["eliminated_at_rung"] == 0
    assert marks["forge_x_c_g0_3"]["eliminated_at_rung"] == 0 and marks["forge_x_c_g0_2"]["eliminated_at_rung"] == 1
    assert marks["forge_x_c_g0_1"] == {"eliminated": False, "trained_steps": 4_000_000, "full_budget_steps": 4_000_000}
    assert len(cands[1].job_ids) == 3 and len(cands[2].job_ids) == 2 and len(cands[0].job_ids) == 1
    log = forge.settings["halving_log"]
    assert [r["cumulative_steps"] for r in log["schedule"]] == [1_000_000, 2_000_000, 4_000_000]
    g = log["generations"][0]
    assert g["survivors"] == ["forge_x_c_g0_1"]
    assert g["rungs"][0]["eliminated"] == ["forge_x_c_g0_3", "forge_x_c_g0_0"] and g["rungs"][0]["scores"]["forge_x_c_g0_1"] == 4.0


def test_run_halving_with_search_seeds_scores_the_mean_and_resumes_every_seed(tmp_path):
    """search_seeds=2: every candidate has an extra-seed job at each rung; halving ranks on the seed mean."""
    forge = _forge(DomainRandomizationSpec(friction=[0.4, 1.0]), HalvingSpec(enabled=True))

    class QM(FakeQM):
        def __init__(self):
            super().__init__()
            self.jobs = {}

        def create_job(self, req):
            job = super().create_job(req)
            job.tags, job.seed = req.tags, req.seed
            self.jobs[job.id] = job
            return job

        def get_job(self, jid):
            return self.jobs[jid]

    qm = QM()
    orch = ForgeOrchestrator(forge_store=FakeStore(), queue_manager=qm, lineage_store=object())
    jobs = {}

    def mk(i, k, tags):  # rung-0 jobs, created like the orchestrator does (extra seed first)
        j = qm.create_job(SimpleNamespace(name="n", seed=42 + 100 * k, tags=tags))
        jobs[j.id] = (i, k)
        return j.id

    cands = []
    for i in range(2):
        x = mk(i, 1, {"rung": "0", "search_seed": "1", "candidate_id": f"forge_x_c_g0_{i}"})
        m = mk(i, 0, {"rung": "0", "candidate_id": f"forge_x_c_g0_{i}"})
        c = _cand(i, m)
        c.job_ids = [x, m]
        cands.append(c)
    fit = {(0, 0): 0.0, (0, 1): 1.0, (1, 0): 0.4, (1, 1): 0.4}    # candidate 0: mean 0.5 beats candidate 1: mean 0.4

    def fake_eval(job):
        i, k = jobs[job.id]
        p = tmp_path / f"{job.id}.msgpack"
        p.write_bytes(b"x")
        return {"fitness_mean": fit[(i, k)], "params_msgpack": str(p), "funnel_depth_mean": 0.25}

    orch._job_evaluation = fake_eval

    async def fake_wait(job_ids, timeout=0):
        for jid in job_ids:   # jobs created by the rung loop: remember which (candidate, seed) they are
            if jid not in jobs:
                t = qm.jobs[jid].tags
                jobs[jid] = (int(t["candidate_id"][-1]), 1 if "search_seed" in t else 0)
        return {j: {"success": True} for j in job_ids}

    orch._wait_for_jobs = fake_wait
    plan = D.plan_rungs(2_000_000, 2, 2)
    marks = asyncio.run(orch._run_halving(forge, 0, cands, plan, {"eval_episodes": 3}, 2_000_000))

    rung1 = qm.requests[4:]   # after the four rung-0 setup jobs
    assert len(rung1) == 2 and {r.tags["candidate_id"] for r in rung1} == {"forge_x_c_g0_0"}
    assert sorted("search_seed" in r.tags for r in rung1) == [False, True]
    assert all(r.hyperparameters["resume_params_path"].endswith(".msgpack") for r in rung1)
    assert len({r.hyperparameters["resume_params_path"] for r in rung1}) == 2    # each seed resumes its own params
    assert marks["forge_x_c_g0_1"]["eliminated"] and list(marks["forge_x_c_g0_1"]["seed_job_ids"]) == ["1"]
    assert not marks["forge_x_c_g0_0"]["eliminated"] and list(marks["forge_x_c_g0_0"]["seed_job_ids"]) == ["1"]
    g = forge.settings["halving_log"]["generations"][0]
    assert g["rungs"][0]["scores"] == {"forge_x_c_g0_0": 0.5, "forge_x_c_g0_1": 0.4}


def test_halving_marks_exclude_eliminated_from_finalists():
    def c(i, eliminated, score):
        return SimpleNamespace(id=str(i), flags=[], score=score,
                               evaluation={"halving": {"eliminated": eliminated}})
    ranked = [c(0, True, 9.0), c(1, False, 5.0), c(2, False, 4.0)]
    assert [x.id for x in pick_finalists(ranked)] == ["1", "2"]
    only_elim = [c(0, True, 9.0)]
    assert [x.id for x in pick_finalists(only_elim)] == ["0"]          # never leave validation empty


# ---- report
def test_report_has_dr_robustness_and_halving_sections():
    forge = _forge(DomainRandomizationSpec(friction=[0.4, 1.0], mass_scale=[0.9, 1.1]), HalvingSpec(enabled=True))
    rb = {"label": "L", "protocol": {"seeds": [1, 2], "horizon": 50}, "n_runs": 2,
          "scenarios": [{"name": "nominal", "params": {}, "mean_return_native": 10.0, "delta_vs_nominal": 0.0,
                         "mean_length": 50, "termination_rate": 0.0},
                        {"name": "friction_low", "params": {"friction": 0.4}, "mean_return_native": 6.0,
                         "delta_vs_nominal": -4.0, "mean_length": 40, "termination_rate": 0.5}],
          "worst_case": "friction_low", "retained_fraction": 0.6}
    forge.validation = {"baseline": {"estimate": 1.0}, "treatment": {"estimate": 2.0, "robustness": rb},
                        "comparison": {}}
    forge.settings = {"halving_log": {
        "schedule": [{"rung": 0, "cumulative_steps": 1000, "increment_steps": 1000},
                     {"rung": 1, "cumulative_steps": 2000, "increment_steps": 1000}], "method": "m",
        "generations": [{"generation": 0, "full_budget_steps": 2000, "survivors": ["forge_x_c_g0_0"],
                         "rungs": [{"rung": 0, "cumulative_steps": 1000, "scores": {"forge_x_c_g0_0": 2.0,
                                                                                    "forge_x_c_g0_1": 1.0},
                                    "kept": ["forge_x_c_g0_0"], "eliminated": ["forge_x_c_g0_1"]}]}]}}
    sec = build_gpu_options_section(forge, None)
    assert sec["domain_randomization"]["friction"] == [0.4, 1.0]
    assert sec["robustness"]["winner_validation"]["worst_case"] == "friction_low"
    assert sec["successive_halving"]["generations"][0]["survivors"] == ["forge_x_c_g0_0"]
    report = {"forge_id": "f", "goal": "g", "environment_id": GO1, "algorithm_id": "PPO", "contract": {},
              "validation": forge.validation, **sec}
    md = generate_markdown_report(report)
    assert "## Domain Randomisation & Robustness" in md and "friction=0.4" in md and "60% of the nominal" in md
    assert "## Successive Halving" in md and "eliminated 1" in md
    plain = build_gpu_options_section(_forge(), None)
    assert plain == {"domain_randomization": None, "robustness": None, "successive_halving": None}
    assert "Domain Randomisation" not in generate_markdown_report({"forge_id": "f", "goal": "g", "contract": {}})


# ---- API
@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.application import create_app
    from app import state
    from database.forge_store import get_forge_store
    from database.policy_store import PolicyStore
    with tempfile.TemporaryDirectory() as tmpdir:
        store = get_forge_store(os.path.join(tmpdir, "forge_test.db"))
        pstore = PolicyStore(os.path.join(tmpdir, "policy_test.db"))
        app = create_app()
        app.state.forge_store = store
        app.state.policy_store = pstore
        old = (getattr(state, "policy_store", None), getattr(state, "forge_store", None))
        state.policy_store, state.forge_store = pstore, store
        yield TestClient(app)
        state.policy_store, state.forge_store = old


def test_api_rejects_unsupported_dr_and_halving(client):
    body = {"goal": "make it walk sideways nicely", "environment_id": "CartPole-v1", "preset": "quick",
            "engine": "fake", "domain_randomization": {"friction": [0.4, 1.0]}}
    r = client.post("/api/forge/draft", json=body)
    assert r.status_code == 422 and "GPU (mjx)" in r.json()["detail"][0]
    r = client.post("/api/forge/draft", json={**body, "domain_randomization": None,
                                              "successive_halving": {"enabled": True}})
    assert r.status_code == 422 and "successive_halving" in r.json()["detail"][0]
    go1 = {"goal": "make it walk sideways nicely", "environment_id": GO1, "preset": "quick", "engine": "fake",
           "domain_randomization": {"push": {"magnitude_range": [0.1, 1.0]}}}
    r = client.post("/api/forge/draft", json=go1)
    assert r.status_code == 422 and "push is not supported" in r.json()["detail"][0]
    r = client.post("/api/forge/draft", json={**go1, "domain_randomization": {"friction": [2.0, 1.0]}})
    assert r.status_code == 422                                         # pydantic range validation


def test_api_capabilities_lists_dr_support(client):
    data = client.get("/api/forge/capabilities").json()
    sup = data["domain_randomization_support"]
    assert "domain_randomization_support" in data and "successive_halving_envs" in data
    for env, s in sup.items():
        assert env.startswith("Playground-") and any(s.values())


def test_select_survivors_breaks_ties_by_progress_not_fitness():
    scores = {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.2}
    assert D.select_survivors(scores, progress={"a": 0.1, "b": 0.3, "c": 0.8, "d": 0.0}) == (["d", "c"], ["b", "a"])


def test_search_stop_needs_full_budget_unflagged_score(monkeypatch):
    from forge.orchestrator import search_stop_candidate as stop
    mk = lambda s, elim=False, sev=None: SimpleNamespace(score=s, evaluation={"halving": {"eliminated": elim}},
                                                         flags=[SimpleNamespace(severity=sev)] if sev else [])
    good = mk(0.96)
    monkeypatch.delenv("FORGE_STOP_SCORE", raising=False)
    assert stop([good]) is None
    monkeypatch.setenv("FORGE_STOP_SCORE", "0.95")
    assert stop([mk(0.94), mk(0.99, elim=True), mk(0.99, sev="high"), mk(None)]) is None
    assert stop([mk(0.95), good]) is good
