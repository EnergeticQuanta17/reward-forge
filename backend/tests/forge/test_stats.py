"""Welch / Mann-Whitney / Holm statistics and the multi-arm comparison (reference values from SciPy 1.18)."""
import math

from forge import stats

A = [1.3, 1.35, 1.4, 1.2, 1.5]
B = [0.1, -0.2, 0.3, 0.0, 0.4]


def test_t_ppf_matches_scipy():
    assert math.isclose(stats.t_ppf(0.975, 4), 2.7764451051977934, rel_tol=1e-9)


def test_welch_matches_scipy():
    r = stats.welch(A, B)
    assert math.isclose(r["estimate"], 1.23)
    assert math.isclose(r["t"], 10.432723835063642, rel_tol=1e-9)
    assert math.isclose(r["df"], 5.673885911460245, rel_tol=1e-9)
    assert math.isclose(r["p_value"], 6.485084469677426e-05, rel_tol=1e-6)
    ci = r["confidence_interval"]
    assert math.isclose(ci["lower"], 0.9374459580677046, rel_tol=1e-9)
    assert math.isclose(ci["upper"], 1.5225540419322954, rel_tol=1e-9)
    assert ci["method"] == "welch_t_interval"


def test_mann_whitney_exact_matches_scipy():
    r = stats.mann_whitney(A, B)
    assert r["u"] == 25.0 and r["method"] == "exact_permutation"
    assert math.isclose(r["p_value"], 0.007936507936507936)


def test_t_interval_is_wider_than_min_max_bootstrap_would_claim_for_three_seeds():
    ci = stats.t_interval([1.35, 1.36, 1.29])
    # t crit(df=2)=4.30: the old 3-seed percentile bootstrap gave ~[min, max]=[1.29, 1.36].
    assert ci["lower"] < 1.29 and ci["upper"] > 1.36 and ci["method"] == "t_interval"


def test_holm_adjust_is_monotone_and_ignores_missing():
    adj = stats.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert math.isclose(adj["a"], 0.03) and math.isclose(adj["c"], 0.06) and math.isclose(adj["b"], 0.06)
    assert adj["d"] is None


def test_identical_constants_do_not_divide_by_zero():
    r = stats.welch([500.0] * 5, [500.0] * 5)
    assert r["p_value"] == 1.0 and r["estimate"] == 0.0


def _summary(scores, **kw):
    return {"comparable": True, "estimate": sum(scores) / len(scores), "failed_training_seeds": [],
            "missing_training_seeds": [], "incomplete_training_seeds": [],
            "per_training_seed": [{"training_seed": i, "estimate": v} for i, v in enumerate(scores)], **kw}


def _arms(direct, targeted=None, default=None):
    arms = {"fitness_direct": {"summary": _summary(direct), "fair": True, "label": "fd"}}
    if targeted is not None:
        arms["default_targeted"] = {"summary": _summary(targeted), "fair": True, "label": "dt"}
    if default is not None:
        arms["default"] = {"summary": _summary(default), "fair": False, "label": "default"}
    return arms


def test_claim_ready_requires_beating_every_fair_arm():
    t = _summary([1.3, 1.35, 1.4, 1.2, 1.5])
    c = stats.build_comparison(t, _arms(B, targeted=[0.2, 0.1, 0.0, 0.3, -0.1], default=[-0.04] * 5 + []), "maximize")
    assert c["claim_ready"] is True
    assert c["arms"]["fitness_direct"]["beats"] and c["arms"]["default_targeted"]["beats"]
    assert c["arms"]["default"]["reference_only"] is True
    assert c["paired_training_seeds"] == 5


def test_not_claim_ready_when_fitness_direct_matches_treatment():
    t = _summary([1.3, 1.35, 1.4, 1.2, 1.5])
    c = stats.build_comparison(t, _arms([1.25, 1.4, 1.35, 1.3, 1.45], default=[-0.04] * 5), "maximize")
    assert c["claim_ready"] is False
    assert any("fitness_direct" in b for b in c["claim_blockers"])
    # beating the untargeted default alone never makes a claim
    assert c["arms"]["default"]["beats"] is True and c["primary_arm"] == "fitness_direct"


def test_not_claim_ready_with_fewer_than_five_seeds():
    t = _summary([1.3, 1.35, 1.4, 1.2])
    c = stats.build_comparison(t, _arms([0.1, -0.2, 0.3, 0.0]), "maximize")
    assert c["claim_ready"] is False
    assert any("need >= 5" in b for b in c["claim_blockers"])


def test_fitness_direct_arm_missing_blocks_claim():
    t = _summary(A)
    c = stats.build_comparison(t, {"default": {"summary": _summary(B), "fair": False, "label": "d"}}, "maximize")
    assert c["claim_ready"] is False and c["primary_is_reference"] is True
    assert any("fitness_direct" in b and "not run" in b for b in c["claim_blockers"])


def test_minimize_direction():
    t = _summary([1.0, 1.1, 0.9, 1.05, 0.95])
    c = stats.build_comparison(t, _arms([5.0, 5.2, 4.8, 5.1, 4.9]), "minimize")
    assert c["arms"]["fitness_direct"]["beats"] is True and c["claim_ready"] is True


def test_primary_is_strongest_fair_arm():
    t = _summary(A)
    c = stats.build_comparison(t, _arms(B, targeted=[0.6, 0.7, 0.5, 0.65, 0.55]), "maximize")
    assert c["primary_arm"] == "default_targeted"
