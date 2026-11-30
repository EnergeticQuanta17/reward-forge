"""Headline wording must respect the fitness direction, avoid % against non-positive baselines and never claim the
forge "beat the default" unless it beat the fair baseline arms."""
from forge.report import baseline_arm_rows, compute_report_headline, validation_outcome


def _arm(name, fair, base, treat, est, lo, hi, p_adj, beats, worse=False):
    return {"arm": name, "label": name, "fair": fair, "reference_only": not fair, "comparable": True,
            "estimate": est, "confidence_interval": {"lower": lo, "upper": hi}, "baseline_estimate": base,
            "treatment_estimate": treat, "p_adjusted": p_adj, "beats": beats, "worse": worse, "n_baseline": 5}


def _val(b, t, lo, hi, p_adj=0.001, beats=True, worse=False, default=None):
    arms = {"fitness_direct": _arm("fitness_direct", True, b, t, t - b, lo, hi, p_adj, beats, worse)}
    if default is not None:
        arms["default"] = _arm("default", False, default, t, t - default, 0, 0, 0.001, True)
    return {
        "baseline": {"estimate": b, "independent_training_runs": 5},
        "treatment": {"estimate": t, "independent_training_runs": 5},
        "comparison": {"estimate": t - b, "confidence_interval": {"lower": lo, "upper": hi},
                       "paired_training_seeds": 5, "claim_ready": beats, "arms": arms},
    }


def _contract(direction):
    return {"fitness": {"description": "flips", "direction": direction}}


def test_negative_baseline_reports_absolute_gap():
    h = compute_report_headline(_val(-0.54, 4.25, 4.17, 5.61), _contract("maximize"), None)
    assert "above every fair baseline" in h
    assert "%" not in h.split("95% CI")[0]
    assert "+4.79" in h and "Claim-ready" in h


def test_minimize_direction_flips_verdict():
    v = _val(10.0, 6.0, -5.0, -3.0, beats=True)  # arms carry the direction-aware verdict
    assert "above every fair baseline" in compute_report_headline(v, _contract("minimize"), None)
    assert validation_outcome(v, "minimize") == "better"


def test_untargeted_default_is_reference_only_and_never_beaten():
    v = _val(1.0, 1.1, -0.2, 0.4, p_adj=0.6, beats=False, default=-0.04)
    h = compute_report_headline(v, _contract("maximize"), None)
    assert "beat the default" not in h and "no significant advantage" in h
    assert "Reference only" in h and "different objective" in h and "Exploratory" in h
    assert validation_outcome(v) == "no_difference"


def test_worse_than_fair_arm():
    v = _val(5.0, 2.0, -4.0, -2.0, p_adj=0.01, beats=False, worse=True)
    assert validation_outcome(v) == "worse" and "below a fair baseline" in compute_report_headline(v, _contract("maximize"), None)


def test_legacy_rows_are_reference_only():
    v = {"baseline": {"estimate": -0.04, "independent_training_runs": 3},
         "treatment": {"estimate": 1.33, "independent_training_runs": 3},
         "comparison": {"estimate": 1.37, "confidence_interval": {"lower": 1.35, "upper": 1.4}, "paired_training_seeds": 3}}
    h = compute_report_headline(v, _contract("maximize"), None)
    assert validation_outcome(v) == "reference_only"
    assert h.startswith("Reference only") and "beat" not in h and "prove" not in h.lower()
    assert baseline_arm_rows(v)[0]["reference_only"] is True


def test_no_proves_language():
    h = compute_report_headline(_val(1.0, 2.0, 0.5, 1.5), _contract("maximize"), None)
    assert "prove" not in h.lower()
