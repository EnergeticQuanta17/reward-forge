"""Headline wording must respect the fitness direction and avoid % against non-positive baselines."""
from forge.report import compute_report_headline, validation_outcome


def _val(b, t, lo, hi):
    return {
        "baseline": {"estimate": b, "independent_training_runs": 3},
        "treatment": {"estimate": t, "independent_training_runs": 3},
        "comparison": {"estimate": t - b, "confidence_interval": {"lower": lo, "upper": hi}},
    }


def _contract(direction):
    return {"fitness": {"description": "flips", "direction": direction}}


def test_negative_baseline_reports_absolute_gap():
    h = compute_report_headline(_val(-0.54, 4.25, 4.17, 5.61), _contract("maximize"), None)
    assert "beat the default" in h
    assert "%" not in h.split("95% CI")[0]
    assert "+4.79" in h


def test_minimize_direction_flips_verdict():
    v = _val(10.0, 6.0, -5.0, -3.0)  # treatment lower = better when minimizing
    assert "beat the default" in compute_report_headline(v, _contract("minimize"), None)
    assert validation_outcome(v, "minimize") == "better"
    assert validation_outcome(v, "maximize") == "worse"
