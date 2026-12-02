"""Unit tests for experiments/go1_backwards_fair (spec generation + analysis metrics). Run with venv-jax (needs scipy)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "go1_backwards_fair"))
analyze = pytest.importorskip("analyze")
make_specs = pytest.importorskip("make_specs")


def test_specs_cover_all_arms_and_seeds(tmp_path):
    arms = make_specs.arms()
    assert set(arms) == set(analyze.ARMS)
    s = make_specs.build_spec("forge_scaled", 11, tmp_path, 1000)
    assert s["reward"]["scale"] == "dt" and s["reward"]["mode"] == "replace" and len(s["reward"]["terms"]) == 6
    assert make_specs.build_spec("forge_unscaled", 11, tmp_path, 1000)["reward"]["scale"] == "none"
    assert make_specs.build_spec("default_cmd1.0", 11, tmp_path, 1000)["reward"] is None
    assert make_specs.build_spec("default_cmd1.5", 11, tmp_path, 1000)["command_override"] == [-1.5, 0.0, 0.0]
    assert s["fitness"]["per_step_expression"] and s["eval"]["horizon"] == 1000


def test_episode_metrics_backward_speed_and_fall():
    H = 10
    qpos = np.zeros((H + 1, 2, 7)); qpos[..., 3] = 1.0        # identity orientation
    qvel = np.zeros((H + 1, 2, 6)); qvel[..., 0] = -1.0       # moving -x at 1 m/s (backward for identity yaw)
    length, term = np.array([10, 5]), np.array([False, True])
    m = analyze.episode_metrics({"qpos": qpos, "qvel": qvel, "length": length, "terminated": term})
    assert m[0]["back_speed"] == pytest.approx(1.0) and m[0]["success"] and not m[0]["fall"]
    assert m[1]["back_speed"] == pytest.approx(0.5) and m[1]["fall"] and not m[1]["success"]   # 5 steps then 0
    # yawed 180 deg about z: world +x velocity is the trunk's backward direction
    qpos2 = qpos.copy(); qpos2[..., 3:7] = [0, 0, 0, 1]
    m2 = analyze.episode_metrics({"qpos": qpos2, "qvel": -qvel, "length": length, "terminated": term})
    assert m2[0]["back_speed"] == pytest.approx(1.0)


def test_holm_and_tests():
    adj = analyze.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["c"] == pytest.approx(0.5)
    t = analyze.tests([5, 6, 7, 8, 9], [1, 2, 3, 4, 2])
    assert t["welch_p"] < 0.01 and t["mwu_p"] < 0.05
