"""Domain randomisation + robustness evaluation + resume-from-params in the JAX worker (CPU, tiny budgets).

    JAX_PLATFORMS=cpu venv-jax/bin/python -m pytest tests/test_gpu_domain_randomization.py -q -p no:cacheprovider
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
pytest.importorskip("brax")
pytest.importorskip("mujoco_playground")

from forge import domain_randomization as D  # noqa: E402
from gpu_worker import envs as E  # noqa: E402
from gpu_worker import randomize as R  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
TINY_PPO = {"batch_size": 8, "num_minibatches": 2, "unroll_length": 4, "num_updates_per_batch": 1}


def _run_worker(tmp_path, spec):
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    e = {**os.environ, "PYTHONPATH": str(BACKEND)}
    return subprocess.run([sys.executable, "-m", "gpu_worker", str(p)], cwd=BACKEND, env=e, capture_output=True,
                          text=True, timeout=900)


def _events(proc):
    return [json.loads(l[len("RLS_EVENT "):]) for l in proc.stdout.splitlines() if l.startswith("RLS_EVENT ")]


def test_support_table_matches_installed_playground():
    """The static table the main venv validates against must equal what Playground 0.2.0 really offers."""
    from mujoco_playground import registry
    rand = {n for n in registry.locomotion.ALL_ENVS if registry.get_domain_randomizer(n) is not None}
    push = {n for n in registry.locomotion.ALL_ENVS if registry.get_default_config(n).get("push_config") is not None}
    assert rand == set(D.FRICTION_MASS_ENVS)
    assert push == set(D.PUSH_ENVS)


def test_randomizer_changes_only_requested_fields_within_range():
    import numpy as np
    env, *_ = E.load_base_env("Playground-Go1JoystickFlatTerrain", num_envs=4)
    model = env.mjx_model
    fn = R.make_randomizer("Go1JoystickFlatTerrain", friction=[0.5, 0.7], mass_scale=None)
    m, axes = fn(model, jax.random.split(jax.random.PRNGKey(0), 6))
    assert m.geom_friction.shape == (6,) + tuple(model.geom_friction.shape)
    f = np.asarray(m.geom_friction[:, 0, 0])
    assert (f >= 0.5).all() and (f <= 0.7).all() and f.std() > 0           # randomised per env, inside the range
    assert axes.geom_friction == 0 and axes.body_mass is None               # mass untouched: no batch axis
    assert np.allclose(np.asarray(m.body_mass), np.asarray(model.body_mass))
    fn2 = R.make_randomizer("Go1JoystickFlatTerrain", friction=None, mass_scale=[0.9, 1.1])
    m2, axes2 = fn2(model, jax.random.split(jax.random.PRNGKey(0), 6))
    ratio = np.asarray(m2.body_mass) / np.asarray(model.body_mass)[None]
    ok = np.isfinite(ratio)
    assert (ratio[ok] >= 0.9 - 1e-5).all() and (ratio[ok] <= 1.1 + 1e-5).all() and axes2.geom_friction is None
    assert R.make_randomizer("Go1JoystickFlatTerrain") is None


def test_push_override_reaches_the_env_config():
    ov = R.push_overrides({"push": {"magnitude_range": [0.3, 1.2], "interval_range_s": [2.0, 4.0]}})
    env, *_ = E.load_base_env("Playground-T1JoystickFlatTerrain", config_overrides=ov)
    pc = env._config.push_config
    assert list(pc.magnitude_range) == [0.3, 1.2] and list(pc.interval_range) == [2.0, 4.0] and pc.enable


def test_scenarios_are_the_extremes_of_the_contract():
    sc = {s["name"]: s["params"] for s in R.scenarios({"friction": [0.4, 1.0], "mass_scale": [0.9, 1.1],
                                                        "push": {"magnitude_range": [0.1, 2.0],
                                                                 "interval_range_s": [5.0, 10.0]}})}
    assert sc["friction_low"] == {"friction": 0.4} and sc["mass_high"] == {"mass_scale": 1.1}
    assert sc["push_strong"] == {"push": {"magnitude": 2.0, "interval_s": 5.0}}
    assert sc["combined_worst"] == {"friction": 0.4, "mass_scale": 1.1, "push": {"magnitude": 2.0, "interval_s": 5.0}}
    assert [s["name"] for s in R.scenarios({"mass_scale": [0.9, 1.1]})] == ["mass_low", "mass_high"]


def test_worker_rejects_dr_on_unsupported_env(tmp_path):
    spec = {"env_id": "Brax-Hopper", "output_dir": str(tmp_path / "out"), "total_timesteps": 2000, "num_envs": 8,
            "ppo": TINY_PPO, "num_evals": 2, "domain_randomization": {"friction": [0.5, 1.0]},
            "eval": {"seeds": [1], "horizon": 5, "video": False}, "require_gpu": False}
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 2
    ev = _events(proc)[-1]
    assert ev["type"] == "error" and ev["code"] == "dr_unsupported" and "Brax-Hopper" in ev["message"]
    assert not (tmp_path / "out" / "result.json").exists()


def test_worker_rejects_push_on_go1(tmp_path):
    spec = {"env_id": "Playground-Go1JoystickFlatTerrain", "output_dir": str(tmp_path / "out"),
            "total_timesteps": 2000, "num_envs": 8, "ppo": TINY_PPO, "num_evals": 2,
            "domain_randomization": {"push": {"magnitude_range": [0.1, 1.0], "interval_range_s": [5, 10]}},
            "eval": {"seeds": [1], "horizon": 5, "video": False}, "require_gpu": False}
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 2 and "push is not supported" in _events(proc)[-1]["message"]


def test_worker_go1_dr_training_and_robustness(tmp_path):
    spec = {"env_id": "Playground-Go1JoystickFlatTerrain", "output_dir": str(tmp_path / "out"), "seed": 0,
            "total_timesteps": 2000, "num_envs": 8, "ppo": {**TINY_PPO, "episode_length": 20, "num_resets_per_eval": 0},
            "num_evals": 2, "domain_randomization": {"friction": [0.4, 1.0], "mass_scale": [0.9, 1.1]},
            "eval": {"seeds": [1, 2], "horizon": 6, "video": False}, "require_gpu": False}
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 0, proc.stderr[-2000:]
    r = json.loads((tmp_path / "out" / "result.json").read_text())
    assert r["domain_randomization"]["randomized_fields"] == ["friction", "mass_scale"]
    rb = r["robustness"]
    assert rb["protocol"] == {"seeds": [1, 2], "horizon": 6, "deterministic": True}
    names = [s["name"] for s in rb["scenarios"]]
    assert names == ["nominal", "friction_low", "friction_high", "mass_low", "mass_high", "combined_worst"]
    nominal = next(s for s in rb["scenarios"] if s["name"] == "nominal")
    assert nominal["mean_return_native"] == r["eval"]["mean_return_native"]      # same protocol as the main eval
    friction_low = next(s for s in rb["scenarios"] if s["name"] == "friction_low")
    assert friction_low["params"] == {"friction": 0.4}
    assert friction_low["mean_return_native"] != nominal["mean_return_native"]    # the perturbation took effect
    assert rb["worst_case"] in names and "Robustness evaluation" in rb["label"]
    assert rb["dr_config"] == {"friction": [0.4, 1.0], "mass_scale": [0.9, 1.1]}


def test_worker_resume_from_params_continues_instead_of_restarting(tmp_path):
    base = {"env_id": "Brax-Hopper", "seed": 0, "total_timesteps": 4000, "num_envs": 16,
            "ppo": TINY_PPO, "num_evals": 2, "reward": None,
            "eval": {"seeds": [1, 2], "horizon": 30, "video": False}, "require_gpu": False}
    a = _run_worker(tmp_path, {**base, "output_dir": str(tmp_path / "a")})
    assert a.returncode == 0, a.stderr[-2000:]
    params = tmp_path / "a" / "params.msgpack"
    assert params.is_file()
    (tmp_path / "b").mkdir()
    b = _run_worker(tmp_path / "b", {**base, "output_dir": str(tmp_path / "b" / "out"), "seed": 1000,
                                     "resume": {"params_path": str(params), "steps_before": 4000}})
    assert b.returncode == 0, b.stderr[-2000:]
    rb = json.loads((tmp_path / "b" / "out" / "result.json").read_text())
    assert rb["resume"]["steps_before"] == 4000
    # restored normalizer statistics: the resumed run starts from the first run's observation statistics,
    # so its exported policy's obs_mean differs from a fresh run's (a restart would re-derive it from scratch).
    import numpy as np
    pa = np.load(tmp_path / "a" / "policy_numpy.npz")
    pb = np.load(tmp_path / "b" / "out" / "policy_numpy.npz")
    assert pa["W0"].shape == pb["W0"].shape
    # same-network warm start: resumed weights stay near the originals (a re-init would be ~unrelated)
    fresh = _run_worker(tmp_path / "b", {**base, "output_dir": str(tmp_path / "b" / "fresh"), "seed": 1000})
    assert fresh.returncode == 0
    pf = np.load(tmp_path / "b" / "fresh" / "policy_numpy.npz")
    assert np.abs(pb["W0"] - pa["W0"]).mean() < np.abs(pf["W0"] - pa["W0"]).mean()


def test_dr_wrapper_keeps_the_reward_injector_active():
    """Regression: Playground's DR vmap wrapper steps env.unwrapped, which skipped the RewardInjector (custom reward
    silently dropped in DR training; KeyError 'term/<name>' in the robustness eval)."""
    import functools
    import jax.numpy as jnp
    from gpu_worker.reward import make_reward_injector
    env_id = "Playground-Go1JoystickFlatTerrain"
    env, mj, dt, _, _ = E.load_base_env(env_id, num_envs=2)
    env = make_reward_injector(env, env_id=env_id, mj_model=mj, dt=dt, policy_obs_key=None,
                               reward_spec={"mode": "add", "terms": [{"name": "probe", "expression": "1.0"}]})
    rand = R.make_randomizer("Go1JoystickFlatTerrain", [0.4, 1.0], [0.9, 1.1])
    w = R.wrap_for_training(env, episode_length=10, randomization_fn=functools.partial(
        rand, rng=jax.random.split(jax.random.PRNGKey(0), 2)))
    s = jax.jit(w.reset)(jax.random.split(jax.random.PRNGKey(1), 2))
    s = jax.jit(w.step)(s, jnp.zeros((2, w.action_size)))
    assert "term/probe" in s.metrics
    assert float(s.metrics["custom_reward"].sum()) == 2.0
