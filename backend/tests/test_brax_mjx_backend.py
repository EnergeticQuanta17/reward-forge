"""Main-venv tests for the ``mjx`` trainer backend (no JAX here): worker subprocess mocked by a fake worker script,
plus one real CPU round trip through venv-jax (skipped when venv-jax is missing)."""
import json
import os
import stat
import sys
import textwrap
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from forge.gpu_lock import GPULock, GPULockTimeout
from training.backends import brax_mjx as bm
from training.trainer_backends import gpu_twin_of, is_gpu_env, resolve_trainer_backend

FAKE = textwrap.dedent('''
    import json, os, sys, time
    spec = json.load(open(sys.argv[-1]))
    mode = spec.get("_fake", "ok")
    def ev(t, **k):
        print("RLS_EVENT " + json.dumps({"type": t, **k}), flush=True)
    print("some library noise on stdout", flush=True)
    ev("start", env_id=spec["env_id"])
    if mode == "error":
        ev("error", message="boom", code="exception"); sys.exit(2)
    if mode == "nogpu":
        ev("error", message="GPU required but JAX only sees cpu", code="no_gpu"); sys.exit(3)
    if mode == "crash":
        sys.stderr.write("segfault-ish"); sys.exit(139)
    for i in (1, 2, 3):
        ev("progress", step=i * 1000, total_steps=3000, progress=i / 3, elapsed_s=i, eta_s=3 - i, eval_reward=float(i), sps=1e5)
        time.sleep(float(spec.get("_sleep", 0)))
    out = spec["output_dir"]
    open(os.path.join(out, "policy_numpy.npz"), "wb").write(b"x")
    result = {"ok": True, "env_id": spec["env_id"], "reward": spec["reward"],
              "training": {"wall_clock_s": 3.0, "steps_per_s": 1000},
              "eval": {"seeds": spec["eval"]["seeds"], "mean_return_native": 5.0, "mean_return_shaped": 6.0,
                       "episodes": [{"seed": s, "return_native": 5.0, "return_shaped": 6.0, "length": 10,
                                     "terminated": False, "term_sums": {"t": 1.0}} for s in spec["eval"]["seeds"]]},
              "artifacts": {"policy_numpy": os.path.join(out, "policy_numpy.npz")},
              "provenance": {"backend": "brax_mjx", "gpu": {"device": "cuda:0"}, "num_envs": spec.get("num_envs", 1)}}
    json.dump(result, open(os.path.join(out, "result.json"), "w"))
    ev("result", path=os.path.join(out, "result.json"))
''')


@pytest.fixture
def fake_python(tmp_path, monkeypatch):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE)
    py = tmp_path / "fakepy"
    py.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("RLSTUDIO_JAX_PYTHON", str(py))
    monkeypatch.setenv("FORGE_GPU_LOCK_PATH", str(tmp_path / "gpu.lock"))
    return py


def _policy(base_mode="add"):
    rule = SimpleNamespace(id="r1", name="alive", condition="Expression", expression='state["torso_z"]', reward=0.5)
    return SimpleNamespace(rules=[rule], base_reward_mode=base_mode)


def _train(tmp_path, **kw):
    return bm.BraxMJXBackend().train(environment_id="Brax-Hopper", total_timesteps=3000, seed=1,
                                     output_dir=str(tmp_path / "run"), **kw)


def test_backend_selection_and_catalog_ids():
    assert is_gpu_env("Brax-Hopper") and is_gpu_env("Playground-CheetahRun") and not is_gpu_env("Hopper-v5")
    assert gpu_twin_of("Hopper-v5") == "Brax-Hopper" and gpu_twin_of("CartPole-v1") is None
    assert bm.resolve_gpu_env_id("Hopper-v5") == "Brax-Hopper"
    assert bm.resolve_gpu_env_id("Playground-Go1JoystickFlatTerrain") == "Playground-Go1JoystickFlatTerrain"
    with pytest.raises(bm.GPUBackendError):
        bm.resolve_gpu_env_id("CartPole-v1")
    assert resolve_trainer_backend("brax_mjx") == "mjx"
    assert bm.BraxMJXBackend().supports("Hopper-v5", "PPO") and not bm.BraxMJXBackend().supports("Hopper-v5", "SAC")


def test_reward_spec_from_policy_maps_terms_and_mode():
    assert bm.reward_spec_from_policy(None) is None
    spec = bm.reward_spec_from_policy(_policy("replace"))
    assert spec == {"mode": "replace", "terms": [{"name": "alive", "expression": 'state["torso_z"]', "weight": 0.5}]}
    bad = SimpleNamespace(rules=[SimpleNamespace(id="x", name="x", condition="Goes Above", expression="", reward=1)],
                          base_reward_mode="add")
    with pytest.raises(ValueError, match="expression rules only"):
        bm.reward_spec_from_policy(bad)


def test_train_streams_progress_and_collects_artifacts(fake_python, tmp_path):
    msgs = []
    res = _train(tmp_path, reward_policy=_policy(), compute={"num_envs": 64, "ppo": {"batch_size": 8}},
                 progress_callback=msgs.append, session_id="s1")
    assert len(msgs) == 3
    last = json.loads(msgs[-1])
    assert last["type"] == "training_update"
    d = last["data"]
    assert d["session_id"] == "s1" and d["backend"] == "mjx" and d["progress_percentage"] == 100.0
    assert d["average_reward"] == 3.0 and d["best_reward"] == 3.0 and d["steps_per_second"] == 1e5
    spec = json.loads((tmp_path / "run" / "job_spec.json").read_text())
    assert spec["env_id"] == "Brax-Hopper" and spec["num_envs"] == 64 and spec["ppo"] == {"batch_size": 8}
    assert spec["reward"]["terms"][0]["weight"] == 0.5 and spec["require_gpu"] is True
    assert res["checkpoint_path"].endswith("policy_numpy.npz") and res["gpu_env_id"] == "Brax-Hopper"
    assert res["episode_terms"][0]["original_reward"] == 5.0
    assert res["training_compute"]["trainer_backend"] == "mjx"
    assert "library noise" in (tmp_path / "run" / "worker.log").read_text()


def test_gymnasium_twin_id_is_trained_on_its_brax_twin(fake_python, tmp_path):
    res = bm.BraxMJXBackend().train(environment_id="Hopper-v5", total_timesteps=3000, output_dir=str(tmp_path / "r"))
    assert res["gpu_env_id"] == "Brax-Hopper"


def test_worker_error_is_raised_with_message_never_cpu_fallback(fake_python, tmp_path):
    for mode, text in (("error", "boom"), ("nogpu", "GPU required"), ("crash", "139")):
        out = tmp_path / mode
        with pytest.raises(bm.GPUBackendError, match=text):
            bm.run_worker({**bm.build_job_spec(gpu_env_id="Brax-Hopper", reward_spec=None, total_timesteps=1, seed=0,
                                               output_dir=str(out)), "_fake": mode})


def test_missing_venv_fails_clearly(monkeypatch, tmp_path):
    monkeypatch.setenv("RLSTUDIO_JAX_PYTHON", str(tmp_path / "nope" / "python"))
    assert not bm.jax_venv_available()
    with pytest.raises(bm.GPUBackendUnavailable, match="never falls back to CPU"):
        _train(tmp_path, compute={"gpu_lock": False})


def test_gpu_lock_is_exclusive_while_training_and_released_after(fake_python, tmp_path, monkeypatch):
    seen = {}

    def during(_msg):
        if "blocked" not in seen:
            try:
                GPULock().acquire(shared=False, timeout=0.2, what="vlm")
                seen["blocked"] = False
            except GPULockTimeout:
                seen["blocked"] = True
            try:
                GPULock().acquire(shared=True, timeout=0.2, what="other trainer")
                seen["shared_blocked"] = False
            except GPULockTimeout:
                seen["shared_blocked"] = True

    _train(tmp_path, progress_callback=during)
    assert seen == {"blocked": True, "shared_blocked": True}
    lock = GPULock().acquire(shared=False, timeout=1, what="after")       # released when training ended
    lock.release()


def test_lock_released_when_worker_fails(fake_python, tmp_path):
    spec_dir = tmp_path / "f"
    orig = bm.run_worker
    bm.run_worker = lambda spec, **kw: orig({**spec, "_fake": "error"}, **kw)
    try:
        with pytest.raises(bm.GPUBackendError, match="boom"):
            bm.BraxMJXBackend().train(environment_id="Brax-Hopper", total_timesteps=1, output_dir=str(spec_dir))
    finally:
        bm.run_worker = orig
    GPULock().acquire(shared=False, timeout=1).release()


def test_cancel_and_timeout_terminate_the_worker(fake_python, tmp_path):
    spec = {**bm.build_job_spec(gpu_env_id="Brax-Hopper", reward_spec=None, total_timesteps=1, seed=0,
                                output_dir=str(tmp_path / "c")), "_sleep": 5}
    with pytest.raises(bm.GPUBackendError, match="timed out"):
        bm.run_worker(spec, timeout_s=1.5)
    cancel = threading.Event()
    threading.Timer(1.0, cancel.set).start()
    spec["output_dir"] = str(tmp_path / "c2")
    with pytest.raises(bm.GPUBackendError, match="cancelled"):
        bm.run_worker(spec, cancel=cancel)


def test_non_ppo_rejected(fake_python, tmp_path):
    with pytest.raises(bm.GPUBackendError, match="PPO only"):
        bm.BraxMJXBackend().train(environment_id="Brax-Hopper", algorithm="SAC", total_timesteps=1)


# ---------------------------------------------------------------- numpy policy + twin parity
def _random_policy_npz(path, obs_dim=11, act=3, shift=None):
    rng = np.random.default_rng(0)
    arrays = {"obs_mean": rng.normal(size=obs_dim).astype(np.float32), "obs_std": np.ones(obs_dim, np.float32) * 2,
              "W0": rng.normal(size=(obs_dim, 8)).astype(np.float32), "b0": np.zeros(8, np.float32),
              "W1": rng.normal(size=(8, 2 * act)).astype(np.float32), "b1": np.zeros(2 * act, np.float32)}
    meta = {"layers": 2, "action_size": act, "gym_obs_shift": shift or {}}
    np.savez(path, meta_json=np.array(json.dumps(meta)), **arrays)
    return arrays


def test_numpy_policy_matches_reference_forward(tmp_path):
    from training.backends.numpy_policy import NumpyMLPPolicy
    a = _random_policy_npz(tmp_path / "p.npz")
    pol = NumpyMLPPolicy.load(tmp_path / "p.npz")
    obs = np.random.default_rng(1).normal(size=(5, 11))
    act, _ = pol.predict(obs, deterministic=True)
    x = (obs - a["obs_mean"]) / a["obs_std"]
    h = x @ a["W0"] + a["b0"]
    h = h / (1 + np.exp(-h))
    ref = np.tanh((h @ a["W1"] + a["b1"])[:, :3])
    assert act.shape == (5, 3) and np.allclose(act, ref, atol=1e-5)


def test_numpy_policy_applies_twin_obs_shift(tmp_path):
    from training.backends.numpy_policy import NumpyMLPPolicy
    _random_policy_npz(tmp_path / "p.npz", shift={"0": 1.25})
    pol = NumpyMLPPolicy.load(tmp_path / "p.npz")
    base = NumpyMLPPolicy.load(tmp_path / "p.npz")
    base.shift[:] = 0
    obs = np.zeros(11)
    obs2 = obs.copy()
    obs2[0] = 1.25
    assert np.allclose(pol.predict(obs2)[0], base.predict(obs)[0])


def test_parity_check_hopper_roundtrip(tmp_path):
    """A trace built from the Gymnasium env itself (with the Brax height convention) must pass parity;
    a wrong observation must fail with a reason, not silently pass."""
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("mujoco")
    from training.backends.numpy_policy import check_obs_parity
    env = gym.make("Hopper-v5")
    obs0, _ = env.reset(seed=0)
    u = env.unwrapped
    qpos, qvel, obs, xpos1 = [], [], [], []
    o = obs0
    for _ in range(20):
        brax_qpos = u.data.qpos.copy()
        brax_qpos[1] -= 1.25                       # Brax convention: rootz relative to start
        o_brax = np.asarray(u._get_obs()).copy()           # Brax obs already uses the absolute height
        qpos.append(brax_qpos); qvel.append(u.data.qvel.copy()); obs.append(o_brax); xpos1.append(u.data.xpos[1].copy())
        o, *_ = env.step(env.action_space.sample())
    arr = lambda x: np.asarray(x, np.float32)[:, None]
    np.savez(tmp_path / "t.npz", qpos=arr(qpos), qvel=arr(qvel), obs=arr(obs), xpos1=arr(xpos1),
             length=np.array([20]))
    ok = check_obs_parity(tmp_path / "t.npz", "Hopper-v5", tol=1e-2)
    assert ok["ok"] and ok["max_abs_diff"] < 1e-2 and ok["max_abs_torso_xpos_diff"] < 1e-2
    bad_obs = arr(obs)
    bad_obs[:, :, 3] += 0.5
    np.savez(tmp_path / "bad.npz", qpos=arr(qpos), qvel=arr(qvel), obs=bad_obs, xpos1=arr(xpos1), length=np.array([20]))
    bad = check_obs_parity(tmp_path / "bad.npz", "Hopper-v5")
    assert not bad["ok"] and "observation mismatch" in bad["reason"]
    wrong_env = check_obs_parity(tmp_path / "t.npz", "Humanoid-v5")
    assert not wrong_env["ok"] and "mismatch" in wrong_env["reason"]


# ---------------------------------------------------------------- catalog
def test_gpu_env_catalog_configs():
    import glob
    from pathlib import Path
    root = Path(bm.BACKEND_DIR) / "configs" / "environments"
    cfgs = [json.loads(Path(p).read_text()) for p in glob.glob(str(root / "*.json"))]
    gpu = [c for c in cfgs if c.get("gpu")]
    by = {}
    for c in gpu:
        by[c["gpu_backend"]["group"]] = by.get(c["gpu_backend"]["group"], 0) + 1
    assert by == {"brax": 10, "locomotion": 19, "manipulation": 10, "dm_control_suite": 25}
    for c in gpu:
        assert c["backend"] == "mjx" and c["category"] == "mujoco_gpu" and c["id"].startswith(("Brax-", "Playground-"))
        assert c["gpu_backend"]["vram_estimate_mb"] and "expected_wall_clock" in c["gpu_backend"]
    by_id = {c["id"]: c for c in gpu}
    for env_id in ("Brax-Hopper", "Brax-Ant", "Playground-Go1JoystickFlatTerrain", "Playground-CheetahRun"):
        assert by_id[env_id]["forge"]["supported"] is True
    assert all(c["forge"]["supported"] is True and c["forge"]["stateVariables"] for c in gpu)   # all 64 are forge-ready
    assert "cube_goal_angle" in [v["name"] for v in by_id["Playground-LeapCubeReorient"]["forge"]["stateVariables"]]
    assert by_id["Brax-Hopper"]["gpu_backend"]["gymnasium_twin"] == "Hopper-v5"
    # measured numbers only for benchmarked envs
    assert by_id["Playground-Go1JoystickFlatTerrain"]["gpu_backend"]["benchmark"]["env_steps_per_s"] == 222268
    assert "benchmark" not in by_id["Playground-CartpoleBalance"]["gpu_backend"]
    # Gymnasium configs untouched
    assert {"Hopper-v5", "CartPole-v1"} <= {c["id"] for c in cfgs}


def test_mjx_schemas_registered_and_validate_expressions():
    from rewards.expression import parse_expression
    from rewards.state_schema import get_schema
    from rewards.state_schema_mjx import SCHEMA_ENV_IDS
    from pathlib import Path
    from gpu_worker.custom_envs import PPO as CUSTOM_ENVS
    # every catalog GPU env (10 Brax + 54 Playground) and every env of our own has a state schema
    root = Path(bm.BACKEND_DIR) / "configs" / "environments"
    catalog = {c["id"] for c in (json.loads(p.read_text()) for p in root.glob("*.json")) if c.get("gpu")}
    custom = {f"Playground-{name}" for name in CUSTOM_ENVS}
    assert len(catalog) == 64 and set(SCHEMA_ENV_IDS) == catalog | custom
    s = get_schema("Brax-Hopper")          # GPU ids resolve to the mjx schema from the default lookup
    assert s is not None and s.backend == "mjx"
    assert s.validate_tree(parse_expression('state["forward_vel"] - 0.1 * state["joint_vel"][1]')) == []
    assert s.validate_tree(parse_expression('state["nope"]'))
    assert get_schema("Playground-Go1JoystickFlatTerrain").names().count("command") == 1


# ---------------------------------------------------------------- real worker on CPU through the main-venv backend
@pytest.mark.slow
@pytest.mark.skipif(not bm.jax_venv_available(), reason="venv-jax not installed")
def test_real_worker_cpu_roundtrip_with_twin_eval(tmp_path, monkeypatch):
    monkeypatch.delenv("RLSTUDIO_JAX_PYTHON", raising=False)
    compute = {"num_envs": 16, "gpu_lock": False, "require_gpu": False, "env": {"JAX_PLATFORMS": "cpu"},
               "ppo": {"batch_size": 16, "num_minibatches": 2, "unroll_length": 5, "num_updates_per_batch": 1}}
    msgs = []
    res = bm.BraxMJXBackend().train(environment_id="Hopper-v5", reward_policy=_policy(), total_timesteps=3000, seed=0,
                                    compute=compute, output_dir=str(tmp_path / "r"), progress_callback=msgs.append,
                                    num_evals=2, eval_seeds=[1, 2], eval_horizon=60, video=False, timeout_s=600)
    assert msgs and res["result"]["provenance"]["backend"] == "brax_mjx"
    assert res["result"]["numpy_policy"]["max_abs_diff_vs_jax"] < 1e-4
    tw = bm.twin_evaluation(res, "Hopper-v5", seeds=[1, 2], max_steps=60)
    assert tw["available"], tw
    assert tw["parity"]["max_abs_diff"] < 1e-2 and len(tw["evaluation"]["episodes"]) == 2


# ---- worker.log hardening (GPU printf spam filled a 29 GB disk) ----------------------------------------------------

def test_bounded_log_collapses_alternating_repeats(tmp_path):
    log = bm.BoundedLog(tmp_path / "w.log")
    a = "solver iterations limit reached - please increase iterations beyond 1"
    b = "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS"
    for _ in range(50_000):
        log.write(a)
        log.write(b)
    log.write("real line")
    log.close()
    text = (tmp_path / "w.log").read_text()
    assert text.count("solver iterations limit reached") == 2
    assert "[repeated 49999 times]" in text and "real line" in text
    assert len(text) < 1000


def test_bounded_log_caps_size_and_survives_write_errors(tmp_path):
    log = bm.BoundedLog(tmp_path / "w.log", max_bytes=2000)
    for i in range(500):
        log.write(f"unique line {i} " + "x" * 20)
    log.close()
    text = (tmp_path / "w.log").read_text()
    assert len(text) < 2400 and "truncated" in text and log.truncated and log.dropped_lines > 0

    class Full:
        def write(self, *_):
            raise OSError(28, "No space left on device")

        def flush(self): ...

        def close(self): ...

    log2 = bm.BoundedLog(tmp_path / "w2.log")
    log2._fh = Full()
    log2.write("a")
    log2.write("b")           # must not raise
    log2.close()
    assert log2.io_error and "No space" in log2.io_error and "b" in log2.tail()


def test_run_worker_spam_stays_small_and_failure_tail_kept(fake_python, tmp_path, monkeypatch):
    spam = tmp_path / "spam_worker.py"
    spam.write_text(textwrap.dedent('''
        import sys
        for i in range(20000):
            print("solver iterations limit reached - please increase iterations beyond 1", flush=True)
            sys.stderr.write("To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS\\n")
        sys.stderr.write("final words before dying\\n"); sys.exit(139)
    '''))
    py = tmp_path / "spampy"
    py.write_text(f'#!/bin/sh\nexec {sys.executable} {spam} "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("RLSTUDIO_JAX_PYTHON", str(py))
    with pytest.raises(bm.GPUBackendError, match="final words before dying"):
        _train(tmp_path, compute={"gpu_lock": False})
    assert (tmp_path / "run" / "worker.log").stat().st_size < 5000
