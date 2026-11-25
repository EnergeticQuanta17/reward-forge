"""JAX worker plumbing tests. Run inside venv-jax on the CPU (skipped in the main venv, which has no JAX):

    JAX_PLATFORMS=cpu venv-jax/bin/python -m pytest tests/test_gpu_worker.py -q -p no:cacheprovider

Real-GPU runs are marked ``@pytest.mark.gpu`` and only run with RLSTUDIO_GPU_TESTS=1 (submit through gflow).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
pytest.importorskip("brax")
pytest.importorskip("mujoco_playground")

from gpu_worker import envs as E  # noqa: E402
from rewards.state_schema import get_schema  # noqa: E402
from rewards.state_schema_mjx import SCHEMA_ENV_IDS, build_extractor  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]


def _extract(env_id):
    env, m, dt, _, _ = E.load_base_env(env_id)
    st = env.reset(jax.random.PRNGKey(0))
    data = st.pipeline_state if hasattr(st, "pipeline_state") else st.data
    info = st.info
    return build_extractor(env_id, m)(data, data, info, dt)


@pytest.mark.parametrize("env_id", ["Brax-Hopper", "Brax-HalfCheetah", "Brax-Walker2d", "Brax-Ant", "Brax-Humanoid",
                                    "Playground-Go1JoystickFlatTerrain", "Playground-G1JoystickFlatTerrain",
                                    "Playground-CheetahRun", "Playground-WalkerWalk", "Playground-HumanoidWalk"])
def test_extractor_matches_schema(env_id):
    schema = get_schema(env_id, "mjx")
    assert schema is not None and env_id in SCHEMA_ENV_IDS
    out = _extract(env_id)
    assert set(out) == set(schema.variables), (set(out) ^ set(schema.variables))
    for name, var in schema.variables.items():
        assert tuple(np.shape(out[name])) == var.shape, (name, np.shape(out[name]), var.shape)
        assert np.all(np.isfinite(np.asarray(out[name])))


def test_hopper_extractor_values():
    out = _extract("Brax-Hopper")
    assert float(out["torso_z"]) == pytest.approx(1.25, abs=0.2)      # rootz ref = 1.25, like Gymnasium obs[0]
    assert abs(float(out["torso_pitch"])) < 0.2


def test_playground_registry_covers_all_groups():
    from mujoco_playground import registry
    assert len(registry.ALL_ENVS) == 54
    for name in ("Go1JoystickFlatTerrain", "CheetahRun", "LeapCubeReorient"):
        assert name in registry.ALL_ENVS


def test_default_ppo_playground_uses_published_config():
    cfg = E.default_ppo("Playground-Go1JoystickFlatTerrain")
    assert cfg["network_kwargs"]["policy_obs_key"] == "state"
    assert cfg["network_kwargs"]["value_obs_key"] == "privileged_state"
    assert "mujoco_playground.config" in cfg["source"]
    kw = E.ppo_train_kwargs(cfg, num_timesteps=1000, num_envs=64)
    assert kw["num_timesteps"] == 1000 and kw["num_envs"] == 64
    assert (kw["batch_size"] * kw["num_minibatches"]) % 64 == 0


@pytest.mark.parametrize("envs,bs,nm", [(4096, 2048, 32), (100, 256, 8), (16, 16, 2), (8192, 256, 32)])
def test_fix_batching_satisfies_brax_assertion(envs, bs, nm):
    assert (E.fix_batching(envs, bs, nm) * nm) % envs == 0


def test_reward_injector_semantics():
    """add/replace modes, weights, t / prev_obs / original_reward / state names, per-term metrics."""
    import jax.numpy as jnp
    from gpu_worker.reward import make_reward_injector
    env, m, dt, _, _ = E.load_base_env("Brax-Hopper")
    terms = [{"name": "tconst", "expression": "t", "weight": 2.0},
             {"name": "z", "expression": 'state["torso_z"]', "weight": 1.0},
             {"name": "dobs", "expression": "obs[0] - prev_obs[0]", "weight": 1.0},
             {"name": "bad", "expression": "1 / (t - t)", "weight": 5.0}]          # always an error -> contributes 0
    for mode in ("add", "replace"):
        w = make_reward_injector(env, env_id="Brax-Hopper", mj_model=m, dt=dt,
                                 reward_spec={"mode": mode, "terms": terms})
        s0 = w.reset(jax.random.PRNGKey(0))
        assert float(s0.metrics["custom_reward"]) == 0.0
        a = jnp.zeros(3)
        s1 = w.step(s0, a)
        base = env.step(env.reset(jax.random.PRNGKey(0)), a)
        z = float(s1.pipeline_state.xpos[1, 2])
        dobs = float(s1.obs[0] - s0.obs[0])                         # t==1 -> prev_obs is the reset obs
        expect_custom = 2.0 * 1.0 + z + dobs
        assert float(s1.metrics["term/tconst"]) == pytest.approx(2.0)
        assert float(s1.metrics["term/bad"]) == 0.0
        assert float(s1.metrics["custom_reward"]) == pytest.approx(expect_custom, abs=1e-4)
        assert float(s1.metrics["original_reward"]) == pytest.approx(float(base.reward), abs=1e-5)
        exp_total = expect_custom if mode == "replace" else float(base.reward) + expect_custom
        assert float(s1.reward) == pytest.approx(exp_total, abs=1e-4)
        s2 = w.step(s1, a)
        assert float(s2.metrics["term/tconst"]) == pytest.approx(4.0)  # t == 2
        assert float(s2.metrics["term/dobs"]) == pytest.approx(float(s2.obs[0] - s1.obs[0]), abs=1e-5)


def test_reward_injector_rejects_unknown_state_name():
    from gpu_worker.reward import make_reward_injector
    env, m, dt, _, _ = E.load_base_env("Brax-Hopper")
    with pytest.raises(ValueError, match="not a state variable"):
        make_reward_injector(env, env_id="Brax-Hopper", mj_model=m, dt=dt,
                             reward_spec={"terms": [{"name": "x", "expression": 'state["nope"]', "weight": 1}]})


def _spec(tmp_path, **kw):
    spec = {"env_id": "Brax-Hopper", "output_dir": str(tmp_path / "out"), "seed": 0, "total_timesteps": 4000,
            "num_envs": 16, "ppo": {"batch_size": 16, "num_minibatches": 2, "unroll_length": 5,
                                    "num_updates_per_batch": 1}, "num_evals": 2,
            "reward": {"mode": "add", "terms": [{"name": "height", "expression": 'state["torso_z"] - 1.0',
                                                 "weight": 0.5}]},
            "eval": {"seeds": [1, 2], "horizon": 40, "video": True}, "require_gpu": False}
    spec.update(kw)
    return spec


def _run_worker(tmp_path, spec, env=None):
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    e = {**os.environ, "PYTHONPATH": str(BACKEND), **(env or {})}
    return subprocess.run([sys.executable, "-m", "gpu_worker", str(p)], cwd=BACKEND, env=e, capture_output=True,
                          text=True, timeout=600)


def _events(proc):
    return [json.loads(l[len("RLS_EVENT "):]) for l in proc.stdout.splitlines() if l.startswith("RLS_EVENT ")]


def test_worker_end_to_end_cpu(tmp_path):
    proc = _run_worker(tmp_path, _spec(tmp_path))
    assert proc.returncode == 0, proc.stderr[-2000:]
    types = [e["type"] for e in _events(proc)]
    assert types[0] == "start" and "progress" in types and types[-1] == "result"
    out = tmp_path / "out"
    for name in ("result.json", "params.msgpack", "policy_numpy.npz", "eval_trace.npz", "eval.mp4"):
        assert (out / name).is_file(), name
    r = json.loads((out / "result.json").read_text())
    assert r["provenance"]["backend"] == "brax_mjx"
    assert r["provenance"]["float_precision"]["reward_terms"].startswith("float32")
    assert {"jax", "brax", "mujoco"} <= set(r["provenance"]["versions"])
    assert r["eval"]["seeds"] == [1, 2] and len(r["eval"]["episodes"]) == 2
    assert r["numpy_policy"]["max_abs_diff_vs_jax"] < 1e-4              # exported numpy MLP == JAX policy
    assert r["training"]["timesteps_done"] >= 4000 and r["training"]["steps_per_s"] > 0
    ep = r["eval"]["episodes"][0]
    assert ep["return_shaped"] == pytest.approx(ep["return_native"] + ep["term_sums"]["height"], abs=1e-2)
    tr = np.load(out / "eval_trace.npz")
    assert tr["qpos"].shape[0] == 41 and tr["qpos"].shape[1] == 2 and tr["obs"].shape[-1] == 11


def test_worker_eval_is_deterministic(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _run_worker(tmp_path / "a", _spec(tmp_path / "a"))
    b = _run_worker(tmp_path / "b", _spec(tmp_path / "b"))
    assert a.returncode == 0 and b.returncode == 0
    ra = json.loads((tmp_path / "a" / "out" / "result.json").read_text())
    rb = json.loads((tmp_path / "b" / "out" / "result.json").read_text())
    assert ra["eval"]["mean_return_native"] == pytest.approx(rb["eval"]["mean_return_native"], rel=1e-3)


def test_worker_default_reward_baseline_arm(tmp_path):
    proc = _run_worker(tmp_path, _spec(tmp_path, reward=None, eval={"seeds": [1], "horizon": 30, "video": False}))
    assert proc.returncode == 0, proc.stderr[-2000:]
    r = json.loads((tmp_path / "out" / "result.json").read_text())
    assert r["reward"]["mode"] == "default_env_reward"
    ep = r["eval"]["episodes"][0]
    assert ep["return_shaped"] == ep["return_native"]


def test_worker_refuses_cpu_when_gpu_required(tmp_path):
    proc = _run_worker(tmp_path, _spec(tmp_path, require_gpu=True))
    assert proc.returncode != 0
    ev = _events(proc)
    assert ev and ev[-1]["type"] == "error" and "cpu" in ev[-1]["message"].lower()
    assert not (tmp_path / "out" / "result.json").exists()


def test_worker_bad_expression_reports_error(tmp_path):
    spec = _spec(tmp_path, reward={"mode": "add", "terms": [{"name": "x", "expression": 'state["nope"]', "weight": 1}]})
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 2
    assert _events(proc)[-1]["type"] == "error"


@pytest.mark.gpu
def test_gpu_hopper_short_run(tmp_path):
    """Needs the real GPU: RLSTUDIO_GPU_TESTS=1, submitted through gflow."""
    spec = _spec(tmp_path, require_gpu=True, total_timesteps=200_000, num_envs=1024,
                 ppo={"batch_size": 512, "num_minibatches": 16})
    proc = _run_worker(tmp_path, spec, env={"JAX_PLATFORMS": ""})
    assert proc.returncode == 0, proc.stderr[-2000:]
    r = json.loads((tmp_path / "out" / "result.json").read_text())
    assert "cuda" in r["provenance"]["gpu"]["device"].lower() or r["provenance"]["gpu"]["platform"] in ("gpu", "cuda")
