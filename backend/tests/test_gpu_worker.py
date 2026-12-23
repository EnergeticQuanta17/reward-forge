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


@pytest.fixture
def jnp_clip_compat(monkeypatch):
    """Playground 0.2.0's LeapCubeReorient / PandaRobotiqPushCube call ``jnp.clip(x, a_max=...)`` which the installed JAX
    rejects (``a_min`` / ``a_max`` were removed). Shim it for these tests; the worker needs the same shim to run them."""
    import jax.numpy as jnp
    orig = jnp.clip

    def clip(x, *args, a_min=None, a_max=None, **kw):
        if a_min is not None or a_max is not None:
            kw.setdefault("min", a_min)
            kw.setdefault("max", a_max)
        return orig(x, *args, **kw)
    monkeypatch.setattr(jnp, "clip", clip)


def _data(state):
    return state.pipeline_state if hasattr(state, "pipeline_state") else state.data


def _rollout(env_id, n_steps=3, seed=0):
    """(env, mj_model, dt, [states]) after reset + n_steps random-action steps (CPU)."""
    import jax.numpy as jnp
    env, m, dt, _, _ = E.load_base_env(env_id)
    st = jax.jit(env.reset)(jax.random.PRNGKey(seed))
    step = jax.jit(env.step)
    rng = np.random.RandomState(seed)
    states, actions = [st], []
    for _ in range(n_steps):
        a = jnp.asarray(rng.uniform(-1, 1, env.action_size), jnp.float32)
        st = step(st, a)
        states.append(st)
        actions.append(a)
    return env, m, dt, states, actions


def _extract(env_id):
    env, m, dt, _, _ = E.load_base_env(env_id)
    st = env.reset(jax.random.PRNGKey(0))
    data = _data(st)
    return build_extractor(env_id, m)(data, data, st.info, dt)


NEEDS_CLIP_COMPAT = ("Playground-LeapCubeReorient", "Playground-PandaRobotiqPushCube")


def test_every_gpu_env_has_a_schema():
    """All 64 catalog envs (10 Brax + 54 MuJoCo Playground 0.2.0) and our own envs are forge-supported."""
    from mujoco_playground import registry
    from gpu_worker.custom_envs import PPO as CUSTOM_ENVS
    custom = {"Playground-" + n for n in CUSTOM_ENVS}
    stock = ({"Playground-" + n for n in registry.ALL_ENVS} | set(E.BRAX_NAMES)) - custom
    assert len(stock) == 64 and set(SCHEMA_ENV_IDS) == stock | custom
    for env_id in SCHEMA_ENV_IDS:
        schema = get_schema(env_id, "mjx")
        assert schema is not None and schema.variables and schema.describe()
        for v in schema.variables.values():
            assert v.units is not None and len(v.description) > 10, (env_id, v.name)


@pytest.mark.parametrize("env_id", SCHEMA_ENV_IDS)
def test_extractor_and_reward_for_every_env(env_id, request):
    """build -> reset -> step x3 on CPU; jitted extractor output == schema (names, shapes, finite); a reward expression
    over several state names compiles, runs through the RewardInjector and equals the same expression on the extractor."""
    import jax.numpy as jnp
    if env_id in NEEDS_CLIP_COMPAT:
        request.getfixturevalue("jnp_clip_compat")
    from gpu_worker.reward import make_reward_injector
    env, m, dt, states, actions = _rollout(env_id)
    schema = get_schema(env_id, "mjx")
    ex = build_extractor(env_id, m)
    out = jax.jit(lambda d, p, i: ex(d, p, i, dt))(_data(states[-1]), _data(states[-2]), states[-1].info)
    assert set(out) == set(schema.variables), (set(out) ^ set(schema.variables))
    for name, var in schema.variables.items():
        assert tuple(np.shape(out[name])) == var.shape, (env_id, name, np.shape(out[name]), var.shape)
        assert np.all(np.isfinite(np.asarray(out[name]))), (env_id, name)

    # sample reward: a scalar + a vector element (+ a second vector element when there is one) + action / t
    scal = [n for n, v in schema.variables.items() if not v.is_vector]
    vec = [(n, v) for n, v in schema.variables.items() if v.is_vector]
    expr = (f'state["{scal[0]}"] - 0.1 * state["{vec[0][0]}"][0] + 0.01 * action[0] - 0.001 * t' if scal and vec else
            f'state["{scal[0]}"] + 0.01 * action[0]' if scal else f'state["{vec[0][0]}"][0] - 0.001 * t')
    if len(vec) > 1:
        expr += f' + 0.05 * state["{vec[-1][0]}"][{vec[-1][1].shape[0] - 1}]'
    spec = {"mode": "add", "scale": "none", "terms": [{"name": "t1", "expression": expr, "weight": 2.0},
                                      {"name": "t2", "expression": f'abs(state["{(scal or [vec[0][0]])[0]}"][0])'
                                       if not scal else f'abs(state["{scal[-1]}"])', "weight": 1.0}]}
    w = make_reward_injector(env, env_id=env_id, mj_model=m, dt=dt, reward_spec=spec)
    s0 = jax.jit(w.reset)(jax.random.PRNGKey(0))
    step = jax.jit(w.step)
    s1 = step(s0, actions[0])
    s2 = step(s1, actions[1])
    for s in (s1, s2):
        assert np.isfinite(float(s.reward)) and np.isfinite(float(s.metrics["custom_reward"]))
        assert np.isfinite(float(s.metrics["term/t1"])) and np.isfinite(float(s.metrics["term/t2"]))
    # the injected term equals the expression evaluated on the extractor output of the stepped state
    o = ex(_data(s2), _data(s1), s2.info, dt)
    val = lambda n, i=None: float(o[n] if i is None else o[n][i])   # noqa: E731
    exp = (val(scal[0]) - 0.1 * val(vec[0][0], 0) + 0.01 * float(actions[1][0]) - 0.001 * 2.0 if scal and vec else
           val(scal[0]) + 0.01 * float(actions[1][0]) if scal else val(vec[0][0], 0) - 0.001 * 2.0)
    if len(vec) > 1:
        exp += 0.05 * val(vec[-1][0], vec[-1][1].shape[0] - 1)
    assert float(s2.metrics["term/t1"]) == pytest.approx(2.0 * exp, rel=2e-3, abs=2e-3)


# ---------------------------------------------------------------- semantics spot checks (scripted states)
def _forward(env, data):
    from mujoco import mjx
    return mjx.forward(env.mjx_model, data)


def test_legged_velocity_and_orientation_conventions():
    """Go1: heading +90 deg with world velocity +y is FORWARD motion (base_lin_vel[0] > 0); yaw rate sign; gravity."""
    import jax.numpy as jnp
    env, m, dt, _, _ = E.load_base_env("Playground-Go1JoystickFlatTerrain")
    st = env.reset(jax.random.PRNGKey(0))
    ex = build_extractor("Playground-Go1JoystickFlatTerrain", m)
    d = _data(st)
    c = float(np.cos(np.pi / 4))
    qpos = d.qpos.at[3:7].set(jnp.array([c, 0.0, 0.0, c]))                 # yaw = +90 deg: facing world +y
    qvel = d.qvel.at[0:6].set(jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.7]))   # moving along world +y, turning left
    out = ex(_forward(env, d.replace(qpos=qpos, qvel=qvel)), None, st.info, dt)
    np.testing.assert_allclose(out["base_lin_vel"], [1.0, 0.0, 0.0], atol=1e-5)    # forward positive
    np.testing.assert_allclose(out["world_lin_vel"], [0.0, 1.0, 0.0], atol=1e-6)
    assert float(out["base_ang_vel"][2]) == pytest.approx(0.7)                         # yaw rate positive = left turn
    assert float(out["yaw"]) == pytest.approx(np.pi / 2, abs=1e-5)
    np.testing.assert_allclose(out["forward_vec"], [0.0, 1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(out["gravity_body"], [0.0, 0.0, -1.0], atol=1e-5)
    assert float(out["up_z"]) == pytest.approx(1.0, abs=1e-6)
    # moving backwards / sideways flips the right components
    qvel2 = d.qvel.at[0:3].set(jnp.array([0.0, -1.0, 0.0]))
    assert float(ex(d.replace(qpos=qpos, qvel=qvel2), None, st.info, dt)["base_lin_vel"][0]) < 0
    # pitched nose-up 90 deg: forward_vec points up, up_z ~ 0
    s2 = np.sin(np.pi / 4)
    q_up = d.qpos.at[3:7].set(jnp.array([s2, 0.0, -s2, 0.0]))                         # rotation about -y by 90 deg
    o2 = ex(d.replace(qpos=q_up), None, st.info, dt)
    assert float(o2["forward_vec"][2]) == pytest.approx(1.0, abs=1e-5) and abs(float(o2["up_z"])) < 1e-5


@pytest.mark.parametrize("env_id,tol_lin", [("Playground-SpotFlatTerrainJoystick", 0.1), ("Playground-T1JoystickFlatTerrain", 0.1),
                                            ("Playground-Op3Joystick", 0.1), ("Playground-BerkeleyHumanoidJoystickFlatTerrain", 0.1),
                                            ("Playground-Go1JoystickFlatTerrain", None), ("Playground-G1JoystickFlatTerrain", None)])
def test_legged_extractor_agrees_with_playground_sensors(env_id, tol_lin):
    """base-frame quantities of the family builder agree with the env's own IMU sensors on a perturbed (moving) state."""
    import jax.numpy as jnp
    from rewards.state_schema_mjx._core import sensor_slice
    env, m, dt, states, _ = _rollout(env_id, n_steps=6)
    d = _data(states[-1])
    out = build_extractor(env_id, m)(d, d, states[-1].info, dt)
    suf = "_pelvis" if "G1" in env_id else ""
    adr, _ = sensor_slice(m, "forwardvector" + suf)
    np.testing.assert_allclose(out["forward_vec"], d.sensordata[adr:adr + 3], atol=0.03)
    adr, _ = sensor_slice(m, "upvector" + suf)
    assert float(out["up_z"]) == pytest.approx(float(d.sensordata[adr + 2]), abs=0.03)
    if tol_lin:
        adr, _ = sensor_slice(m, "local_linvel" + suf)
        np.testing.assert_allclose(out["base_lin_vel"], d.sensordata[adr:adr + 3], atol=tol_lin)


def test_legged_feet_contact_and_height():
    import jax.numpy as jnp
    env_id = "Playground-Go1JoystickFlatTerrain"
    env, m, dt, _, _ = E.load_base_env(env_id)
    st = jax.jit(env.reset)(jax.random.PRNGKey(0))
    ex = build_extractor(env_id, m)
    d = _data(st)
    out = ex(d, d, st.info, dt)
    assert out["feet_contact"].shape == (4,) and float(out["feet_contact"].sum()) == 4.0   # standing on all four feet
    assert float(out["feet_height"].max()) < 0.06
    up = _forward(env, d.replace(qpos=d.qpos.at[2].set(1.0)))                              # dropped 0.5 m above the floor
    o2 = ex(up, None, st.info, dt)
    assert float(o2["feet_contact"].sum()) == 0.0 and float(o2["feet_height"].min()) > 0.4


def test_manipulation_goal_distances_move_with_the_object():
    import jax.numpy as jnp
    env_id = "Playground-PandaPickCube"
    env, m, dt, states, _ = _rollout(env_id, n_steps=1)    # (Panda's reset state has not been through mjx.forward yet)
    st = states[-1]
    ex = build_extractor(env_id, m)
    d = _data(st)
    o0 = ex(d, d, st.info, dt)
    tgt = np.asarray(st.info["target_pos"])
    np.testing.assert_allclose(o0["target_pos"], tgt)
    box0 = np.asarray(o0["box_pos"])
    mid = jnp.asarray(box0 + 0.5 * (tgt - box0))                                          # halfway to the goal
    d_mid = _forward(env, d.replace(qpos=d.qpos.at[9:12].set(mid)))
    o1 = ex(d_mid, None, st.info, dt)
    assert float(o1["box_to_target_dist"]) == pytest.approx(0.5 * float(o0["box_to_target_dist"]), rel=1e-3)
    assert float(o1["box_to_target_dist"]) < float(o0["box_to_target_dist"])
    np.testing.assert_allclose(o1["box_to_target"], tgt - np.asarray(mid), atol=1e-5)
    # gripper moved onto the cube -> gripper_to_box_dist shrinks; box_height follows z
    assert float(o1["box_height"]) == pytest.approx(float(mid[2]), abs=1e-5)
    assert float(o0["gripper_to_box_dist"]) > 0.02 and 0.0 <= float(o0["finger_pos"].min())


def test_cube_hand_goal_angle_and_cube_height(jnp_clip_compat):
    import jax.numpy as jnp
    env_id = "Playground-LeapCubeReorient"
    env, m, dt, states, _ = _rollout(env_id, n_steps=1)
    st = states[-1]
    ex = build_extractor(env_id, m)
    d = _data(st)
    goal = np.asarray(ex(d, d, st.info, dt)["goal_quat"])
    rot90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])                      # +90 deg about z
    def qmul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    cubeq = lambda q: _forward(env, d.replace(qpos=d.qpos.at[19:23].set(jnp.asarray(q))))      # noqa: E731
    on_goal = ex(cubeq(goal), None, st.info, dt)
    off90 = ex(cubeq(qmul(rot90, goal)), None, st.info, dt)
    assert float(on_goal["cube_goal_angle"]) < 1e-2
    assert float(off90["cube_goal_angle"]) == pytest.approx(np.pi / 2, abs=1e-2)
    lifted = ex(_forward(env, d.replace(qpos=d.qpos.at[18].add(0.05))), None, st.info, dt)
    assert float(lifted["cube_pos"][2]) == pytest.approx(float(on_goal["cube_pos"][2]) + 0.05, abs=1e-3)
    assert float(lifted["cube_to_palm_dist"]) > float(on_goal["cube_to_palm_dist"])


def test_dm_control_angle_conventions():
    import jax.numpy as jnp
    acro, m, dt, _, _ = E.load_base_env("Playground-AcrobotSwingup")
    st = acro.reset(jax.random.PRNGKey(0))
    ex = build_extractor("Playground-AcrobotSwingup", m)
    d = _data(st)
    up = ex(_forward(acro, d.replace(qpos=jnp.zeros(2))), None, st.info, dt)
    down = ex(_forward(acro, d.replace(qpos=jnp.array([np.pi, 0.0]))), None, st.info, dt)
    assert float(up["tip_to_target_dist"]) < 1e-4 and float(up["tip_pos"][2]) == pytest.approx(4.0, abs=1e-4)
    np.testing.assert_allclose(up["arm_up"], [1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(down["arm_up"], [-1.0, -1.0], atol=1e-5)
    assert float(down["tip_to_target_dist"]) == pytest.approx(4.0, abs=1e-3)
    for name, sign in (("Playground-CartpoleBalance", 1.0), ("Playground-CartpoleSwingup", -1.0)):
        e, m2, dt2, _, _ = E.load_base_env(name)
        s2 = e.reset(jax.random.PRNGKey(0))
        o = build_extractor(name, m2)(_data(s2), None, s2.info, dt2)
        assert sign * float(o["pole_cos"]) > 0.99                   # balance starts upright, swing-up starts hanging down
        lean = build_extractor(name, m2)(_forward(e, _data(s2).replace(qpos=jnp.array([0.0, 0.3]))), None, s2.info, dt2)
        assert float(lean["pole_sin"]) > 0.29 and float(lean["pole_cos"]) == pytest.approx(np.cos(0.3), abs=1e-3)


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


def test_worker_evaluates_contract_fitness_on_the_gpu_env(tmp_path):
    """Envs without a Gymnasium twin used to be scored by the native return, ignoring the contract fitness."""
    from gpu_worker.evaluate import aggregate_fitness
    assert aggregate_fitness([1.0, 2.0, 6.0], "mean") == 3.0 and aggregate_fitness([1.0, 2.0, 6.0], "final") == 6.0
    assert aggregate_fitness([1.0, 2.0, 6.0], "sum") == 9.0 and aggregate_fitness([], "sum") == 0.0
    spec = _spec(tmp_path, reward=None, eval={"seeds": [1, 2], "horizon": 30, "video": False},
                 fitness={"per_step_expression": '1.0 + 0.0 * state["torso_z"]', "aggregate": "sum"})
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 0, proc.stderr[-2000:]
    r = json.loads((tmp_path / "out" / "result.json").read_text())
    fit = r["fitness"]
    assert fit["aggregate"] == "sum" and len(fit["episodes"]) == 2
    for e, ep in zip(fit["episodes"], r["eval"]["episodes"]):
        assert e["length"] == ep["length"] and e["fitness"] == pytest.approx(ep["length"], abs=1e-3)  # sum of 1.0/step
    assert fit["mean"] == pytest.approx(np.mean([e["fitness"] for e in fit["episodes"]]))


def test_worker_fitness_rollout_reports_milestone_funnel_and_exploit_checks(tmp_path):
    """Milestones / exploit checks ride in the fitness rollout as tiny-weight terms and never change the fitness."""
    ms = [{"name": "always", "description": "d", "expression": '1.0 + 0.0 * state["torso_z"]'},
          {"name": "never", "description": "d", "expression": '0.0 * state["torso_z"]'},
          {"name": "after", "description": "d", "expression": '1.0 + 0.0 * state["torso_z"]'}]
    xc = [{"name": "always_on", "description": "d", "expression": '1.0 + 0.0 * state["torso_z"]', "max_rate": 0.2}]
    spec = _spec(tmp_path, reward=None, eval={"seeds": [1, 2], "horizon": 30, "video": False},
                 fitness={"per_step_expression": '1.0 + 0.0 * state["torso_z"]', "aggregate": "sum",
                          "milestones": ms, "exploit_checks": xc})
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 0, proc.stderr[-2000:]
    fit = json.loads((tmp_path / "out" / "result.json").read_text())["fitness"]
    assert [m["reached_rate"] for m in fit["milestones"]] == [1.0, 0.0, 1.0]
    assert fit["funnel_depth_mean"] == pytest.approx(1 / 3, abs=1e-3)  # "after" does not count: "never" breaks the chain
    assert fit["milestones"][0]["time_fraction"] > 0 and fit["milestones"][1]["time_fraction"] == 0
    assert fit["exploit_checks"][0]["rate"] == 1.0
    for e in fit["episodes"]:
        assert e["fitness"] == pytest.approx(e["length"], abs=1e-3)   # fitness untouched by the extra terms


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


def test_clip_compat_shim_accepts_a_min_a_max():
    import jax.numpy as jnp
    from gpu_worker.common import install_brax_jax_shims
    install_brax_jax_shims()
    install_brax_jax_shims()   # idempotent
    x = jnp.array([-2.0, 0.5, 3.0])
    assert jnp.clip(x, a_min=-1.0, a_max=1.0).tolist() == [-1.0, 0.5, 1.0]
    assert jnp.clip(x, -1.0, 1.0).tolist() == [-1.0, 0.5, 1.0]
    assert jnp.clip(x, min=0.0).tolist() == [0.0, 0.5, 3.0]


# ---- step budget: Brax PPO rounds num_timesteps up to whole epochs ---------------------------------------------------

def test_trained_steps_matches_brax_rounding():
    # logged sweep: Playground CartpoleBalance defaults (1024*30*32, 10 resets, 8 evals) turned a 2M request into 68.8M
    assert E.trained_steps(2_000_000, 1024, 30, 32, 8, 10) == 68_812_800
    assert E.trained_steps(2_000_000, 256, 20, 32, 8, 10) == 11_468_800   # Go1 / H1 defaults
    assert E.trained_steps(2_000_000, 1024, 30, 32, 8, 0) == 6_881_280


@pytest.mark.parametrize("name", ["Playground-CartpoleBalance", "Playground-Go1JoystickFlatTerrain",
                                  "Playground-H1JoystickGaitTracking", "Playground-Go1Getup", "Brax-Walker2d",
                                  "Brax-Hopper", "Playground-AlohaSinglePegInsertion"])
@pytest.mark.parametrize("steps", [500_000, 2_000_000, 10_000_000])
def test_step_budget_honours_request(name, steps):
    cfg = E.default_ppo(name)
    kw = E.ppo_train_kwargs(cfg, num_timesteps=steps, num_envs=2048 if "Aloha" not in name else 1024, num_evals=8)
    b = kw["_meta"]["step_budget"]
    assert b["requested"] == steps and steps <= b["planned"] <= steps * (1 + E.STEP_OVERSHOOT_TOL) + 1
    assert b["planned"] == E.trained_steps(steps, kw["batch_size"], kw["unroll_length"], kw["num_minibatches"],
                                           kw["num_evals"], kw.get("num_resets_per_eval") or 0)
    # tuned learning hyperparameters are untouched
    for k in ("unroll_length", "num_minibatches", "num_updates_per_batch", "learning_rate", "discounting"):
        assert kw[k] == cfg[k]
    assert (kw["batch_size"] * kw["num_minibatches"]) % kw["num_envs"] == 0


def test_step_budget_untouched_without_explicit_budget():
    cfg = E.default_ppo("Playground-Go1JoystickFlatTerrain")
    kw = E.ppo_train_kwargs(cfg, num_envs=2048)
    assert kw["_meta"]["step_budget"]["changes"] == {} and kw["num_resets_per_eval"] == cfg["num_resets_per_eval"]


def test_contact_buffer_scaled_to_num_envs_and_warn_overflow_silenced():
    """Go1Getup's naconmax (30*8192) made Warp fail allocating 104 MB at 2048 envs (card nowhere near full);
    right-sizing it to the same contacts/env fixed it. The Warp 'solver iterations limit' printf is switched off."""
    assert E.contact_capacity_overrides("Go1Getup", 2048) == {"naconmax": 30 * 2048}
    assert E.contact_capacity_overrides("Go1Getup", 8192) == {} and E.contact_capacity_overrides("Go1Getup", 16384) == {}
    assert E.contact_capacity_overrides("CartpoleBalance", 64) == {}      # naconmax == 0: nothing to scale
    env, *_ = E.load_base_env("Playground-Go1Getup", num_envs=2048)
    assert env._config.naconmax == 30 * 2048
    env2, *_ = E.load_base_env("Playground-Go1Getup", num_envs=2048, config_overrides={"naconmax": 4096})
    assert env2._config.naconmax == 4096
    assert env.mjx_model.opt._impl.warn_overflow == 0
    assert E.silence_warp_overflow(object()) is False


# ---------------------------------------------------------------- full-horizon fitness / reward scale / command override
def test_fitness_full_horizon_penalises_early_termination():
    from gpu_worker.evaluate import aggregate_fitness_full_horizon as agg, termination_fill_value
    spec = {}
    # survivor: 10 steps of 1.0; faller: dies after 2 steps of 1.0 (horizon 10)
    assert agg([1.0] * 10, 10, False, "mean", spec) == pytest.approx(1.0)
    assert agg([1.0, 1.0], 10, True, "mean", spec) == pytest.approx(0.2)       # fill = min(1, 0) = 0
    assert agg([1.0, 1.0], 10, True, "sum", spec) == pytest.approx(2.0)
    # fill = min observed, capped at 0: falling steps scored -1 earlier continue at -1
    assert termination_fill_value([0.5, -1.0], spec) == -1.0
    assert agg([0.5, -1.0], 4, True, "mean", spec) == pytest.approx((0.5 - 1.0 - 2.0) / 4)
    assert agg([1.0, 1.0], 10, True, "mean", {"termination_value": -2.0}) == pytest.approx((2 - 16) / 10)
    assert agg([1.0, 3.0], 10, True, "final", spec) == 0.0 and agg([1.0, 3.0], 2, False, "final", spec) == 3.0
    assert agg([1.0, 3.0], 10, True, "max", spec) == 3.0 and agg([1.0, 3.0], 10, True, "min", spec) == 1.0


def test_reward_scale_dt_multiplies_custom_sum_in_add_and_replace():
    from gpu_worker.reward import make_reward_injector
    env, m, dt, _, _ = E.load_base_env("Brax-Hopper")
    terms = [{"name": "c", "expression": "3.0 + 0.0 * t", "weight": 2.0}]
    a = jnp_zeros = None
    import jax.numpy as jnp
    a = jnp.zeros(3)
    base = float(env.step(env.reset(jax.random.PRNGKey(0)), a).reward)
    for mode in ("add", "replace"):
        for scale, f in (("none", 1.0), ("dt", 0.5), ("auto", 1.0)):     # Brax: auto == none
            w = make_reward_injector(env, env_id="Brax-Hopper", mj_model=m, dt=0.5,
                                     reward_spec={"mode": mode, "scale": scale, "terms": terms})
            s1 = w.step(w.reset(jax.random.PRNGKey(0)), a)
            assert float(s1.metrics["term/c"]) == pytest.approx(6.0 * f)          # scaled contributions reported
            assert float(s1.metrics["custom_reward"]) == pytest.approx(6.0 * f)
            assert float(s1.reward) == pytest.approx(6.0 * f + (base if mode == "add" else 0.0), abs=1e-4)
    with pytest.raises(ValueError, match="scale"):
        make_reward_injector(env, env_id="Brax-Hopper", mj_model=m, dt=dt,
                             reward_spec={"scale": "bogus", "terms": terms})


def test_reward_scale_auto_is_dt_on_playground():
    from gpu_worker.reward import make_reward_injector
    env, m, dt, _, _ = E.load_base_env("Playground-Go1JoystickFlatTerrain")
    w = make_reward_injector(env, env_id="Playground-Go1JoystickFlatTerrain", mj_model=m, dt=dt,
                             reward_spec={"mode": "replace", "terms": [{"name": "c", "expression": "1.0 + 0.0 * t"}]})
    assert w.scale_factor == pytest.approx(0.02)
    w2 = make_reward_injector(env, env_id="Playground-Go1JoystickFlatTerrain", mj_model=m, dt=dt,
                              reward_spec={"mode": "replace", "scale": "none",
                                           "terms": [{"name": "c", "expression": "1.0 + 0.0 * t"}]})
    assert w2.scale_factor == 1.0


def test_command_override_is_constant_for_whole_episode():
    import jax.numpy as jnp
    from gpu_worker.command import apply_command_override
    env, m, dt, _, _ = E.load_base_env("Playground-Go1JoystickFlatTerrain")
    cmd = [-1.0, 0.0, 0.0]
    apply_command_override(env, cmd, "Playground-Go1JoystickFlatTerrain")
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    for seed in (0, 1):
        st = reset(jax.random.PRNGKey(seed))
        assert np.allclose(st.info["command"], cmd)
        assert np.allclose(np.asarray(st.obs["state"])[-3:], cmd)           # policy obs carries the override
        st = st.replace(info={**st.info, "steps_until_next_cmd": jnp.asarray(1)})   # force a resample next step
        for _ in range(4):
            st = step(st, jnp.zeros(env.action_size))
            assert np.allclose(st.info["command"], cmd)
            assert np.allclose(np.asarray(st.obs["state"])[-3:], cmd)


def test_command_override_rejects_unsupported_envs():
    from gpu_worker.command import apply_command_override, parse_command_override
    env, *_ = E.load_base_env("Brax-Hopper")
    with pytest.raises(ValueError, match="only supported for Playground joystick"):
        apply_command_override(env, [1, 0, 0], "Brax-Hopper")
    with pytest.raises(ValueError, match="3 entries"):
        parse_command_override([1, 2])
    assert parse_command_override(None) is None


def test_fitness_injector_is_never_dt_scaled_and_reports_full_horizon(tmp_path):
    spec = _spec(tmp_path, reward=None, eval={"seeds": [1, 2], "horizon": 30, "video": False},
                 fitness={"per_step_expression": '1.0 + 0.0 * state["torso_z"]', "aggregate": "mean"})
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 0, proc.stderr[-2000:]
    fit = json.loads((tmp_path / "out" / "result.json").read_text())["fitness"]
    assert fit["protocol"] == "full_horizon_with_termination_fill" and fit["horizon"] == 30
    for e in fit["episodes"]:                                              # 1.0 per live step, 0 afterwards
        assert e["fitness"] == pytest.approx(e["length"] / 30, abs=1e-3)


def test_worker_rejects_command_override_on_brax(tmp_path):
    proc = _run_worker(tmp_path, _spec(tmp_path, command_override=[1, 0, 0]))
    assert proc.returncode == 2


def test_worker_checkpoints_every_epoch_and_auto_resumes(tmp_path):
    spec = _spec(tmp_path, num_evals=4, total_timesteps=6000, keep_checkpoints=0,
                 eval={"seeds": [1], "horizon": 20, "video": False})
    proc = _run_worker(tmp_path, spec)
    assert proc.returncode == 0, proc.stderr[-2000:]
    ck = tmp_path / "out" / "ckpt"
    saved = sorted(ck.glob("params_step*.msgpack"))
    assert len(saved) == 3 and len([e for e in _events(proc) if e["type"] == "checkpoint"]) == 3
    latest = json.loads((ck / "latest.json").read_text())
    assert latest["params_path"] == str(saved[-1])
    # simulate a crash after the first epoch: point latest.json at the first checkpoint and rerun the same spec
    first = int(saved[0].stem.replace("params_step", ""))
    (ck / "latest.json").write_text(json.dumps({**latest, "step": first, "params_path": str(saved[0])}))
    (tmp_path / "out" / "result.json").unlink()
    proc2 = _run_worker(tmp_path, spec)
    assert proc2.returncode == 0, proc2.stderr[-2000:]
    ev = _events(proc2)
    assert any(e["type"] == "phase" and e.get("name") == "auto_resume" and e["from_step"] == first for e in ev)
    prog = [e for e in ev if e["type"] == "progress"]
    assert prog[0]["step"] == first and prog[-1]["step"] >= 6000
    r = json.loads((tmp_path / "out" / "result.json").read_text())
    assert r["training"]["resumed_from_step"] == first and r["training"]["timesteps_done"] >= 6000
    assert r["resume"]["auto"] is True
    # a different spec in the same dir must not resume from these checkpoints
    proc3 = _run_worker(tmp_path, {**spec, "seed": 1})
    assert proc3.returncode == 0, proc3.stderr[-2000:]
    assert any(e.get("name") == "auto_resume_skipped" for e in _events(proc3))


def test_contact_capacity_scales_naccdmax_with_naconmax():
    """PandaPickCubeOrientation sets naconmax == naccdmax; shrinking only naconmax made Warp refuse to build (job 453)."""
    pytest.importorskip("mujoco_playground")
    from gpu_worker.envs import contact_capacity_overrides
    o = contact_capacity_overrides("PandaPickCubeOrientation", 128)   # the small eval env
    assert o["naccdmax"] <= o["naconmax"]
    assert contact_capacity_overrides("PandaPickCubeOrientation", 10 ** 6) == {}
