"""Differential tests: interpreter (rewards/expression.py) vs compile_jax on real transitions.

Skipped when jax is not installed. Fuzz volume: RL_FUZZ_N expressions per environment
(default 300, i.e. 3300 across the 11 MuJoCo schemas).
"""
import json
import math
import os
import random
import re
import sqlite3
import zlib
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

gym = pytest.importorskip("gymnasium")
pytest.importorskip("mujoco")

from rewards.compile_jax import compile_jax  # noqa: E402
from rewards.derived_info import add_derived_info  # noqa: E402
from rewards.expression import evaluate_expression, parse_expression  # noqa: E402
from rewards.state_schema import get_schema, registered_envs  # noqa: E402

ENVS = ["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Ant-v5", "Humanoid-v5", "HumanoidStandup-v5",
        "Swimmer-v5", "InvertedPendulum-v5", "InvertedDoublePendulum-v5", "Reacher-v5", "Pusher-v5"]
STEPS = int(os.environ.get("RL_DIFF_STEPS", "400"))
FUZZ_N = int(os.environ.get("RL_FUZZ_N", "300"))
ATOL = 1e-5
REPO = Path(__file__).resolve().parents[2]

_RECORDINGS = {}
MAX_DIFF = {"value": 0.0}


# ----------------------------------------------------------------------------- recordings
def record(env_id, steps=STEPS, seed=0):
    if env_id in _RECORDINGS:
        return _RECORDINGS[env_id]
    env = gym.make(env_id)
    schema = get_schema(env_id)
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    prev = obs
    rows = []
    t = 0
    for _ in range(steps):
        action = env.action_space.sample()
        nxt, reward, term, trunc, info = env.step(action)
        t += 1
        info = dict(info)
        add_derived_info(env, info)
        info = {k: float(v) for k, v in info.items() if isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v))}
        rows.append({
            "obs": np.asarray(nxt, dtype=np.float64).reshape(-1), "prev_obs": np.asarray(prev, dtype=np.float64).reshape(-1),
            "action": np.asarray(action, dtype=np.float64).reshape(-1), "original_reward": float(reward), "t": float(t),
            "info": info, "state": schema.extract(nxt, info),
        })
        prev = nxt
        if term or trunc:
            nxt, _ = env.reset()
            prev, t = nxt, 0
    env.close()
    keys = set.intersection(*[set(r["info"]) for r in rows])
    batch = {
        "obs": np.stack([r["obs"] for r in rows]), "prev_obs": np.stack([r["prev_obs"] for r in rows]),
        "action": np.stack([r["action"] for r in rows]),
        "t": np.array([r["t"] for r in rows]), "original_reward": np.array([r["original_reward"] for r in rows]),
        "info": {k: np.array([r["info"][k] for r in rows]) for k in sorted(keys)},
        "state": {k: np.stack([np.asarray(r["state"][k]) for r in rows]) for k in schema.names()
                  if all(k in r["state"] for r in rows)},
    }
    for r in rows:   # interpreter sees the same info keys the jax batch has
        r["info"] = {k: r["info"][k] for k in keys}
    _RECORDINGS[env_id] = (rows, batch)
    return rows, batch


def interp(expr, rows):
    tree = parse_expression(expr)
    vals, errs = np.zeros(len(rows)), np.zeros(len(rows), dtype=bool)
    for i, ctx in enumerate(rows):
        try:
            vals[i] = evaluate_expression(tree, ctx)
        except ValueError:
            errs[i] = True
    return vals, errs


def assert_same(expr, rows, got_vals, got_errs, ref=None):
    ref_vals, ref_errs = ref if ref is not None else interp(expr, rows)
    got_vals, got_errs = np.asarray(got_vals), np.asarray(got_errs)
    bad = np.nonzero(ref_errs != got_errs)[0]
    assert bad.size == 0, f"error-flag mismatch for {expr!r} at steps {bad[:5]}: interp={ref_errs[bad[:5]]} jax={got_errs[bad[:5]]}"
    ok = ~ref_errs
    if ok.any():
        diff = np.abs(ref_vals[ok] - got_vals[ok])
        scale = np.maximum(1.0, np.abs(ref_vals[ok]))
        MAX_DIFF["value"] = max(MAX_DIFF["value"], float(np.max(diff / scale)))
        assert np.all(diff <= ATOL * scale), f"value mismatch for {expr!r}: max diff {diff.max()}"


def run_jax(expr, batch, schema, mode="eager"):
    f = compile_jax(expr, schema=schema)
    ctx = jax.tree_util.tree_map(jnp.asarray, batch)
    if mode == "eager":
        vals, errs = f.checked(ctx)
    elif mode == "jit":
        vals, errs = jax.jit(f.checked)(ctx)
    else:
        vals, errs = jax.jit(jax.vmap(f.checked))(ctx)
    masked = f(ctx)
    assert np.all(np.asarray(masked)[np.asarray(errs)] == 0.0)
    np.testing.assert_allclose(np.asarray(masked), np.where(np.asarray(errs), 0.0, np.asarray(vals)), rtol=1e-12, atol=1e-12)
    return vals, errs


# ----------------------------------------------------------------------------- hand written
HAND = [
    "1.0", "0", "True", "False", "t", "original_reward", "-original_reward", "+t",
    "obs[0]", "prev_obs[0]", "action[0]", "obs[0] - prev_obs[0]", "obs[1] * action[0] + 0.5",
    "obs[0] / obs[1]", "1 / (obs[0] - obs[0])", "obs[0] / 0", "(obs[0] - obs[0]) / (obs[1] - obs[1])",
    "obs[1] ** 2", "obs[1] ** 3", "obs[1] ** -2", "obs[1] ** -1", "obs[1] ** 0", "obs[1] ** 0.5", "obs[1] ** -0.5",
    "obs[1] ** 8", "obs[1] ** -8", "abs(obs[0]) ** 0.5", "(obs[0] - obs[0]) ** -1", "1e300 ** 2", "(obs[0] * 1e200) ** 2",
    "abs(obs[0])", "min(obs[0], obs[1])", "max(obs[0], obs[1], action[0])", "min(1, 2, 3, obs[0], 5, 6, 7, 8)",
    "clip(obs[0], -0.5, 0.5)", "clip(obs[0], 0.5, -0.5)", "clip(t, 0, 1)",
    "sqrt(abs(obs[0]))", "sqrt(obs[0])", "sqrt(-1)", "sqrt(0)", "sin(obs[0])", "cos(obs[1])", "sin(obs[0]) ** 2 + cos(obs[0]) ** 2",
    "obs[0] < obs[1]", "obs[0] <= obs[0]", "obs[0] > 0", "obs[0] >= 0", "obs[0] == obs[0]", "obs[0] != obs[0]", "obs[0] != obs[1]",
    "0 < obs[0] < 1", "-1 < obs[0] < 1 < t", "obs[0] < obs[1] < 1 / 0", "1 > 2 > 1 / 0", "-5 < obs[0] < 5 < 1 / 0",
    "obs[0] > 0 and obs[1] > 0", "obs[0] > 0 or obs[1] > 0", "obs[0] > 0 and 1 / 0", "obs[0] > -1e9 or 1 / 0",
    "obs[0] > 0 or obs[1] > 0 or obs[0] * obs[1] > 0", "not obs[0]", "not (obs[0] > 0)", "not not obs[0]",
    "1 if obs[0] > 0 else -1", "obs[0] if obs[1] > 0 else 1 / 0", "(1 / 0) if obs[0] > 0 else obs[1]",
    "obs[0] if obs[0] > 0 else (obs[1] if obs[1] > 0 else 0.0)", "(obs[0] > 0) + (obs[1] > 0)", "(obs[0] > 0) * 5.0",
    "True and 3", "0 or 2", "obs[0] and 1", "obs[0] or 0",
    "obs[9999]", "prev_obs[9999]", "action[9999]", "info[\"nope\"]", "state[\"nope\"]", "obs[0] if t > 0 else obs[9999]",
    "min(obs[0], 1 / 0)", "max(1e308 * 10, 0)", "1e308 * 10", "1e308 * 10 - 1e308 * 10", "(1e308 * 10) > 5", "t if (1e308 * 10 - 1e308 * 10) else 7",
    "sqrt(1e308 * 10)", "sin(1e308 * 10)", "cos(1e308 * 10)", "min(1e308 * 10 - 1e308 * 10, 1)", "max(1, 1e308 * 10 - 1e308 * 10)",
    "(1e308 * 10 - 1e308 * 10) == (1e308 * 10 - 1e308 * 10)", "1e308 * 10 - 1e308 * 10", "clip(1e308 * 10 - 1e308 * 10, 0, 1)",
    "min(2, 1e308 * 10 - 1e308 * 10, 3)", "(-8.0) ** 0.5", "(-8.0) ** 3", "(-8.0) ** -3", "abs(-4.0 ** 0.5)",
    "100 * (obs[0] - prev_obs[0]) - 0.05 * (action[0] ** 2) + (1 if obs[1] > -0.2 else -1)",
]


def hand_for(env_id):
    schema = get_schema(env_id)
    out = list(HAND)
    for var in schema.variables.values():
        if var.is_vector:
            out += [f'state["{var.name}"][0]', f'state["{var.name}"][{var.shape[0] - 1}]',
                    f'abs(state["{var.name}"][0]) + state["{var.name}"][{var.shape[0] - 1}] ** 2']
        else:
            out += [f'state["{var.name}"]', f'clip(state["{var.name}"], -1, 1) - 0.1 * state["{var.name}"] ** 2']
    return out


class _NoValidate:  # hand-written list deliberately includes invalid state names / indices
    pass


@pytest.mark.parametrize("env_id", ENVS)
def test_hand_written_expressions(env_id):
    rows, batch = record(env_id)
    schema = get_schema(env_id)
    for expr in hand_for(env_id):
        if expr == 'state["nope"]':
            with pytest.raises(ValueError):
                compile_jax(expr, schema=schema)
            expr_schema = None
        else:
            expr_schema = schema
        ref = interp(expr, rows)
        vals, errs = run_jax(expr, batch, expr_schema, mode="jit")
        assert_same(expr, rows, vals, errs, ref)
        vals, errs = run_jax(expr, batch, expr_schema, mode="vmap")   # per-example under vmap
        assert_same(expr, rows, vals, errs, ref)


# ----------------------------------------------------------------------------- fuzz
CONSTS = ["0", "1", "2", "0.5", "-1", "3.25", "0.001", "10", "-0.75", "True", "False", "100.0", "1e-9"]
EXPONENTS = ["-3", "-2", "-1", "-0.5", "0", "0.5", "1", "2", "3", "1.5", "4", "-0.25", "7.5"]
CMPS = ["<", "<=", ">", ">=", "==", "!="]


class Fuzzer:
    def __init__(self, rng, env_id, batch):
        self.rng = rng
        self.schema = get_schema(env_id)
        self.obs_dim = batch["obs"].shape[1]
        self.act_dim = batch["action"].shape[1]
        self.info_keys = list(batch["info"])
        self.state_leaves = []
        for var in self.schema.variables.values():
            if var.name not in batch["state"]:
                continue
            if var.is_vector:
                self.state_leaves += [f'state["{var.name}"][{i}]' for i in range(var.shape[0])]
            else:
                self.state_leaves.append(f'state["{var.name}"]')

    def leaf(self):
        r = self.rng.random()
        if r < 0.22:
            return self.rng.choice(CONSTS)
        if r < 0.40:
            return f"obs[{self.rng.randrange(self.obs_dim + (1 if self.rng.random() < 0.01 else 0))}]"
        if r < 0.48:
            return f"prev_obs[{self.rng.randrange(self.obs_dim)}]"
        if r < 0.58:
            return f"action[{self.rng.randrange(self.act_dim)}]"
        if r < 0.68 and self.info_keys:
            return f'info["{self.rng.choice(self.info_keys)}"]'
        if r < 0.90 and self.state_leaves:
            return self.rng.choice(self.state_leaves)
        return self.rng.choice(["t", "original_reward"])

    def gen(self, depth):
        rng = self.rng
        if depth <= 0 or rng.random() < 0.18:
            return self.leaf()
        k = rng.random()
        d = depth - 1
        if k < 0.34:
            return f"({self.gen(d)} {rng.choice('+-*/')} {self.gen(d)})"
        if k < 0.40:
            return f"({self.gen(d)} ** {rng.choice(EXPONENTS)})" if rng.random() < 0.8 else f"({self.gen(d)} ** ({rng.choice(EXPONENTS)}))"
        if k < 0.46:
            return f"({rng.choice(['-', '+'])}{self.gen(d)})"
        if k < 0.52:
            return f"(not {self.gen(d)})"
        if k < 0.64:
            fn = rng.choice(["abs", "sqrt", "sin", "cos"])
            return f"{fn}({self.gen(d)})"
        if k < 0.72:
            fn = rng.choice(["min", "max"])
            return f"{fn}({', '.join(self.gen(d) for _ in range(rng.randint(2, 4)))})"
        if k < 0.77:
            return f"clip({self.gen(d)}, {self.gen(d)}, {self.gen(d)})"
        if k < 0.87:
            n = rng.choice([1, 1, 2, 3])
            parts = [self.gen(d)]
            for _ in range(n):
                parts += [rng.choice(CMPS), self.gen(d)]
            return "(" + " ".join(parts) + ")"
        if k < 0.93:
            op = rng.choice([" and ", " or "])
            return "(" + op.join(self.gen(d) for _ in range(rng.randint(2, 3))) + ")"
        return f"({self.gen(d)} if {self.gen(d)} else {self.gen(d)})"

    def expr(self):
        for _ in range(50):
            e = self.gen(self.rng.randint(1, 4))
            try:
                parse_expression(e)
                return e
            except ValueError:
                continue
        return "1.0"


@pytest.mark.parametrize("env_id", ENVS)
def test_fuzzed_expressions(env_id):
    rows, batch = record(env_id, steps=min(STEPS, 150))
    fuzzer = Fuzzer(random.Random(zlib.crc32(env_id.encode())), env_id, batch)
    schema = get_schema(env_id)
    n_err_exprs = 0
    for n in range(FUZZ_N):
        expr = fuzzer.expr()
        ref = interp(expr, rows)
        n_err_exprs += bool(ref[1].any())
        mode = "jit" if n % 10 == 0 else "eager"
        vals, errs = run_jax(expr, batch, schema, mode=mode)
        assert_same(expr, rows, vals, errs, ref)
        if n % 25 == 0:
            vals, errs = run_jax(expr, batch, schema, mode="vmap")
            assert_same(expr, rows, vals, errs, ref)
    # the fuzzer must actually reach error paths, otherwise parity of the error flag is untested
    assert n_err_exprs > 0


# ----------------------------------------------------------------------------- stored expressions
def stored_expressions():
    found = set()

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("expression", "per_step_expression") and isinstance(v, str):
                    found.add(v)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    roots = [REPO / "backend" / "forge" / "fixtures", REPO / "e2e" / "fixtures"]
    for root in roots:
        for path in root.rglob("*.json") if root.exists() else []:
            try:
                walk(json.loads(path.read_text()))
            except Exception:
                pass
    for db in list(REPO.rglob("forge.db"))[:5]:
        if "venv" in db.parts:
            continue
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            for (table,) in con.execute("select name from sqlite_master where type='table'"):
                for row in con.execute(f'select * from "{table}"'):
                    for cell in row:
                        if isinstance(cell, str) and ("expression" in cell) and cell.lstrip()[:1] in "{[":
                            try:
                                walk(json.loads(cell))
                            except Exception:
                                pass
            con.close()
        except Exception:
            pass
    ok = set()
    for e in found:
        try:
            parse_expression(e)
            ok.add(e)
        except ValueError:
            pass
    return sorted(ok)


@pytest.mark.parametrize("env_id", ENVS)
def test_stored_forge_expressions(env_id):
    exprs = stored_expressions()
    if not exprs:
        pytest.skip("no stored forge expressions found")
    rows, batch = record(env_id, steps=min(STEPS, 150))
    for expr in exprs:
        ref = interp(expr, rows)
        vals, errs = run_jax(expr, batch, None, mode="jit")
        assert_same(expr, rows, vals, errs, ref)


def test_stored_expression_count_report():
    print(f"stored forge/fixture expressions found: {len(stored_expressions())}")


# ----------------------------------------------------------------------------- batching / vmap
def test_vmap_over_large_batch_matches_loop():
    env_id = "Hopper-v5"
    rows, batch = record(env_id)
    schema = get_schema(env_id)
    expr = ('1.0 * clip(state["forward_vel"], -2, 5) - 0.1 * sqrt(abs(state["joint_pos"][1])) '
            '+ (0.5 if state["torso_z"] > 0.8 and abs(state["torso_pitch"]) < 0.4 else -0.5) - 0.001 * action[0] ** 2')
    f = compile_jax(expr, schema=schema)
    ctx = jax.tree_util.tree_map(jnp.asarray, batch)
    vals = jax.jit(jax.vmap(f))(ctx)
    ref, errs = interp(expr, rows)
    assert not errs.any()
    np.testing.assert_allclose(np.asarray(vals), ref, atol=ATOL)
    # nested batch dims (envs x time) go through the same function unchanged
    two = jax.tree_util.tree_map(lambda a: a[: (a.shape[0] // 2) * 2].reshape((2, -1) + a.shape[1:]), ctx)
    np.testing.assert_allclose(np.asarray(f(two)).reshape(-1), ref[: (len(ref) // 2) * 2], atol=ATOL)


def test_float32_agrees_to_single_precision():
    rows, batch = record("Hopper-v5")
    expr = 'state["torso_z"] * 2 - abs(state["forward_vel"]) + sin(obs[2]) ** 2'
    f = compile_jax(expr, dtype=jnp.float32)
    ctx = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), batch)
    vals = np.asarray(f(ctx))
    ref, _ = interp(expr, rows)
    np.testing.assert_allclose(vals, ref, rtol=1e-4, atol=1e-4)


def test_compile_requires_valid_state_names():
    schema = get_schema("Hopper-v5")
    for bad in ['state["bogus"]', 'state["joint_pos"]', 'state["torso_z"][0]', 'state["joint_pos"][3]']:
        with pytest.raises(ValueError):
            compile_jax(bad, schema=schema)
    assert callable(compile_jax('state["joint_pos"][2] + state["torso_z"]', schema=schema))


def test_all_mujoco_envs_have_schemas():
    assert set(ENVS) <= set(registered_envs())


def test_report_max_diff():
    print(f"max relative-or-absolute diff observed: {MAX_DIFF['value']:.3e}")
