"""Reward expressions as DATA: compile a reward (list of terms) to a fixed-size integer program that one jitted
JAX interpreter runs. New rewards need no recompilation, and many rewards run side by side under vmap.

Same grammar as rewards/expression.py minus obs/prev_obs/info/original_reward, plus exp/tanh (LLMs reach for them).
Difference from compile_jax: an arithmetic error (x/0, sqrt(-1)) gives a non-finite value, and a TERM whose final value
is non-finite contributes 0; an error in an untaken branch is ignored (same as compile_jax).
"""
from __future__ import annotations

import ast
import math
from typing import Dict, List, Tuple

import numpy as np

# feature layout: the Go1 Footstand mjx schema, then action, then t
VARS: List[Tuple[str, int]] = [
    ("torso_x", 0), ("torso_y", 0), ("torso_z", 0), ("base_quat", 4), ("up_z", 0), ("gravity_body", 3),
    ("forward_vec", 3), ("yaw", 0), ("world_lin_vel", 3), ("base_lin_vel", 3), ("base_ang_vel", 3),
    ("joint_pos", 12), ("joint_vel", 12), ("feet_pos", 12), ("feet_height", 4), ("feet_contact", 4), ("head_z", 0)]
OFF: Dict[str, Tuple[int, int]] = {}
_o = 0
for _n, _k in VARS:
    OFF[_n] = (_o, _k)
    _o += max(_k, 1)
OFF["action"] = (_o, 12)
_o += 12
OFF["t"] = (_o, 0)
NF = _o + 1
NC, NI = 64, 144            # constants, instructions
OPS = ["nop", "add", "sub", "mul", "div", "pow", "min", "max", "abs", "sqrt", "sin", "cos", "exp", "tanh",
       "lt", "le", "eq", "not", "sel", "acc"]
OP = {n: i for i, n in enumerate(OPS)}


class RewardError(ValueError):
    pass


class _C:
    def __init__(self):
        self.ins: List[Tuple[int, int, int, int]] = []
        self.consts: Dict[float, int] = {}

    def k(self, v: float) -> int:
        v = float(v)
        if not math.isfinite(v) or abs(v) > 1e6:
            raise RewardError("constant out of range")
        if v not in self.consts:
            if len(self.consts) >= NC:
                raise RewardError("too many constants")
            self.consts[v] = len(self.consts)
        return NF + self.consts[v]

    def op(self, name, a=0, b=0, c=0) -> int:
        if len(self.ins) >= NI:
            raise RewardError("reward too long")
        self.ins.append((OP[name], a, b, c))
        return NF + NC + len(self.ins) - 1

    def fold(self, node):
        """float value of a constant sub-expression, else None"""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self.fold(node.operand)
            return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
        return None

    def ref(self, node):
        idx = None
        base = node
        if isinstance(base, ast.Subscript):
            iv = self.fold(base.slice)
            if iv is not None:
                idx, base = int(iv), base.value
        name = None
        if isinstance(base, ast.Name):
            name = base.id
        elif (isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name) and base.value.id == "state"
              and isinstance(base.slice, ast.Constant) and isinstance(base.slice.value, str)):
            name = base.slice.value
        if name is None:
            return None
        if name not in OFF:
            raise RewardError(f"unknown variable {name}")
        o, n = OFF[name]
        if n == 0:
            if idx is not None:
                raise RewardError(f"{name} is a scalar")
            return o
        if idx is None:
            raise RewardError(f"{name} needs an index")
        if not -n <= idx < n:
            raise RewardError(f"{name}[{idx}] out of range")
        return o + idx % n

    def e(self, n) -> int:
        v = self.fold(n)
        if v is not None:
            return self.k(v)
        if isinstance(n, (ast.Name, ast.Subscript)):
            r = self.ref(n)
            if r is None:
                raise RewardError("bad variable reference")
            return r
        if isinstance(n, ast.BinOp):
            m = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow"}.get(type(n.op))
            if m is None:
                raise RewardError("operator not allowed")
            if m == "pow":
                p = self.fold(n.right)
                if p is None or abs(p) > 8:
                    raise RewardError("exponent must be a small constant")
                if p == 2:
                    a = self.e(n.left)
                    return self.op("mul", a, a)
            return self.op(m, self.e(n.left), self.e(n.right))
        if isinstance(n, ast.UnaryOp):
            a = self.e(n.operand)
            if isinstance(n.op, ast.Not):
                return self.op("not", a)
            return self.op("sub", self.k(0), a) if isinstance(n.op, ast.USub) else a
        if isinstance(n, ast.Compare):
            left, acc = self.e(n.left), None
            for o, r in zip(n.ops, n.comparators):
                r = self.e(r)
                t = type(o)
                if t is ast.Lt: x = self.op("lt", left, r)
                elif t is ast.Gt: x = self.op("lt", r, left)
                elif t is ast.LtE: x = self.op("le", left, r)
                elif t is ast.GtE: x = self.op("le", r, left)
                elif t is ast.Eq: x = self.op("eq", left, r)
                elif t is ast.NotEq: x = self.op("not", self.op("eq", left, r))
                else: raise RewardError("comparison not allowed")
                acc = x if acc is None else self.op("mul", acc, x)
                left = r
            return acc
        if isinstance(n, ast.BoolOp):
            a = self.e(n.values[0])
            for v in n.values[1:]:
                b = self.e(v)
                a = self.op("sel", a, b, a) if isinstance(n.op, ast.And) else self.op("sel", a, a, b)
            return a
        if isinstance(n, ast.IfExp):
            return self.op("sel", self.e(n.test), self.e(n.body), self.e(n.orelse))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            f, args = n.func.id, [self.e(a) for a in n.args]
            if f in ("abs", "sqrt", "sin", "cos", "exp", "tanh") and len(args) == 1:
                return self.op(f, args[0])
            if f in ("min", "max") and 2 <= len(args) <= 8:
                a = args[0]
                for b in args[1:]:
                    a = self.op(f, a, b)
                return a
            if f == "clip" and len(args) == 3:
                return self.op("min", self.op("max", args[0], args[1]), args[2])
            raise RewardError(f"function {f} not allowed")
        raise RewardError(f"{type(n).__name__} not allowed")


def compile_reward(terms: List[Dict], scale: float = 0.02) -> Dict[str, np.ndarray]:
    if not terms or len(terms) > 10:
        raise RewardError("need 1-10 terms")
    c = _C()
    for t in terms:
        if not isinstance(t.get("expression"), str) or len(t["expression"]) > 1000:
            raise RewardError("bad expression")
        try:
            tree = ast.parse(t["expression"].strip(), mode="eval")
        except (SyntaxError, RecursionError, ValueError) as ex:
            raise RewardError("syntax error") from ex
        r = c.e(tree.body)
        w = float(t.get("weight", 1.0))
        c.op("acc", r, c.k(w))
    code = np.zeros((NI, 4), np.int32)
    code[:len(c.ins)] = c.ins
    consts = np.zeros(NC, np.float32)
    for v, i in c.consts.items():
        consts[i] = v
    return {"code": code, "consts": consts, "scale": np.float32(scale)}


def run_vm(code, consts, scale, feats):
    """feats [B, NF] -> reward [B] (one program)."""
    import jax
    import jax.numpy as jnp
    B = feats.shape[0]
    regs = jnp.concatenate([feats.T, jnp.broadcast_to(consts[:, None], (NC, B)), jnp.zeros((NI, B))], 0)

    def body(carry, x):
        regs, acc = carry
        ins, i = x
        a, b, c = regs[ins[1]], regs[ins[2]], regs[ins[3]]
        f = lambda m: m.astype(jnp.float32)
        outs = jnp.stack([jnp.zeros_like(a), a + b, a - b, a * b, a / b, jnp.power(a, b), jnp.minimum(a, b),
                          jnp.maximum(a, b), jnp.abs(a), jnp.sqrt(a), jnp.sin(a), jnp.cos(a),
                          jnp.exp(jnp.minimum(a, 50.0)), jnp.tanh(a), f(a < b), f(a <= b), f(a == b), f(a == 0),
                          jnp.where(a != 0, b, c), a * b])
        r = outs[ins[0]]
        acc = acc + jnp.where(ins[0] == OP["acc"], jnp.where(jnp.isfinite(r), r, 0.0), 0.0)
        return (regs.at[NF + NC + i].set(r), acc), None

    (_, acc), _ = jax.lax.scan(body, (regs, jnp.zeros(B)), (code, jnp.arange(NI)))
    return jnp.clip(acc * scale, -100.0, 100.0)
