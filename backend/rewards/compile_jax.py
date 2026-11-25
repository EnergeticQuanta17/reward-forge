"""Compile a reward expression to a jit/vmap-compatible JAX function.

The compiler walks the SAME validated AST that ``expression.evaluate_expression`` walks
(``parse_expression`` is reused; there is no second grammar) and emits ``jax.numpy`` ops.

Semantics contract
------------------
The interpreter is a scalar Python evaluator in which any arithmetic problem raises
(``ZeroDivisionError``, ``math.sqrt`` domain error, ``OverflowError`` from ``**``, a missing
variable, a non-finite final result) and the caller (``CustomRewardWrapper``) treats the
whole term as an *error* worth 0.0 (counted in ``term_errors``). JAX cannot raise inside a
traced program, so the compiled function tracks an **error flag** next to every value:

* ``f(ctx)``          -> value with errored elements replaced by 0.0
                         (what ``CustomRewardWrapper`` contributes for a failed term).
* ``f.checked(ctx)``  -> ``(value, error)``; ``error`` is True exactly where the interpreter
                         would raise ``ValueError``. The differential tests assert this.

The error flag follows Python's *short-circuit* evaluation: an error in the untaken branch
of ``a if c else b``, in a later operand of ``and``/``or`` once the result is decided, or in
a later link of a chained comparison, does NOT raise in the interpreter and does not set the
flag here either.

Every node is carried as a float (booleans are 1.0/0.0, truthiness is ``!= 0``, NaN is
truthy, like Python). ``min``/``max``/``clip`` replicate Python's builtin comparison order so
NaN behaves identically. Use ``jax_enable_x64`` when you need bit-level agreement with the
float64 interpreter; in float32 results agree to float32 precision.

Context (``ctx``) layout; every leaf may carry arbitrary leading batch dimensions::

    obs, prev_obs, action : array [..., D]       (indexed on the last axis)
    info                  : {key: array [...]}
    state                 : {name: array [...]}  scalar variable
                            {name: array [..., n]} vector variable (indexed ``[i]``)
    t, original_reward    : array [...]

JAX is imported lazily so the main backend (no JAX installed) can import this package.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Callable, Dict, Optional, Tuple

from .expression import _COMPARE, parse_expression, state_ref


def _jnp():
    import jax.numpy as jnp  # lazy: the main backend venv has no jax
    return jnp


# --- error-flag helpers (flags are Python bools when static, jnp bool arrays when traced) ---
def _or(a, b):
    if a is False:
        return b
    if b is False:
        return a
    if a is True or b is True:
        return True
    return _jnp().logical_or(a, b)


def _and(a, b):
    if a is False or b is False:
        return False
    if a is True:
        return b
    if b is True:
        return a
    return _jnp().logical_and(a, b)


def compile_jax(expression, schema=None, dtype=None) -> Callable[[Dict[str, Any]], Any]:
    """Compile ``expression`` (string or parsed AST) to ``f(ctx) -> value``.

    ``schema`` (optional ``StateSchema``) validates ``state[...]`` names/shapes at compile
    time and raises ``ValueError`` like the validator does. ``dtype`` forces the float dtype;
    default is JAX's default float (float64 when ``jax_enable_x64`` is on, else float32).
    The returned function has ``.checked(ctx) -> (value, error)`` and ``.expression``.
    """
    tree = expression if isinstance(expression, ast.AST) else parse_expression(expression)
    if schema is not None:
        errors = schema.validate_tree(tree)
        if errors:
            raise ValueError("; ".join(errors))

    def checked(ctx):
        jnp = _jnp()
        fdt = dtype or jnp.result_type(float)

        def const(x):
            return jnp.asarray(x, dtype=fdt)

        def truthy(v):
            return v != 0

        def tofloat(b):
            return jnp.where(b, const(1.0), const(0.0))

        def lookup_array(name):
            arr = ctx.get(name) if isinstance(ctx, dict) else None
            return None if arr is None else jnp.asarray(arr, dtype=fdt)

        def pow_node(base, exponent):
            (bv, be) = base
            err = be
            if exponent == 0:
                return jnp.ones_like(bv), err   # x ** 0 == 1 even for NaN
            if exponent == math.floor(exponent):
                import jax
                result = jax.lax.integer_pow(bv, int(exponent))
                if exponent < 0:
                    err = _or(err, bv == 0)
                    result = jnp.where(bv == 0, const(0.0), result)
            else:
                domain = jnp.isfinite(bv) & (bv < 0)       # complex result in Python -> error
                err = _or(err, domain)
                result = jnp.power(jnp.where(domain, const(1.0), bv), const(exponent))
            # Finite base overflowing to +-inf raises OverflowError in Python.
            err = _or(err, jnp.isfinite(bv) & jnp.isinf(result))
            return result, err

        def visit(node) -> Tuple[Any, Any]:
            if isinstance(node, ast.Constant):
                return const(float(node.value)), False
            if isinstance(node, ast.Name):
                arr = lookup_array(node.id)
                if arr is None:
                    return const(0.0), True
                return arr, False
            if isinstance(node, ast.Subscript):
                ref = state_ref(node)
                if ref is not None:
                    name, index = ref
                    state = ctx.get("state") if isinstance(ctx, dict) else None
                    if not isinstance(state, dict) or name not in state:
                        return const(0.0), True
                    arr = jnp.asarray(state[name], dtype=fdt)
                    if index is None:
                        return arr, False
                    if index >= arr.shape[-1]:
                        return const(0.0), True
                    return arr[..., index], False
                base = node.value.id
                if base == "info":
                    info = ctx.get("info") if isinstance(ctx, dict) else None
                    if not isinstance(info, dict) or node.slice.value not in info:
                        return const(0.0), True
                    return jnp.asarray(info[node.slice.value], dtype=fdt), False
                arr = lookup_array(base)
                index = node.slice.value
                if arr is None or arr.ndim == 0 or index >= arr.shape[-1]:
                    return const(0.0), True
                return arr[..., index], False
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Pow):
                    exp = node.right
                    value = exp.value if isinstance(exp, ast.Constant) else -exp.operand.value
                    return pow_node(visit(node.left), float(value))
                (a, ea), (b, eb) = visit(node.left), visit(node.right)
                err = _or(ea, eb)
                if isinstance(node.op, ast.Add):
                    return a + b, err
                if isinstance(node.op, ast.Sub):
                    return a - b, err
                if isinstance(node.op, ast.Mult):
                    return a * b, err
                if isinstance(node.op, ast.Div):
                    zero = b == 0                        # ZeroDivisionError in Python
                    return a / jnp.where(zero, const(1.0), b), _or(err, zero)
                raise ValueError("Unsupported formula.")
            if isinstance(node, ast.UnaryOp):
                v, e = visit(node.operand)
                if isinstance(node.op, ast.USub):
                    return -v, e
                if isinstance(node.op, ast.UAdd):
                    return v, e
                return tofloat(~truthy(v)), e
            if isinstance(node, ast.Call):
                name = node.func.id
                args = [visit(arg) for arg in node.args]
                err = False
                for _, e in args:
                    err = _or(err, e)
                vals = [v for v, _ in args]
                if name == "abs":
                    return jnp.abs(vals[0]), err
                if name == "sqrt":
                    return jnp.sqrt(jnp.where(vals[0] < 0, const(0.0), vals[0])), _or(err, vals[0] < 0)
                if name in ("sin", "cos"):
                    fn = jnp.sin if name == "sin" else jnp.cos
                    bad = jnp.isinf(vals[0])             # math.sin(inf) raises ValueError
                    return fn(jnp.where(bad, const(0.0), vals[0])), _or(err, bad)
                if name in ("min", "max"):
                    cur = vals[0]
                    for v in vals[1:]:                   # builtin order: replace only if strictly better
                        cur = jnp.where(v < cur if name == "min" else v > cur, v, cur)
                    return cur, err
                if name == "clip":
                    x, low, high = vals
                    inner = jnp.where(x < high, x, high)             # min(high, x)
                    return jnp.where(inner > low, inner, low), err   # max(low, inner)
                raise ValueError("Unsupported formula.")
            if isinstance(node, ast.Compare):
                left, err = visit(node.left)
                live = True                               # every earlier link held
                for op, comp in zip(node.ops, node.comparators):
                    right, er = visit(comp)
                    err = _or(err, _and(live, er))        # later links are skipped once one fails
                    live = _and(live, _COMPARE[type(op)](left, right))
                    left = right
                return tofloat(live), err
            if isinstance(node, ast.BoolOp):
                is_and = isinstance(node.op, ast.And)
                err = False
                live = True                               # evaluation continues
                truths = []
                for value in node.values:
                    v, e = visit(value)
                    err = _or(err, _and(live, e))
                    t = truthy(v)
                    truths.append(t)
                    live = _and(live, t if is_and else ~t)
                acc = truths[0]
                for t in truths[1:]:
                    acc = (acc & t) if is_and else (acc | t)
                return tofloat(acc), err
            if isinstance(node, ast.IfExp):
                (tv, te), (bv, be), (ov, oe) = visit(node.test), visit(node.body), visit(node.orelse)
                cond = truthy(tv)
                return jnp.where(cond, bv, ov), _or(te, jnp.where(cond, be, oe))
            raise ValueError("Unsupported formula.")

        value, err = visit(tree)
        err = _or(err, ~jnp.isfinite(value))
        # Constant-only expressions still return one value per batch element (batch shape = t's shape).
        batch_shape = jnp.shape(ctx["t"]) if isinstance(ctx, dict) and "t" in ctx else ()
        shape = jnp.broadcast_shapes(jnp.shape(value), batch_shape)
        value = jnp.broadcast_to(value, shape)
        err = jnp.broadcast_to(jnp.asarray(err, dtype=bool), shape)
        return value, err

    def f(ctx):
        jnp = _jnp()
        value, err = checked(ctx)
        return jnp.where(err, jnp.zeros_like(value), value)

    f.checked = checked
    f.expression = expression if isinstance(expression, str) else ast.unparse(tree)
    return f
