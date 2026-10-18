"""Small numeric expression language for user-defined reward terms (no eval/exec)."""
import ast
import math
import operator
import re
from functools import lru_cache
import numpy as np

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
            ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
_FUNCTIONS = {"abs": (abs, 1, 1), "min": (min, 2, 8), "max": (max, 2, 8),
              "sqrt": (math.sqrt, 1, 1), "sin": (math.sin, 1, 1),
              "cos": (math.cos, 1, 1), "clip": (lambda x, low, high: max(low, min(high, x)), 3, 3)}
_ARRAYS = {"obs", "prev_obs", "action"}
INFO_KEY_RE = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")

GRAMMAR_DOC = """Allowed variables:
- obs[i]: current observation vector elements (integer index i >= 0)
- prev_obs[i]: previous observation vector elements (integer index i >= 0)
- action[i]: current action vector elements (integer index i >= 0)
- info["key"]: scalar numeric environment info metrics (string key matching ^[a-z_][a-z0-9_]{0,40}$)
- t: step index within the current episode (float)
- original_reward: default environment reward for this step

Allowed functions:
- abs(x)
- min(x1, x2, ...) [2 to 8 arguments]
- max(x1, x2, ...) [2 to 8 arguments]
- clip(x, low, high)
- sqrt(x)
- sin(x)
- cos(x)

Allowed operators:
- Arithmetic: +, -, *, /, ** (constant exponent between -8 and 8)
- Unary: -, +, not
- Comparisons: <, <=, >, >=, ==, !=
- Logical: and, or
- Conditional: x if condition else y
- Numeric and boolean constants (e.g. 1.0, 0, True, False)""".strip()


@lru_cache(maxsize=512)
def parse_expression(expression):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 1000:
        raise ValueError("Enter a reward formula of 1–1000 characters.")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid formula syntax.") from exc
    if sum(1 for _ in ast.walk(tree)) > 120:
        raise ValueError("Formula is too complex; use fewer terms.")

    def check(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int, bool):
            if not math.isfinite(node.value):
                raise ValueError("Formula constants must be finite.")
        elif isinstance(node, ast.Name) and node.id in ("original_reward", "t"):
            pass
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in _ARRAYS:
            if not isinstance(node.slice, ast.Constant) or type(node.slice.value) is not int or not 0 <= node.slice.value <= 65535:
                raise ValueError("Use a non-negative integer index, such as obs[0].")
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "info":
            if not isinstance(node.slice, ast.Constant) or type(node.slice.value) is not str or not INFO_KEY_RE.match(node.slice.value):
                raise ValueError('Use a valid string key for info, such as info["x_velocity"].')
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            if isinstance(node.op, ast.Pow):
                exponent = node.right
                value = exponent.value if isinstance(exponent, ast.Constant) else -exponent.operand.value if isinstance(exponent, ast.UnaryOp) and isinstance(exponent.op, ast.USub) and isinstance(exponent.operand, ast.Constant) else None
                if type(value) not in (int, float) or abs(value) > 8:
                    raise ValueError("Powers require a constant exponent between -8 and 8.")
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            check(node.operand)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
            _, low, high = _FUNCTIONS[node.func.id]
            if not low <= len(node.args) <= high:
                raise ValueError(f"{node.func.id} requires {low}–{high} arguments.")
            for arg in node.args:
                check(arg)
        elif isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            check(node.left)
            for value in node.comparators:
                check(value)
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            for value in node.values:
                check(value)
        elif isinstance(node, ast.IfExp):
            check(node.test)
            check(node.body)
            check(node.orelse)
        else:
            raise ValueError("Use obs[i], prev_obs[i], action[i], info[\"key\"], t, original_reward, arithmetic, comparisons, or abs/min/max/clip/sqrt/sin/cos.")
    try:
        check(tree.body)
    except (OverflowError, TypeError) as exc:
        raise ValueError("Invalid numeric constant.") from exc
    return tree.body


def evaluate_expression(expression, context):
    def visit(node):
        if isinstance(node, ast.Constant):
            # Float arithmetic avoids unbounded integer growth in nested powers.
            return node.value if isinstance(node.value, bool) else float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in context:
                raise ValueError(f"Missing context variable: {node.id}")
            return float(context[node.id])
        if isinstance(node, ast.Subscript):
            if node.value.id == "info":
                info_dict = context.get("info")
                if not isinstance(info_dict, dict) or node.slice.value not in info_dict:
                    raise ValueError(f"Missing info key: {node.slice.value}")
                val = info_dict[node.slice.value]
                if isinstance(val, (int, float, np.integer, np.floating)):
                    return float(val)
                elif hasattr(val, "item"):
                    return float(val.item())
                return float(val)
            return float(context[node.value.id][node.slice.value])
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else +value if isinstance(node.op, ast.UAdd) else not value
        if isinstance(node, ast.Call):
            return _FUNCTIONS[node.func.id][0](*(visit(arg) for arg in node.args))
        if isinstance(node, ast.Compare):
            left = visit(node.left)
            for op, value in zip(node.ops, node.comparators):
                right = visit(value)
                if not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            return all(visit(value) for value in node.values) if isinstance(node.op, ast.And) else any(visit(value) for value in node.values)
        if isinstance(node, ast.IfExp):
            return visit(node.body if visit(node.test) else node.orelse)
        raise ValueError("Unsupported formula.")
    try:
        node_to_visit = expression if isinstance(expression, ast.AST) else parse_expression(expression)
        result = float(visit(node_to_visit))
        if not math.isfinite(result):
            raise ValueError("Formula result must be finite.")
        return result
    except (ArithmeticError, IndexError, TypeError, KeyError) as exc:
        raise ValueError(f"Formula cannot be evaluated: {exc}") from exc
