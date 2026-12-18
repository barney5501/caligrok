"""Safe AST-based evaluator for declarative hard constraints (no eval()).

Supports simple comparisons and arithmetic on record fields, e.g.:
  - salary > 0
  - age >= 18
  - experience <= age - 18
  - department != 'Unknown'
"""

from __future__ import annotations

import ast
import operator
from typing import Any

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class ConstraintError(ValueError):
    """Raised when a constraint expression is invalid or unsafe."""


def validate_expression(expr: str) -> ast.Expression:
    """Parse and validate that an expression uses only safe AST nodes."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ConstraintError(f"Invalid constraint syntax '{expr}': {exc}") from exc

    allowed_nodes = (
        ast.Expression,
        ast.BoolOp,
        ast.And,
        ast.Or,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.List,
        ast.Tuple,
        *tuple(_BIN_OPS.keys()),
        *tuple(_UNARY_OPS.keys()),
        *tuple(_CMP_OPS.keys()),
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ConstraintError(
                f"Disallowed construct '{type(node).__name__}' in constraint '{expr}'"
            )
    return tree


def _eval_node(node: ast.AST, record: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, record)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in record:
            raise KeyError(node.id)
        return record[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(el, record) for el in node.elts]
    if isinstance(node, ast.UnaryOp):
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, record))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, record)
        right = _eval_node(node.right, record)
        if left is None or right is None:
            return None
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_node(v, record)) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_node(v, record)) for v in node.values)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, record)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, record)
            if left is None or right is None:
                if isinstance(op, ast.Eq):
                    ok = left is right
                elif isinstance(op, ast.NotEq):
                    ok = left is not right
                else:
                    return False
            else:
                ok = _CMP_OPS[type(op)](left, right)
            if not ok:
                return False
            left = right
        return True
    raise ConstraintError(f"Unsupported AST node: {type(node).__name__}")


def evaluate_constraint(expr: str, record: dict[str, Any]) -> bool:
    """Evaluate a validated constraint expression against a record."""
    tree = validate_expression(expr)
    try:
        return bool(_eval_node(tree, record))
    except (KeyError, TypeError, ZeroDivisionError):
        return False


def check_constraints(constraints: list[str], record: dict[str, Any]) -> list[str]:
    """Return the list of violated constraint expressions for a record."""
    return [expr for expr in constraints if not evaluate_constraint(expr, record)]


def compile_constraints(constraints: list[str]) -> list[tuple[str, ast.Expression]]:
    """Parse and validate constraint expressions once so evaluation can reuse the ASTs."""
    return [(expr, validate_expression(expr)) for expr in constraints]


def evaluate_compiled_constraints(
    compiled: list[tuple[str, ast.Expression]], record: dict[str, Any]
) -> list[str]:
    """Return violated constraint expressions, using pre-parsed ASTs (same semantics as check_constraints)."""
    violated: list[str] = []
    for expr, tree in compiled:
        try:
            ok = bool(_eval_node(tree, record))
        except (KeyError, TypeError, ZeroDivisionError):
            ok = False
        if not ok:
            violated.append(expr)
    return violated
