"""Unit tests for safe AST constraint validation and evaluation."""

import pytest

from caligo.core.constraints import ConstraintError, check_constraints, evaluate_constraint, validate_expression


def test_valid_constraints_evaluate_correctly():
    rec = {"age": 30, "experience_years": 6, "salary": 25000.0, "role": "Engineer"}
    assert evaluate_constraint("salary > 0", rec) is True
    assert evaluate_constraint("experience_years <= age - 18", rec) is True
    assert evaluate_constraint("role in ['Engineer', 'QA']", rec) is True
    assert evaluate_constraint("age > 40", rec) is False
    assert check_constraints(["salary > 0", "age > 40"], rec) == ["age > 40"]


def test_unsafe_expressions_are_rejected():
    for bad in [
        "__import__('os').system('echo hi')",
        "len(name) > 3",
        "age.__class__",
        "lambda x: x",
    ]:
        with pytest.raises(ConstraintError):
            validate_expression(bad)
