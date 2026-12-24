"""Query conditions: how values compare, and how unsatisfiable requests fail."""

import pytest

from caligo.generator.engine import _matches_conditions


@pytest.mark.parametrize(
    ("record", "conditions", "expected"),
    [
        ({"salary": 26000.0}, {"salary_eq": "26000"}, True),
        ({"salary": 26000.0}, {"salary": "2.6e4"}, True),
        ({"salary": 26000.0}, {"salary_ne": "26000"}, False),
        ({"salary": 26000.0}, {"salary_in": "1,26000"}, True),
        ({"age": 31}, {"age_eq": "31.0"}, True),
        ({"age": 31}, {"age_in": "30, 31"}, True),
        ({"age": 31}, {"age_in": ["30", " 31 "]}, True),
        ({"age": 31}, {"age_eq": "31.5"}, False),
        ({"big": 2**53 + 1}, {"big_eq": str(2**53)}, False),
        ({"active": True}, {"active_eq": "true"}, True),
        ({"active": True}, {"active_eq": "TRUE"}, True),
        ({"active": False}, {"active_ne": "false"}, False),
        ({"active": True}, {"active_in": "false, true"}, True),
        ({"active": True}, {"active_eq": "1"}, False),
        ({"role": "QA"}, {"role_in": "Product, QA"}, True),
        # Text stays text, and what matched as written still matches.
        ({"code": "30"}, {"code_eq": "30.0"}, False),
        ({"role": "QA"}, {"role_eq": "qa"}, False),
        ({"role": " QA"}, {"role_in": "Product, QA"}, True),
    ],
)
def test_values_compare_by_type(record, conditions, expected):
    assert _matches_conditions(record, conditions) is expected
