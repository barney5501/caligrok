"""Query conditions: how values compare, and how unsatisfiable requests fail."""

import numpy as np
import pytest

from caligo.core.rng import entity_key
from caligo.core.schema import EntitySpec, FieldSpec, PortableModel
from caligo.generator import engine
from caligo.generator.engine import UnsatisfiableConditionError, _matches_conditions, generate_records_by_ids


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


MODEL = PortableModel(
    model_id="numbers",
    entities={
        "obs": EntitySpec(
            count=100,
            fields={
                "id": FieldSpec(type="integer", primary_key=True),
                "val": FieldSpec(type="integer", min=0, max=999),
            },
        )
    },
)


def one_at_a_time(ids, conditions, max_attempts=500):
    """The reference: each record is the first of its own attempts that meets the conditions."""
    compiled = engine.get_compiled_entity(MODEL, "obs")
    key = entity_key(MODEL.model_digest, "obs", 42)
    for record_id in ids:
        for attempt in range(max_attempts):
            rec = engine._generate_batch(compiled, key, np.array([record_id]), np.array([attempt]), {})[0]
            if _matches_conditions(rec, conditions):
                yield rec
                break
        else:
            yield None


@pytest.fixture
def batches(monkeypatch):
    """The number of candidate rows in every call to the kernel."""
    sizes = []
    generate = engine._generate_batch

    def counted(compiled, key, ids, attempt, parent_counts):
        sizes.append(len(ids))
        return generate(compiled, key, ids, attempt, parent_counts)

    monkeypatch.setattr(engine, "_generate_batch", counted)
    return sizes


@pytest.mark.parametrize("rows", [1, 1000, 50_000])
def test_impossible_condition_fails_quickly_and_is_named(rows, batches):
    with pytest.raises(UnsatisfiableConditionError) as failure:
        generate_records_by_ids(MODEL, "obs", range(1, rows + 1), conditions={"val_gte": "0", "val_gt": "2000"})

    message = str(failure.value)
    assert message.startswith("Could not satisfy")  # The data screen looks for this.
    assert "val_gt=2000" in message and "val_gte" not in message
    assert len(batches) <= 20 and sum(batches) <= 10_000


def test_conditions_that_exclude_each_other_are_both_named():
    with pytest.raises(UnsatisfiableConditionError, match="val_gt=500.*val_lt=400|val_lt=400.*val_gt=500"):
        generate_records_by_ids(MODEL, "obs", range(1, 101), conditions={"val_gt": "500", "val_lt": "400"})


def test_a_rare_condition_returns_the_same_rows():
    ids, conditions = range(1, 301), {"val_gt": "979"}

    assert generate_records_by_ids(MODEL, "obs", ids, conditions=conditions) == list(one_at_a_time(ids, conditions))


def test_the_first_record_that_cannot_be_met_is_reported():
    ids, conditions = range(1, 301), {"val_gt": "994"}
    first = next(i for i, rec in zip(ids, one_at_a_time(ids, conditions)) if rec is None)

    with pytest.raises(UnsatisfiableConditionError, match=f"record {first} within 500 attempts"):
        generate_records_by_ids(MODEL, "obs", ids, conditions=conditions)
