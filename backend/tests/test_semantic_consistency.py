"""Tests for full_name / email consistency in generated records and the demo source fixture."""

from caligo.core.schema import GenerationPolicy
from caligo.core.semantic import email_from_full_name
from caligo.examples.demo_data import build_demo_model, build_demo_source_dataset
from caligo.generator.engine import generate_dataset, generate_record


def _expected_email(full_name: str, record_id: int) -> str:
    return email_from_full_name(full_name, record_id)


def test_generated_email_matches_full_name():
    model = build_demo_model()
    rows = generate_dataset(model, GenerationPolicy(seed=2260, counts={"departments": 8, "employees": 60}))
    for rec in rows["data"]["employees"]:
        assert rec["email"] == _expected_email(rec["full_name"], rec["id"])
        local = rec["email"].split("@")[0]
        first, last = rec["full_name"].lower().split(" ", 1)
        assert local.startswith(first + ".")
        assert rec["email"].endswith("@synthetic.caligo.local")


def test_stateless_record_matches_batch_and_is_consistent():
    model = build_demo_model()
    batch = generate_dataset(model, GenerationPolicy(seed=7, counts={"departments": 8, "employees": 12}))
    rec = generate_record(model, "employees", record_id=9, seed=7, parent_counts={"departments": 8})
    assert rec == batch["data"]["employees"][8]
    assert rec["email"] == _expected_email(rec["full_name"], 9)


def test_demo_source_fixture_has_consistent_name_and_email():
    src = build_demo_source_dataset(40, seed=3)
    for rec in src["employees"]:
        assert rec["email"] == _expected_email(rec["full_name"], rec["id"])
