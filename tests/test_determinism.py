"""Unit tests for deterministic record-level seeding and stateless reproducibility."""

from caligo.core.determinism import derive_seed_int, record_rng
from caligo.core.schema import GenerationPolicy
from caligo.examples.demo_data import build_demo_model
from caligo.generator.engine import generate_dataset, generate_record


def test_derive_seed_is_stable():
    s1 = derive_seed_int("m1", "employees", 42, 7)
    s2 = derive_seed_int("m1", "employees", 42, 7)
    s3 = derive_seed_int("m1", "employees", 42, 8)
    assert s1 == s2
    assert s1 != s3


def test_stateless_record_matches_batch_record():
    model = build_demo_model()
    batch = generate_dataset(model, GenerationPolicy(seed=2260, counts={"departments": 8, "employees": 20}))
    rec_7_batch = batch["data"]["employees"][6]  # 1-based record_id=7
    rec_7_stateless = generate_record(
        model, "employees", record_id=7, seed=2260, parent_counts={"departments": 8}
    )
    assert rec_7_stateless == rec_7_batch


def test_different_seeds_produce_different_records():
    model = build_demo_model()
    r1 = generate_record(model, "employees", record_id=1, seed=42)
    r2 = generate_record(model, "employees", record_id=1, seed=99)
    assert r1 != r2
    assert record_rng("d", "e", 1, 1).random() == record_rng("d", "e", 1, 1).random()
