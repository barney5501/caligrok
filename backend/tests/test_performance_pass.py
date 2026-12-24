"""Tests for the performance pass: vectorized counter-PRNG generation, cKDTree DCR,
canonical tuple exact-match keys, and analyzer consistency."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from caligo.analyzer.learner import learn_portable_model
from caligo.core.rng import counter_uniform, entity_key
from caligo.core.schema import (
    CPTDependency,
    ConditionalDistributionDependency,
    DistributionSpec,
    EntitySpec,
    FieldSpec,
    GaussianCopulaDependency,
    GenerationPolicy,
    PortableModel,
    PrivacyPolicy,
)
from caligo.core.semantic import email_from_full_name
from caligo.examples.demo_data import build_demo_model, build_demo_source_dataset
from caligo.generator.engine import generate_dataset, generate_record, generate_records_by_ids
from caligo.privacy import checks
from caligo.privacy.checks import (
    _canonical_record_key,
    _min_l2_distances,
    _min_l2_distances_cdist,
    compute_dcr_ratio,
    compute_exact_match_rate,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _rich_model() -> PortableModel:
    """Model exercising copula (per-category), CPT, conditionals, FKs, nested fields, nulls, constraints."""
    corr = (np.eye(4) * 0.4 + 0.6).tolist()
    return PortableModel(
        model_id="rich_perf",
        entities={
            "parents": EntitySpec(
                count=7,
                fields={
                    "id": FieldSpec(type="integer", primary_key=True),
                    "label": FieldSpec(type="string", generator="city"),
                },
            ),
            "children": EntitySpec(
                count=2500,
                fields={
                    "id": FieldSpec(type="integer", primary_key=True),
                    "parent_id": FieldSpec(type="integer", reference="parents.id"),
                    "full_name": FieldSpec(type="string", generator="full_name"),
                    "email": FieldSpec(type="string", generator="email"),
                    "group": FieldSpec(
                        type="categorical",
                        distribution=DistributionSpec(
                            kind="categorical", categories=["a", "b", "c"], probabilities=[0.5, 0.3, 0.2]
                        ),
                    ),
                    "tier": FieldSpec(
                        type="categorical",
                        nullable=True,
                        null_rate=0.1,
                        distribution=DistributionSpec(kind="categorical", categories=["x", "y"], probabilities=[0.5, 0.5]),
                    ),
                    "u": FieldSpec(type="float", distribution=DistributionSpec(kind="uniform", min=0, max=10), decimals=3),
                    "e": FieldSpec(type="float", distribution=DistributionSpec(kind="exponential", rate=0.5, loc=1.0)),
                    "h": FieldSpec(
                        type="integer",
                        distribution=DistributionSpec(kind="histogram", bin_edges=[0, 5, 10, 20], probabilities=[0.2, 0.3, 0.5]),
                    ),
                    "n": FieldSpec(
                        type="float",
                        nullable=True,
                        null_rate=0.15,
                        distribution=DistributionSpec(kind="normal", mean=10, std=3),
                    ),
                    "address": FieldSpec(
                        type="object",
                        fields={
                            "city": FieldSpec(type="string", generator="city"),
                            "street": FieldSpec(type="string", generator="street_address"),
                        },
                    ),
                    "tags": FieldSpec(
                        type="array",
                        item_field=FieldSpec(type="string", generator="skill"),
                        length_probabilities={1: 0.3, 2: 0.4, 3: 0.3},
                    ),
                    "uid": FieldSpec(type="string", generator="uuid"),
                },
                dependencies=[
                    CPTDependency(parents=["group"], target="tier", table={"a": {"x": 0.9, "y": 0.1}, "b": {"x": 0.2, "y": 0.8}}),
                    ConditionalDistributionDependency(
                        parent="group",
                        target="n",
                        distributions={
                            "a": DistributionSpec(kind="normal", mean=0, std=1),
                            "b": DistributionSpec(kind="normal", mean=20, std=1),
                        },
                    ),
                    GaussianCopulaDependency(
                        fields=["u", "e", "h", "n"],
                        correlation_matrix=np.eye(4).tolist(),
                        condition_field="group",
                        per_category_correlations={"a": corr},
                    ),
                ],
                constraints=["u >= 0.3", "h <= 19"],
            ),
        },
    )


def _batch(model: PortableModel, seed: int, counts: dict[str, int]) -> dict[str, list[dict]]:
    return generate_dataset(model, GenerationPolicy(seed=seed, counts=counts))["data"]


# ------------------------------------------------------------------ counter PRNG
def test_counter_prng_is_addressable_and_uniform():
    key = entity_key("digest", "entity", 42)
    ids = np.arange(1, 20001)
    u = counter_uniform(key, ids, 0, 0)
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(float(u.mean()) - 0.5) < 0.01
    # Same address -> same value regardless of the surrounding batch / order
    single = counter_uniform(key, np.array([777]), 0, 0)[0]
    assert single == u[776]
    shuffled = ids[np.random.default_rng(1).permutation(len(ids))]
    us = counter_uniform(key, shuffled, 0, 0)
    assert np.array_equal(us, u[shuffled - 1])
    # Different attempt / stream / key -> different draws
    assert counter_uniform(key, np.array([777]), 1, 0)[0] != single
    assert counter_uniform(key, np.array([777]), 0, 1)[0] != single
    assert counter_uniform(entity_key("digest", "entity", 43), np.array([777]), 0, 0)[0] != single


# ---------------------------------------------------- batch vs single-record parity
RICH_COUNTS = {"parents": 7, "children": 2500}


def test_batch_matches_stateless_single_record_for_all_features():
    model = _rich_model()
    data = _batch(model, 99, RICH_COUNTS)
    parent_ids = {p["id"] for p in data["parents"]}
    for rid in [1, 2, 17, 500, 1234, 2500]:
        rec = generate_record(model, "children", rid, seed=99, parent_counts=RICH_COUNTS)
        assert rec == data["children"][rid - 1]
        assert rec["parent_id"] in parent_ids
        assert rec["u"] >= 0.3 and rec["h"] <= 19
        assert isinstance(rec["address"], dict) and isinstance(rec["tags"], list)
        assert rec["email"] == email_from_full_name(rec["full_name"], rid)
    for rid in [1, 7]:
        assert generate_record(model, "parents", rid, seed=99, parent_counts=RICH_COUNTS) == data["parents"][rid - 1]


def test_demo_model_batch_single_parity_with_nested_and_constraints():
    model = build_demo_model()
    counts = {"departments": 8, "employees": 1500}
    data = _batch(model, 2260, counts)
    for rid in [1, 3, 42, 777, 1500]:
        rec = generate_record(model, "employees", rid, seed=2260, parent_counts=counts)
        assert rec == data["employees"][rid - 1]
        assert rec["experience_years"] <= rec["age"] - 18


def test_conditional_query_filter_parity():
    model = build_demo_model()
    counts = {"departments": 8, "employees": 400}
    conds = {"age_gt": 40}
    rows = generate_dataset(
        model, GenerationPolicy(seed=5, counts=counts, conditions={"employees": conds})
    )["data"]["employees"]
    assert all(r["age"] > 40 for r in rows)
    for rid in [1, 50, 400]:
        rec = generate_record(model, "employees", rid, seed=5, parent_counts=counts, conditions=conds)
        assert rec == rows[rid - 1]


def test_shuffled_ids_and_batch_sizes_do_not_change_records():
    model = _rich_model()
    data = _batch(model, 7, RICH_COUNTS)
    rows = data["children"]
    ids = np.arange(1, len(rows) + 1)
    shuffled = ids[np.random.default_rng(3).permutation(len(ids))]
    out = generate_records_by_ids(model, "children", shuffled, seed=7, parent_counts=RICH_COUNTS)
    assert len(out) >= 2000
    for rid, rec in zip(shuffled.tolist(), out):
        assert rec == rows[rid - 1]
    # Sub-batches and reversed order
    sub = generate_records_by_ids(model, "children", [2500, 9, 9, 1000], seed=7, parent_counts=RICH_COUNTS)
    assert sub == [rows[2499], rows[8], rows[8], rows[999]]


def test_rejection_retries_keep_per_record_determinism():
    model = PortableModel(
        model_id="rej",
        entities={
            "t": EntitySpec(
                count=3000,
                fields={
                    "x": FieldSpec(type="float", distribution=DistributionSpec(kind="uniform", min=0, max=1)),
                    "y": FieldSpec(type="integer", distribution=DistributionSpec(kind="normal", mean=5, std=3)),
                },
                constraints=["x > 0.6", "y <= 6"],
            )
        },
    )
    rows = generate_dataset(model, GenerationPolicy(seed=3))["data"]["t"]
    assert all(r["x"] > 0.6 and r["y"] <= 6 for r in rows)
    ids = np.arange(1, 3001)
    ids = ids[np.random.default_rng(0).permutation(len(ids))]
    out = generate_records_by_ids(model, "t", ids, seed=3)
    assert all(rec == rows[rid - 1] for rid, rec in zip(ids.tolist(), out))
    for rid in [1, 77, 2999]:
        assert generate_record(model, "t", rid, seed=3) == rows[rid - 1]


def test_cross_process_determinism():
    model = _rich_model()
    data = _batch(model, 123, RICH_COUNTS)
    expected = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    code = (
        "import sys, json, hashlib; sys.path.insert(0, 'tests');"
        "from test_performance_pass import _rich_model, _batch, RICH_COUNTS;"
        "d = _batch(_rich_model(), 123, RICH_COUNTS);"
        "print(hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest())"
    )
    env = dict(os.environ, PYTHONHASHSEED="98765")
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=BACKEND_DIR, env=env, capture_output=True, text=True, check=True
    )
    assert res.stdout.strip() == expected


def test_repeated_generation_is_identical_and_seed_sensitive():
    model = build_demo_model()
    counts = {"departments": 8, "employees": 300}
    assert _batch(model, 1, counts) == _batch(model, 1, counts)
    assert _batch(model, 1, counts) != _batch(model, 2, counts)


# ------------------------------------------------------------------------- DCR
def test_ckdtree_matches_bruteforce_cdist_including_exclude_self():
    rng = np.random.default_rng(11)
    for dim in [1, 3, 10]:
        ref = rng.normal(size=(700, dim)).round(1)  # rounding creates duplicates
        query = rng.normal(size=(400, dim)).round(1)
        query[:50] = ref[:50]  # exact copies -> distance exactly 0
        a = _min_l2_distances_cdist(query, ref)
        b = _min_l2_distances(query, ref)
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)
        assert np.array_equal(a == 0.0, b == 0.0)
        a = _min_l2_distances_cdist(ref, ref, exclude_self=True)
        b = _min_l2_distances(ref, ref, exclude_self=True)
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)
        assert np.array_equal(a == 0.0, b == 0.0)


def test_high_dimensional_dcr_uses_fallback_and_matches():
    rng = np.random.default_rng(5)
    ref = rng.normal(size=(200, checks._KDTREE_MAX_DIM + 5))
    query = rng.normal(size=(150, checks._KDTREE_MAX_DIM + 5))
    assert np.array_equal(_min_l2_distances(query, ref), _min_l2_distances_cdist(query, ref))


def test_dcr_edge_cases_bootstrap_zero_and_undefined_ratio():
    rng = np.random.default_rng(2)
    train = [{"x": float(a), "y": float(b)} for a, b in rng.normal(size=(1400, 2))]
    holdout = [{"x": float(a), "y": float(b)} for a, b in rng.normal(size=(600, 2))]
    boot_idx = rng.integers(0, len(train), size=600)
    boot = [dict(train[i]) for i in boot_idx]
    res = compute_dcr_ratio(train, boot, holdout_records=holdout, numeric_cols=["x", "y"])
    assert res["n_train_ref"] == len(train)
    assert res["median_dcr_train"] == 0.0
    assert res["ratio"] == 0.0
    assert res["zero_distance_train_rate"] == 1.0

    identical = [{"x": 5.0, "y": 10.0} for _ in range(10)]
    res_zero = compute_dcr_ratio(identical, identical, holdout_records=identical, numeric_cols=["x", "y"])
    assert res_zero["median_dcr_ref"] == 0.0
    assert res_zero["ratio"] is None
    res_base = compute_dcr_ratio(identical, identical, numeric_cols=["x", "y"])
    assert res_base["reference_mode"] == "train_baseline"
    assert res_base["ratio"] is None


# ------------------------------------------------------------- exact match rate
def test_canonical_tuple_key_matches_json_semantics_on_nested_records():
    a = {"id": 1, "addr": {"city": "Haifa", "geo": [1.0, {"z": None}]}, "tags": ["a", "b"], "v": 2.00001}
    b = {"v": 2.000011, "tags": ("a", "b"), "addr": {"geo": [1, {"z": None}], "city": "Haifa"}, "id": 1.0}
    # json: 1 vs 1.0 differ, list vs tuple are equal, nested floats are not rounded
    assert _canonical_record_key(a, set()) != _canonical_record_key(b, set())
    c = dict(a, id=1)
    d = {"v": 2.000011, "tags": ("a", "b"), "addr": {"geo": [1.0, {"z": None}], "city": "Haifa"}, "id": 1}
    assert _canonical_record_key(c, set()) == _canonical_record_key(d, set())
    assert _canonical_record_key({"x": True}, set()) != _canonical_record_key({"x": 1}, set())
    assert _canonical_record_key({"x": None}, set()) != _canonical_record_key({"x": "None"}, set())
    assert _canonical_record_key({"x": -0.0}, set()) != _canonical_record_key({"x": 0.0}, set())
    assert _canonical_record_key({"x": float("nan")}, set()) == _canonical_record_key({"x": float("nan")}, set())
    # Top-level floats are rounded to 4 decimals
    assert _canonical_record_key({"x": 1.00001}, set()) == _canonical_record_key({"x": 1.00002}, set())
    # Excluded keys are ignored
    assert _canonical_record_key({"id": 1, "x": 3}, {"id"}) == _canonical_record_key({"id": 9, "x": 3}, {"id"})


def test_exact_match_rate_nested_demo_records():
    model = build_demo_model()
    rows = _batch(model, 4, {"departments": 8, "employees": 600})["employees"]
    res = compute_exact_match_rate(rows[:300], rows[200:500], exclude_keys={"id"})
    assert res["matches"] == 100
    assert res["rate"] == pytest.approx(100 / 300)
    assert compute_exact_match_rate(rows, rows)["rate"] == 1.0


# ------------------------------------------------------------------- analyzer
def test_analyzer_fitted_model_is_consistent_and_deterministic_under_fidelity():
    src = build_demo_source_dataset(n_employees=400, seed=77)
    pol = PrivacyPolicy.from_profile("fidelity")
    m1 = learn_portable_model(src, model_id="an", policy=pol)
    m2 = learn_portable_model(src, model_id="an", policy=pol)
    assert m1.entities == m2.entities
    assert m1.model_digest == m2.model_digest
    emp = m1.entities["employees"]
    dep_types = {d.type for d in emp.dependencies}
    assert "gaussian_copula" in dep_types
    for f, fs in emp.fields.items():
        if fs.distribution is not None and fs.distribution.probabilities is not None:
            assert sum(fs.distribution.probabilities) == pytest.approx(1.0, abs=1e-3)
    for dep in emp.dependencies:
        if dep.type == "gaussian_copula":
            mat = np.array(dep.correlation_matrix)
            assert np.allclose(mat, mat.T)
            assert np.allclose(np.diag(mat), 1.0, atol=2e-4)
            assert np.linalg.eigvalsh(mat).min() > -1e-8


def test_analyzer_vectorized_helpers_match_reference_definitions():
    from caligo.analyzer.learner import _eta_squared, _histogram_cdf

    rng = np.random.default_rng(0)
    for _ in range(30):
        edges = np.linspace(0.0, 10.0, int(rng.integers(2, 10)))
        probs = rng.random(len(edges) - 1)
        probs /= probs.sum()
        x = np.concatenate([rng.uniform(-1, 11, 40), edges])
        # Reference sequential definition
        ref = np.zeros_like(x)
        cum = np.concatenate([[0.0], np.cumsum(probs)])
        for i in range(len(probs)):
            lo, hi = edges[i], edges[i + 1]
            in_bin = (x >= lo) & (x < hi)
            ref[in_bin] = cum[i] + probs[i] * ((x[in_bin] - lo) / (hi - lo)) if hi > lo else cum[i + 1]
        ref[x >= edges[-1]] = 1.0
        assert np.allclose(_histogram_cdf(x, edges, probs), ref)

    cats = ["a"] * 20 + ["b"] * 20 + [None] * 3
    nums = list(rng.normal(0, 1, 20)) + list(rng.normal(5, 1, 20)) + [1.0, 2.0, 3.0]
    groups = {"a": nums[:20], "b": nums[20:40]}
    all_vals = groups["a"] + groups["b"]
    gm = float(np.mean(all_vals))
    sst = sum((v - gm) ** 2 for v in all_vals)
    ssb = sum(len(g) * (float(np.mean(g)) - gm) ** 2 for g in groups.values())
    assert _eta_squared(cats, nums) == pytest.approx(ssb / sst)
