"""Regression tests for peer-review findings P0.1, P0.2, P0.3, P1.1, P1.2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from caligo.core.schema import CPTDependency, DistributionSpec, EntitySpec, FieldSpec, PortableModel
from caligo.evaluation.evaluator import evaluate_model_and_data
from caligo.privacy.checks import compute_dcr_ratio

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_utils as bu  # noqa: E402


def test_p01_dcr_bootstrap_full_reference_is_zero_and_zero_denom_undefined():
    """P0.1: Full-reference copies must yield median_dcr_train == 0 and ratio == 0; zero denom -> None."""
    credit = bu.make_credit_dataset(2000, seed=bu.MASTER_SEED + 1)
    tr, ho = bu.split_train_holdout(credit, 0.30, seed=bu.MASTER_SEED)
    cont, _ = bu.infer_columns(tr)

    # Full-reference bootstrap copies (len(tr) = 1400 > old 500 cap)
    syn_boot = bu.bootstrap_rows(tr, len(ho), seed=101)
    res = compute_dcr_ratio(tr, syn_boot, holdout_records=ho, numeric_cols=cont)
    assert res["n_train_ref"] == len(tr)
    assert res["median_dcr_train"] == 0.0
    assert res["ratio"] == 0.0
    assert res["zero_distance_train_rate"] == 1.0

    # Zero denominator must return ratio=None (undefined), never 1.0
    identical_rows = [{"x": 5.0, "y": 10.0} for _ in range(10)]
    res_zero = compute_dcr_ratio(identical_rows, identical_rows, holdout_records=identical_rows, numeric_cols=["x", "y"])
    assert res_zero["median_dcr_ref"] == 0.0
    assert res_zero["ratio"] is None


def test_p01_dcr_equal_size_calibration():
    """P0.1: Independent draws from the same population yield equal_size_ratio near 1.0."""
    credit = bu.make_credit_dataset(4000, seed=bu.MASTER_SEED + 1)
    tr, ho = bu.split_train_holdout(credit, 0.30, seed=bu.MASTER_SEED)
    cont, _ = bu.infer_columns(tr)
    indep_draw = bu.make_credit_dataset(len(ho), seed=bu.MASTER_SEED + 999)
    res = compute_dcr_ratio(tr, indep_draw, holdout_records=ho, numeric_cols=cont)
    assert res["equal_size_n"] == len(ho)
    assert 0.90 <= res["equal_size_ratio"] <= 1.15


def test_p02_conditional_error_missing_group_cannot_silently_pass():
    """P0.2: Reviewer's 95/5 vs 96/4 probe — dropping a reference-eligible group flags insufficient support."""
    ref = [{"g": "A", "y": "yes"}] * 95 + [{"g": "B", "y": "yes"}] * 5
    # Synthetic drops group B below 5 rows (only 4 rows of B, all opposite target)
    syn_drop = [{"g": "A", "y": "yes"}] * 96 + [{"g": "B", "y": "no"}] * 4
    det = bu.conditional_errors_detailed(ref, syn_drop, [("g", "y", "cat")])
    info = det["g->y"]
    assert info["insufficient_support"] is True
    assert info["unscored_groups"] == ["B"]
    assert info["skipped_ref_mass"] == pytest.approx(0.05)
    assert bu.passes("cond_error", info["mean_error"], cond_insufficient_support=info["insufficient_support"]) is False

    # Same check through caligo.evaluation.evaluator
    model = PortableModel(
        model_id="p02_probe",
        entities={
            "t": EntitySpec(
                count=100,
                fields={
                    "g": FieldSpec(type="categorical", distribution=DistributionSpec(kind="categorical", categories=["A", "B"], probabilities=[0.95, 0.05])),
                    "y": FieldSpec(type="categorical", distribution=DistributionSpec(kind="categorical", categories=["yes", "no"], probabilities=[0.95, 0.05])),
                },
                dependencies=[CPTDependency(parents=["g"], target="y", table={"A": {"yes": 1.0}, "B": {"yes": 1.0}})],
            )
        },
    )
    rep = evaluate_model_and_data(model, synthetic_data={"t": syn_drop}, source_data={"t": ref}, seed=1)
    cond_card = next(c for c in rep["cards"] if c["metric"] == "Conditional Distribution Error")
    assert cond_card["status"] == "FAIL"
    assert "t:g->y" in cond_card["details"]["insufficient_support"]


def test_p03_sdv_gaussian_copula_sampling_independence_and_replay():
    """P0.3: SDV GaussianCopula varies across seeds and replays identically on the same seed."""
    if not bu.sdv_available():
        pytest.skip("sdv not installed")
    credit = bu.make_credit_dataset(600, seed=bu.MASTER_SEED + 1)
    base = bu.SDVBaseline("gaussian_copula", seed=101)
    base.fit(credit)
    s1, _ = base.sample(150, seed=101)
    s2, _ = base.sample(150, seed=202)
    s3, _ = base.sample(150, seed=101)
    h1 = bu.canonical_sample_hash(s1, order_independent=True)
    h2 = bu.canonical_sample_hash(s2, order_independent=True)
    h3 = bu.canonical_sample_hash(s3, order_independent=True)
    assert h1 != h2, "Different seeds must produce distinct samples"
    assert h1 == h3, "Replaying the same seed must reproduce the exact same sample"


def test_p11_missing_value_correlation_not_mapped_to_zero():
    """P1.1: Pairwise correlation ignores None values instead of imputing 0."""
    rows = [{"x": float(i), "y": float(2 * i)} for i in range(1, 21)]
    rows.extend([{"x": None, "y": 100.0}, {"x": 100.0, "y": None}])
    rc, _ = bu.correlation_matrices(rows, rows, ["x", "y"])
    assert rc[0, 1] == pytest.approx(1.0, abs=1e-9)
