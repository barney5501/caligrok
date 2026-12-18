"""Unit tests for Round 2 peer-review fixes (P0-C, P0-F, P0-G, P0-H, P1-B, P2-A)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import bench_utils as bu  # noqa: E402
from caligo.analyzer.learner import learn_portable_model  # noqa: E402
from caligo.core.schema import PrivacyPolicy  # noqa: E402
from caligo.core.serialization import dumps_model  # noqa: E402
from caligo.privacy.checks import compute_singling_out_risk  # noqa: E402


def test_p0c_zero_attempt_singling_out_never_reports_zero_or_pass():
    """Zero synthetic unique QI tuples must return None/NaN and N/A, never 0.0 or ✓."""
    # All synthetic rows share identical categorical tuples -> 0 unique QI tuples -> 0 attempts
    train = [{"a": "x", "b": "y", "c": "z", "v": float(i)} for i in range(40)]
    holdout = [{"a": "x", "b": "y", "c": "z", "v": float(i)} for i in range(40)]
    syn = [{"a": "x", "b": "y", "c": "z", "v": float(i)} for i in range(40)]

    so = compute_singling_out_risk(train, syn, ["a", "b", "c"], holdout_records=holdout)
    assert so["syn_uniques_checked"] == 0
    assert so["risk"] is None
    assert so["p_train"] is None
    assert so["p_holdout"] is None
    assert so["insufficient_evidence"] is True

    lo, hi = bu._wilson_ci(0, 0)
    assert math.isnan(lo) and math.isnan(hi)

    ev = bu.evaluate_tables(train, holdout, syn, relations=[])
    assert ev["singling_out_n"] == 0
    assert math.isnan(ev["singling_out"])
    assert ev["singling_out_insufficient_evidence"] is True
    assert bu.passes("singling_out", ev["singling_out"]) is False

    df = pd.DataFrame([{"method": "test", **ev}])
    tbl = bu.threshold_table(df, "method")
    so_col = [c for c in tbl.columns if "Singling-out" in c][0]
    cell = tbl[so_col].iloc[0]
    assert "N/A" in cell
    assert "✓" not in cell


def test_p0h_mandatory_manifest_sha256_fails_loudly(tmp_path: Path):
    """load_public_dataset must fail loudly when MANIFEST.json, entry, or checksum is missing/invalid."""
    csv_path = tmp_path / "adult_5000.csv"
    csv_path.write_text("age,income\n30,<=50K\n")

    # 1. Missing MANIFEST.json
    with pytest.raises(FileNotFoundError, match="Mandatory SHA-256 manifest missing"):
        bu.load_public_dataset("adult", data_dir=tmp_path)

    # 2. Missing entry in MANIFEST.json
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"datasets": {}}))
    with pytest.raises(KeyError, match="adult_5000.csv"):
        bu.load_public_dataset("adult", data_dir=tmp_path)

    # 3. Checksum mismatch
    (tmp_path / "MANIFEST.json").write_text(
        json.dumps({"datasets": {"adult_5000.csv": {"sha256": "0" * 64}}})
    )
    with pytest.raises(ValueError, match="Checksum mismatch"):
        bu.load_public_dataset("adult", data_dir=tmp_path)

    # 4. Real frozen data passes
    rows = bu.load_public_dataset("adult")
    assert len(rows) == 5000


def test_p2a_infer_columns_validates_across_all_rows():
    """Column typing must scan all rows, not rows[0] alone."""
    rows = [
        {"num_leading_null": None, "mixed_col": 10, "bool_col": True, "pure_num": 1.5},
        {"num_leading_null": 2.5, "mixed_col": "not_a_number", "bool_col": False, "pure_num": 2.5},
        {"num_leading_null": 3.0, "mixed_col": 20, "bool_col": True, "pure_num": 3.5},
    ]
    cont, cat = bu.infer_columns(rows)
    assert "num_leading_null" in cont
    assert "pure_num" in cont
    assert "mixed_col" in cat
    assert "bool_col" in cat


def test_p1b_learner_optional_experimental_seed_vs_production_randomness():
    """Explicit seed gives reproducible balanced/privacy fits; default seed=None stays stochastic."""
    wf = bu.strip_pii_and_ids(bu.make_workforce_dataset(600, seed=bu.MASTER_SEED))
    m1 = learn_portable_model({"records": wf}, model_id="s", policy=PrivacyPolicy.from_profile("balanced"), seed=12345)
    m2 = learn_portable_model({"records": wf}, model_id="s", policy=PrivacyPolicy.from_profile("balanced"), seed=12345)
    m3 = learn_portable_model({"records": wf}, model_id="s", policy=PrivacyPolicy.from_profile("balanced"), seed=99999)
    assert m1.model_digest == m2.model_digest
    assert m1.model_digest != m3.model_digest

    # Production default (seed=None) draws ephemeral CSPRNG noise
    p1 = learn_portable_model({"records": wf}, model_id="p", policy=PrivacyPolicy.from_profile("balanced"))
    p2 = learn_portable_model({"records": wf}, model_id="p", policy=PrivacyPolicy.from_profile("balanced"))
    assert p1.model_digest != p2.model_digest


def test_p0f_cpt_rare_cell_suppression_in_balanced_and_privacy():
    """A single planted rare joint CPT cell (P, T) must be suppressed in balanced/privacy TOMLs."""
    rng = np.random.default_rng(7)
    rows = []
    # Strong parent->target dependence: A->X, B->Y (200 rows each), plus 1 planted singleton (A, Y)
    for i in range(200):
        rows.append({"parent": "A", "target": "X", "num": float(rng.normal(10, 1))})
        rows.append({"parent": "B", "target": "Y", "num": float(rng.normal(20, 1))})
    rows.append({"parent": "A", "target": "Y", "num": 10.0})  # planted singleton (count=1 < min_category_count=2)
    for _ in range(3):
        rows.append({"parent": "B", "target": "X", "num": 20.0})  # rare 3-row cell: kept in fidelity (>=2), suppressed in balanced (<5) and privacy (<10)

    for prof, expect_b_x in [("fidelity", True), ("balanced", False), ("privacy", False)]:
        m = learn_portable_model({"records": rows}, model_id=f"cpt_{prof}", policy=PrivacyPolicy.from_profile(prof), seed=42)
        cpts = [d for d in m.entities["records"].dependencies if type(d).__name__ == "CPTDependency"]
        assert len(cpts) == 1
        assert "Y" not in cpts[0].table.get("A", {}), f"singleton leaked in {prof}"
        assert ("X" in cpts[0].table.get("B", {})) is expect_b_x, f"profile={prof}, row_b={cpts[0].table.get('B', {})}"


def test_p0g_conditional_errors_sensitivity_bounds():
    """Missing eligible groups produce explicit [0, 1] sensitivity bounds (not CIs)."""
    ref = (
        [{"g": "G1", "y": "a"}] * 20
        + [{"g": "G1", "y": "b"}] * 20
        + [{"g": "G2", "y": "a"}] * 10
    )
    # Synthetic completely omits G2 (n_syn=0 < 5), matches G1 perfectly (TVD=0.0)
    syn = [{"g": "G1", "y": "a"}] * 20 + [{"g": "G1", "y": "b"}] * 20
    det = bu.conditional_errors_detailed(ref, syn, [("g", "y", "cat")], min_group_rows=5)["g->y"]
    assert det["insufficient_support"] is True
    assert det["n_eligible_groups"] == 2
    assert det["n_missing_groups"] == 1
    assert det["mean_error"] == pytest.approx(0.0)
    assert det["bound_lo"] == pytest.approx(0.0)  # (0.0 + 0.0) / 2
    assert det["bound_hi"] == pytest.approx(0.5)  # (0.0 + 1.0) / 2
