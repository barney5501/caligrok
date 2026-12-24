"""Unit tests for Analyzer (KS+AD fitting, Histogram fallback, Copula/CPT/FK) and Privacy Engine."""

import numpy as np

from caligo.analyzer.learner import fit_continuous_distribution, learn_portable_model
from caligo.core.schema import PrivacyPolicy
from caligo.examples.demo_data import build_demo_source_dataset
from caligo.privacy.engine import audit_portable_model


def test_ks_ad_parametric_and_histogram_fallback():
    rng = np.random.default_rng(123)
    # Normal sample -> should fit normal
    normal_vals = rng.normal(loc=100, scale=15, size=300)
    d_norm, info_norm = fit_continuous_distribution(normal_vals)
    assert d_norm.kind == "normal"
    assert info_norm["ad_passed"] is True

    # Bimodal sample -> parametric KS/AD should fail and fall back to histogram
    bimodal = np.concatenate([rng.normal(10, 1.5, size=150), rng.normal(50, 1.5, size=150)])
    d_bi, info_bi = fit_continuous_distribution(bimodal)
    assert d_bi.kind == "histogram"
    assert info_bi["bins"] >= 5


def test_learn_relational_model_masks_pii_and_suppresses_rare_categories():
    src = build_demo_source_dataset(n_employees=180, seed=77)
    # Inject a single rare category and an extreme outlier
    src["employees"][0]["role"] = "SecretRareCEO"
    src["employees"][1]["salary"] = 999999.0

    policy = PrivacyPolicy.from_profile("balanced")
    model = learn_portable_model(src, model_id="learned_demo", policy=policy)

    audit = audit_portable_model(model)
    assert audit["passed"] is True

    emp = model.entities["employees"]
    # PII masked: email and full_name switched to synthetic generators, no raw values
    assert emp.fields["email"].pii is True
    assert emp.fields["email"].generator == "email"
    assert emp.fields["full_name"].pii is True
    # FK inferred automatically
    assert emp.fields["department_id"].reference == "departments.id"
    # Rare category suppressed
    role_cats = emp.fields["role"].distribution.categories
    assert "SecretRareCEO" not in role_cats
    assert "__OTHER__" in role_cats
    # Extreme outlier clipped & shifted inward
    assert emp.fields["salary"].max < 100000.0
    # Dependencies learned (Gaussian Copula)
    assert any(d.type == "gaussian_copula" for d in emp.dependencies)
