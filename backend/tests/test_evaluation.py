"""Unit tests for Evaluation & Explainability Engine against PDF thresholds."""

from caligo.analyzer.learner import learn_portable_model
from caligo.core.schema import PrivacyPolicy
from caligo.evaluation.evaluator import evaluate_model_and_data
from caligo.examples.demo_data import build_demo_model, build_demo_source_dataset


def test_offline_model_only_evaluation():
    model = build_demo_model()
    report = evaluate_model_and_data(model, seed=42, sample_size=60)
    assert report["mode"] == "model_only_offline"
    assert report["summary"]["overall_status"] == "PASS"
    cards = {c["metric"]: c for c in report["cards"]}
    assert cards["Determinism (Reproducibility)"]["status"] == "PASS"
    assert cards["Data & Constraint Validity"]["status"] == "PASS"
    assert cards["Referential & PK Integrity"]["status"] == "PASS"
    assert cards["Kolmogorov-Smirnov (KS) Statistic"]["status"] == "NOT_TESTED"


def test_source_vs_synthetic_evaluation_with_explainability_cards():
    train = build_demo_source_dataset(n_employees=240, seed=101)
    holdout = build_demo_source_dataset(n_employees=240, seed=202)
    model = learn_portable_model(
        train, model_id="eval_test_model", policy=PrivacyPolicy.from_profile("balanced"), seed=42
    )
    report = evaluate_model_and_data(
        model, source_data=train, holdout_data=holdout, seed=42, sample_size=240
    )
    assert report["mode"] == "source_vs_synthetic"
    cards = {c["metric"]: c for c in report["cards"]}

    # Verify explainability fields exist on every card
    for card in report["cards"]:
        assert card["formula"]
        assert card["interpretation"]
        assert card["limitations"]

    assert cards["Determinism (Reproducibility)"]["status"] == "PASS"
    assert cards["Data & Constraint Validity"]["status"] == "PASS"
    assert cards["Exact Match Rate"]["value"] == 0.0
    assert cards["Kolmogorov-Smirnov (KS) Statistic"]["value"] <= 0.15
    emp_tvd = cards["Total Variation Distance (TVD)"]["details"]["per_field_tvd"]
    assert emp_tvd["employees.role"] <= 0.10
    assert emp_tvd["employees.seniority"] <= 0.10
