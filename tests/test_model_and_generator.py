"""Unit tests for multivariate generation (Gaussian Copula, CPT, Conditional), relational & nested structures."""

import numpy as np
import pytest

from caligo.core.schema import (
    CPTDependency,
    ConditionalDistributionDependency,
    DistributionSpec,
    EntitySpec,
    FieldSpec,
    GaussianCopulaDependency,
    GenerationPolicy,
    PortableModel,
)
from caligo.examples.demo_data import build_demo_model
from caligo.generator.engine import UnsatisfiableConditionError, generate_dataset


def test_gaussian_copula_preserves_correlation():
    model = PortableModel(
        model_id="copula_test",
        entities={
            "items": EntitySpec(
                count=800,
                fields={
                    "x": FieldSpec(type="float", distribution=DistributionSpec(kind="normal", mean=50, std=10)),
                    "y": FieldSpec(type="float", distribution=DistributionSpec(kind="exponential", rate=0.05, loc=0)),
                },
                dependencies=[
                    GaussianCopulaDependency(
                        fields=["x", "y"],
                        correlation_matrix=[[1.0, 0.75], [0.75, 1.0]],
                    )
                ],
            )
        },
    )
    out = generate_dataset(model, GenerationPolicy(seed=42))
    rows = out["data"]["items"]
    xs = np.array([r["x"] for r in rows])
    ys = np.array([r["y"] for r in rows])
    # Rank correlation (Spearman) is invariant to monotone marginal transforms and should be close to 0.75
    from scipy.stats import spearmanr
    rho = float(spearmanr(xs, ys).statistic)
    assert abs(rho - 0.75) < 0.08


def test_cpt_and_conditional_distributions_and_nested_relational():
    model = build_demo_model()
    out = generate_dataset(model, GenerationPolicy(seed=42, counts={"departments": 8, "employees": 300}))
    depts = out["data"]["departments"]
    emps = out["data"]["employees"]
    dept_ids = {d["id"] for d in depts}

    # Referential integrity, hard constraints, nested object & array
    for e in emps:
        assert e["department_id"] in dept_ids
        assert e["salary"] > 0
        assert e["age"] >= 21
        assert e["experience_years"] <= e["age"] - 18
        assert isinstance(e["address"], dict) and "city" in e["address"]
        assert isinstance(e["skills"], list) and 1 <= len(e["skills"]) <= 4

    # Conditional distribution: Senior mean salary > Junior mean salary
    junior_sal = np.mean([e["salary"] for e in emps if e["seniority"] == "Junior"])
    senior_sal = np.mean([e["salary"] for e in emps if e["seniority"] == "Senior"])
    assert senior_sal > junior_sal + 12000


def test_histogram_sampling_and_conditional_query_filter():
    model = PortableModel(
        model_id="hist_test",
        entities={
            "obs": EntitySpec(
                count=100,
                fields={
                    "val": FieldSpec(
                        type="float",
                        distribution=DistributionSpec(
                            kind="histogram",
                            bin_edges=[0.0, 10.0, 20.0, 30.0],
                            probabilities=[0.5, 0.0, 0.5],
                        ),
                    )
                },
            )
        },
    )
    out = generate_dataset(model, GenerationPolicy(seed=7, conditions={"obs": {"val_gt": 20}}))
    assert all(r["val"] > 20.0 for r in out["data"]["obs"])

    # Impossible condition must raise explicitly
    with pytest.raises(UnsatisfiableConditionError):
        generate_dataset(
            model,
            GenerationPolicy(seed=7, counts={"obs": 5}, conditions={"obs": {"val_gt": 100}}, max_rejection_attempts=20),
        )
