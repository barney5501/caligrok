"""Built-in demo PortableModel (relational + nested + Copula + CPT + Conditional) and source fixture."""

from __future__ import annotations

from typing import Any

import numpy as np

from caligo.core.semantic import FIRST_NAMES, LAST_NAMES, email_from_full_name

from caligo.core.schema import (
    CPTDependency,
    ConditionalDistributionDependency,
    DistributionSpec,
    EntitySpec,
    FieldSpec,
    GaussianCopulaDependency,
    ModelMetadata,
    PortableModel,
)


def build_demo_model(model_id: str = "employee_management") -> PortableModel:
    """Create a rich, self-contained demo model matching the Outline & PDF examples."""
    model = PortableModel(
        version="1.0",
        model_id=model_id,
        description="Relational + nested employee management demo (Gaussian Copula, CPT, Conditional Distributions, hard constraints).",
        entities={
            "departments": EntitySpec(
                count=8,
                fields={
                    "id": FieldSpec(type="integer", primary_key=True),
                    "name": FieldSpec(type="string", generator="department_name"),
                    "budget_k": FieldSpec(
                        type="float",
                        min=100.0,
                        max=2500.0,
                        decimals=1,
                        distribution=DistributionSpec(kind="uniform", min=150.0, max=2200.0),
                    ),
                },
            ),
            "employees": EntitySpec(
                count=120,
                fields={
                    "id": FieldSpec(type="integer", primary_key=True),
                    "full_name": FieldSpec(type="string", generator="full_name", pii=True),
                    "email": FieldSpec(type="string", generator="email", pii=True),
                    "department_id": FieldSpec(type="integer", reference="departments.id"),
                    "role": FieldSpec(
                        type="categorical",
                        distribution=DistributionSpec(
                            kind="categorical",
                            categories=["Engineer", "Data Scientist", "QA", "Product"],
                            probabilities=[0.45, 0.25, 0.15, 0.15],
                        ),
                    ),
                    "seniority": FieldSpec(
                        type="categorical",
                        distribution=DistributionSpec(
                            kind="categorical",
                            categories=["Junior", "Mid", "Senior"],
                            probabilities=[0.30, 0.40, 0.30],
                        ),
                    ),
                    "age": FieldSpec(
                        type="integer",
                        min=21,
                        max=65,
                        distribution=DistributionSpec(kind="normal", mean=35.0, std=8.0, min=21.0, max=65.0),
                    ),
                    "experience_years": FieldSpec(
                        type="integer",
                        min=0,
                        max=40,
                        distribution=DistributionSpec(kind="normal", mean=8.0, std=5.5, min=0.0, max=40.0),
                    ),
                    "salary": FieldSpec(
                        type="float",
                        min=8000.0,
                        max=65000.0,
                        decimals=2,
                        distribution=DistributionSpec(kind="normal", mean=26000.0, std=7500.0, min=8000.0, max=65000.0),
                    ),
                    "address": FieldSpec(
                        type="object",
                        fields={
                            "city": FieldSpec(type="string", generator="city"),
                            "street": FieldSpec(type="string", generator="street_address"),
                        },
                    ),
                    "skills": FieldSpec(
                        type="array",
                        min_items=1,
                        max_items=4,
                        length_probabilities={1: 0.2, 2: 0.4, 3: 0.3, 4: 0.1},
                        item_field=FieldSpec(type="string", generator="skill"),
                    ),
                },
                dependencies=[
                    CPTDependency(
                        parents=["role"],
                        target="seniority",
                        table={
                            "Engineer": {"Junior": 0.25, "Mid": 0.40, "Senior": 0.35},
                            "Data Scientist": {"Junior": 0.20, "Mid": 0.45, "Senior": 0.35},
                            "QA": {"Junior": 0.40, "Mid": 0.40, "Senior": 0.20},
                            "Product": {"Junior": 0.15, "Mid": 0.45, "Senior": 0.40},
                        },
                    ),
                    ConditionalDistributionDependency(
                        parent="seniority",
                        target="salary",
                        distributions={
                            "Junior": DistributionSpec(kind="normal", mean=17500.0, std=3200.0, min=9000.0, max=28000.0),
                            "Mid": DistributionSpec(kind="normal", mean=26500.0, std=4500.0, min=15000.0, max=42000.0),
                            "Senior": DistributionSpec(kind="normal", mean=38500.0, std=6000.0, min=24000.0, max=62000.0),
                        },
                    ),
                    GaussianCopulaDependency(
                        fields=["age", "experience_years", "salary"],
                        correlation_matrix=[
                            [1.0, 0.80, 0.62],
                            [0.80, 1.0, 0.72],
                            [0.62, 0.72, 1.0],
                        ],
                    ),
                ],
                constraints=[
                    "salary > 0",
                    "age >= 21",
                    "experience_years <= age - 18",
                ],
            ),
        },
        metadata=ModelMetadata(mode="design", notes="Built-in Caligo demo model"),
    )
    model.model_digest = model.compute_digest()
    return model


def build_demo_source_dataset(n_employees: int = 200, seed: int = 1234) -> dict[str, list[dict[str, Any]]]:
    """Generate a synthetic 'source' dataset with known ground-truth correlations for Learn/Evaluate demos."""
    rng = np.random.default_rng(seed)
    depts = [
        {"id": i + 1, "name": name, "budget_k": round(float(rng.uniform(200, 2000)), 1)}
        for i, name in enumerate(["Engineering", "Data Science", "QA", "Product", "Security", "Operations"])
    ]

    roles = ["Engineer", "Data Scientist", "QA", "Product"]
    role_probs = [0.45, 0.25, 0.15, 0.15]
    emps: list[dict[str, Any]] = []

    cov = np.array([[1.0, 0.78, 0.65], [0.78, 1.0, 0.72], [0.65, 0.72, 1.0]])
    L = np.linalg.cholesky(cov)

    for i in range(1, n_employees + 1):
        # Synthetic source names; the email is derived from the same name.
        full_name = (
            f"{FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]} "
            f"{LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))]}"
        )
        role = str(rng.choice(roles, p=role_probs))
        sen_probs = {"Engineer": [0.25, 0.4, 0.35], "Data Scientist": [0.2, 0.45, 0.35], "QA": [0.4, 0.4, 0.2], "Product": [0.15, 0.45, 0.4]}[role]
        seniority = str(rng.choice(["Junior", "Mid", "Senior"], p=sen_probs))

        z = L @ rng.standard_normal(3)
        age = int(np.clip(round(35 + 8 * z[0]), 21, 64))
        exp = int(np.clip(round(8 + 5 * z[1]), 0, max(0, age - 19)))
        base_sal = {"Junior": 17500, "Mid": 26500, "Senior": 38500}[seniority]
        salary = round(float(np.clip(base_sal + 4500 * z[2], 9500, 62000)), 2)

        emps.append({
            "id": i,
            "full_name": full_name,
            "email": email_from_full_name(full_name, i),
            "department_id": int(rng.integers(1, len(depts) + 1)),
            "role": role,
            "seniority": seniority,
            "age": age,
            "experience_years": exp,
            "salary": salary,
        })

    return {"departments": depts, "employees": emps}
