"""Canonical Data Model, Portable Model artifact, PrivacyPolicy, and GenerationPolicy.

Aligned with Caligo System Specification and the 10.12 Detailed Specification PDF:
- Unified declarative TOML/JSON representation for Learn, Design, and Hybrid modes.
- Continuous marginals: normal, uniform, exponential, lognormal, histogram fallback.
- Multivariate dependencies: Gaussian Copula (including optional conditional correlation
  matrices), Conditional Probability Tables (CPT), and Conditional Distributions.
- Relational (PK/FK references) and Nested (object / array) field support.
- Safe serialization only (Pydantic v2 TOML/JSON; never pickle, never raw records/secrets).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from caligo.core.constraints import validate_expression


class DistributionSpec(BaseModel):
    """Univariate marginal distribution specification (shared across Design and Learn)."""

    kind: Literal[
        "normal",
        "uniform",
        "exponential",
        "lognormal",
        "histogram",
        "categorical",
        "boolean",
    ]
    # Normal
    mean: Optional[float] = None
    std: Optional[float] = None
    # Uniform / clipping bounds
    min: Optional[float] = None
    max: Optional[float] = None
    # Exponential (rate = lambda, loc = shift)
    rate: Optional[float] = None
    loc: Optional[float] = 0.0
    # Lognormal (underlying normal mu, sigma)
    mu: Optional[float] = None
    sigma: Optional[float] = None
    # Histogram-Based Sampling (PDF fallback when KS/AD fail parametric fit)
    bin_edges: Optional[list[float]] = None
    probabilities: Optional[list[float]] = None
    # Categorical
    categories: Optional[list[Any]] = None
    # Boolean
    p_true: Optional[float] = None

    @model_validator(mode="after")
    def validate_params(self) -> "DistributionSpec":
        if self.kind == "normal":
            if self.mean is None or self.std is None or self.std < 0:
                raise ValueError("normal distribution requires mean and std >= 0")
        elif self.kind == "uniform":
            if self.min is None or self.max is None or self.max < self.min:
                raise ValueError("uniform distribution requires min <= max")
        elif self.kind == "exponential":
            if self.rate is None or self.rate <= 0:
                raise ValueError("exponential distribution requires rate > 0")
        elif self.kind == "lognormal":
            if self.mu is None or self.sigma is None or self.sigma < 0:
                raise ValueError("lognormal distribution requires mu and sigma >= 0")
        elif self.kind == "histogram":
            if not self.bin_edges or not self.probabilities:
                raise ValueError("histogram distribution requires bin_edges and probabilities")
            if len(self.bin_edges) != len(self.probabilities) + 1:
                raise ValueError("len(bin_edges) must equal len(probabilities) + 1")
            if any(p < 0 for p in self.probabilities) or sum(self.probabilities) <= 0:
                raise ValueError("histogram probabilities must be non-negative and sum > 0")
        elif self.kind == "categorical":
            if not self.categories or not self.probabilities:
                raise ValueError("categorical distribution requires categories and probabilities")
            if len(self.categories) != len(self.probabilities):
                raise ValueError("len(categories) must equal len(probabilities)")
            if any(p < 0 for p in self.probabilities) or sum(self.probabilities) <= 0:
                raise ValueError("categorical probabilities must be non-negative and sum > 0")
        elif self.kind == "boolean":
            if self.p_true is None or not (0.0 <= self.p_true <= 1.0):
                raise ValueError("boolean distribution requires 0 <= p_true <= 1")
        return self


class FieldSpec(BaseModel):
    """Canonical field definition supporting scalar, semantic, FK, object, and array types."""

    type: Literal[
        "integer",
        "float",
        "categorical",
        "boolean",
        "string",
        "object",
        "array",
    ] = "float"
    primary_key: bool = False
    nullable: bool = False
    null_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    distribution: Optional[DistributionSpec] = None
    generator: Optional[str] = None
    # Relational reference: "<parent_entity>.<field>"
    reference: Optional[str] = None
    # Numeric rounding & bounds
    min: Optional[float] = None
    max: Optional[float] = None
    decimals: Optional[int] = None
    # Privacy metadata
    pii: bool = False
    sensitive: bool = False
    # Nested object fields
    fields: Optional[dict[str, "FieldSpec"]] = None
    # Nested array specification
    item_field: Optional["FieldSpec"] = None
    min_items: int = Field(default=0, ge=0)
    max_items: int = Field(default=5, ge=0)
    length_probabilities: Optional[dict[int, float]] = None


FieldSpec.model_rebuild()


class GaussianCopulaDependency(BaseModel):
    """Continuous-on-continuous relationship via Gaussian Copula correlation matrix.

    Optionally supports per-category correlation matrices conditioned on a discrete
    field (e.g., different salary-tenure correlation by department/role).
    """

    type: Literal["gaussian_copula"] = "gaussian_copula"
    fields: list[str] = Field(min_length=2)
    correlation_matrix: list[list[float]]
    condition_field: Optional[str] = None
    per_category_correlations: Optional[dict[str, list[list[float]]]] = None

    @model_validator(mode="after")
    def validate_matrix(self) -> "GaussianCopulaDependency":
        n = len(self.fields)
        if len(self.correlation_matrix) != n or any(len(r) != n for r in self.correlation_matrix):
            raise ValueError("correlation_matrix must be square with dimension len(fields)")
        for i in range(n):
            for j in range(n):
                val = self.correlation_matrix[i][j]
                if val < -1.0001 or val > 1.0001:
                    raise ValueError(f"Correlation out of [-1, 1]: {val}")
        return self


class CPTDependency(BaseModel):
    """Discrete-on-discrete relationship via Conditional Probability Table (CPT)."""

    type: Literal["cpt"] = "cpt"
    parents: list[str] = Field(min_length=1)
    target: str
    # Key is '|'-joined parent values (e.g. "Engineering" or "Engineering|Senior")
    table: dict[str, dict[str, float]]


class ConditionalDistributionDependency(BaseModel):
    """Mixed continuous-on-discrete relationship: per-category marginal distributions."""

    type: Literal["conditional_distribution"] = "conditional_distribution"
    parent: str
    target: str
    distributions: dict[str, DistributionSpec]


DependencySpec = Annotated[
    Union[GaussianCopulaDependency, CPTDependency, ConditionalDistributionDependency],
    Field(discriminator="type"),
]


class EntitySpec(BaseModel):
    """Canonical entity (table or document collection) specification."""

    count: int = Field(default=100, ge=1, le=1_000_000)
    fields: dict[str, FieldSpec]
    dependencies: list[DependencySpec] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)

    @field_validator("constraints")
    @classmethod
    def check_constraints_syntax(cls, v: list[str]) -> list[str]:
        for expr in v:
            validate_expression(expr)
        return v


class PrivacyPolicy(BaseModel):
    """Logical Privacy Policy controlling Analyzer protection and export checks.

    Profiles:
      - fidelity: minimal perturbation, preserves distributions closely.
      - balanced: default PII masking, rare category bucketing, 1%-99% clipping, mild noise.
      - privacy: aggressive PII masking, rare bucketing, 5%-95% clipping, stronger Laplace noise.
    """

    profile: Literal["fidelity", "balanced", "privacy"] = "balanced"
    mask_pii: bool = True
    excluded_fields: list[str] = Field(default_factory=list)
    min_category_count: int = Field(default=5, ge=1)
    min_category_freq: float = Field(default=0.02, ge=0.0, le=0.5)
    clip_lower_quantile: float = Field(default=0.01, ge=0.0, le=0.25)
    clip_upper_quantile: float = Field(default=0.99, ge=0.75, le=1.0)
    boundary_shift_ratio: float = Field(default=0.02, ge=0.0, le=0.25)
    noise_epsilon: Optional[float] = Field(default=2.0, gt=0.0)
    allow_export: bool = True

    @classmethod
    def from_profile(cls, profile: Literal["fidelity", "balanced", "privacy"]) -> "PrivacyPolicy":
        if profile == "fidelity":
            return cls(
                profile="fidelity",
                mask_pii=True,
                min_category_count=2,
                min_category_freq=0.005,
                clip_lower_quantile=0.0,
                clip_upper_quantile=1.0,
                boundary_shift_ratio=0.0,
                noise_epsilon=None,
            )
        if profile == "privacy":
            return cls(
                profile="privacy",
                mask_pii=True,
                min_category_count=10,
                min_category_freq=0.05,
                clip_lower_quantile=0.05,
                clip_upper_quantile=0.95,
                boundary_shift_ratio=0.05,
                noise_epsilon=0.8,
            )
        return cls(profile="balanced")


class GenerationPolicy(BaseModel):
    """Logical Generation Policy supplied in the target environment."""

    seed: int = Field(default=42, ge=0)
    counts: dict[str, int] = Field(default_factory=dict)
    conditions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    max_rejection_attempts: int = Field(default=500, ge=10, le=20_000)


class ModelMetadata(BaseModel):
    """Minimal portable metadata (never includes raw source records or secrets)."""

    mode: Literal["design", "learn", "hybrid"] = "design"
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    engine_version: str = "0.1.0"
    privacy_profile: Optional[str] = None
    notes: Optional[str] = None
    fit_summary: dict[str, Any] = Field(default_factory=dict)


class PortableModel(BaseModel):
    """Top-level portable model artifact (.caligo.toml / .caligo.json)."""

    version: str = "1.0"
    model_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    description: str = ""
    revision: int = Field(default=1, ge=1)
    entities: dict[str, EntitySpec]
    metadata: ModelMetadata = Field(default_factory=ModelMetadata)
    model_digest: str = ""

    @model_validator(mode="after")
    def ensure_digest(self) -> "PortableModel":
        if not self.model_digest:
            self.model_digest = self.compute_digest()
        return self

    def compute_digest(self) -> str:
        """Deterministic SHA-256 digest of the canonical schema & statistical parameters."""
        payload = {
            "version": self.version,
            "model_id": self.model_id,
            "revision": self.revision,
            "entities": {
                name: ent.model_dump(mode="json")
                for name, ent in sorted(self.entities.items())
            },
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
