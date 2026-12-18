"""Privacy transformations during learning and pre-export Model Sanitizer."""

from __future__ import annotations

import re
import secrets
from typing import Any

import numpy as np

from caligo.core.schema import (
    DistributionSpec,
    GaussianCopulaDependency,
    PortableModel,
    PrivacyPolicy,
)

PII_NAME_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(^|_)(e?mail|email_address)($|_)", re.I), "email"),
    (re.compile(r"(^|_)(phone|mobile|tel|telephone)($|_)", re.I), "phone"),
    (re.compile(r"(^|_)(full_?name|person_?name|employee_?name|customer_?name)($|_)", re.I), "full_name"),
    (re.compile(r"(^|_)(first_?name|given_?name)($|_)", re.I), "first_name"),
    (re.compile(r"(^|_)(last_?name|surname|family_?name)($|_)", re.I), "last_name"),
    (re.compile(r"(^|_)(ssn|tz|teudat|national_?id|passport|credit_?card)($|_)", re.I), "code"),
    (re.compile(r"(^|_)(street|address|home_?address)($|_)", re.I), "street_address"),
]

EMAIL_VALUE_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_VALUE_RE = re.compile(r"^\+?\d[\d\-\s]{6,15}\d$")

SECRET_KEY_PATTERNS = re.compile(
    r"(password|passwd|secret|token|api_?key|private_?key|connection_?string|dsn|credential)",
    re.I,
)


def detect_pii_generator(field_name: str, sample_values: list[Any]) -> str | None:
    """Detect direct PII by field name heuristics or value patterns; return safe semantic generator."""
    for pat, gen in PII_NAME_PATTERNS:
        if pat.search(field_name):
            return gen

    str_vals = [str(v).strip() for v in sample_values if v is not None and str(v).strip()][:50]
    if not str_vals:
        return None
    email_hits = sum(1 for v in str_vals if EMAIL_VALUE_RE.match(v))
    if email_hits / len(str_vals) >= 0.6:
        return "email"
    phone_hits = sum(1 for v in str_vals if PHONE_VALUE_RE.match(v))
    if phone_hits / len(str_vals) >= 0.6:
        return "phone"
    return None


def ephemeral_laplace_noise(scale: float, rng: np.random.Generator | None = None) -> float:
    """Draw Laplace noise from an ephemeral OS CSPRNG (or explicit experimental rng)."""
    if scale <= 0:
        return 0.0
    if rng is None:
        seed = secrets.randbits(128)
        rng = np.random.default_rng(seed)
    return float(rng.laplace(loc=0.0, scale=scale))


def clip_and_shift_numeric(
    values: np.ndarray, policy: PrivacyPolicy
) -> tuple[np.ndarray, float, float]:
    """Clip outliers to policy quantiles and shift exposed min/max inward."""
    if len(values) == 0:
        return values, 0.0, 0.0
    lo = float(np.quantile(values, policy.clip_lower_quantile))
    hi = float(np.quantile(values, policy.clip_upper_quantile))
    if hi < lo:
        lo, hi = hi, lo
    clipped = np.clip(values, lo, hi)
    span = hi - lo
    if span > 0 and policy.boundary_shift_ratio > 0:
        shift = span * policy.boundary_shift_ratio
        lo_shifted = lo + shift
        hi_shifted = hi - shift
        if lo_shifted < hi_shifted:
            lo, hi = lo_shifted, hi_shifted
            clipped = np.clip(clipped, lo, hi)
    return clipped, lo, hi


def suppress_rare_categories(
    counts: dict[Any, int], policy: PrivacyPolicy
) -> tuple[list[Any], list[float], int]:
    """Bucket rare categories below policy count/frequency thresholds into '__OTHER__'."""
    total = sum(counts.values())
    if total == 0:
        return [], [], 0

    kept: dict[Any, int] = {}
    suppressed_total = 0
    suppressed_categories = 0
    for cat, cnt in counts.items():
        freq = cnt / total
        if cnt < policy.min_category_count or freq < policy.min_category_freq:
            suppressed_total += cnt
            suppressed_categories += 1
        else:
            kept[cat] = cnt

    if suppressed_total > 0:
        if kept:
            kept["__OTHER__"] = kept.get("__OTHER__", 0) + suppressed_total
        else:
            # If every category was rare (tiny sample), keep top categories without dropping all
            for cat, cnt in sorted(counts.items(), key=lambda kv: -kv[1])[:5]:
                kept[cat] = cnt
            suppressed_categories = 0

    kept_total = sum(kept.values())
    cats = list(kept.keys())
    probs = [cnt / kept_total for cnt in kept.values()]
    return cats, probs, suppressed_categories


def perturb_distribution(
    dist: DistributionSpec,
    sample_size: int,
    policy: PrivacyPolicy,
    rng: np.random.Generator | None = None,
) -> DistributionSpec:
    """Apply bounded Laplace perturbation to learned numeric parameters when noise_epsilon is set.

    Note: Per-statistic noise reduces parameter memorization but does NOT constitute
    a formal end-to-end Differential Privacy guarantee over the entire dataset.
    """
    if policy.noise_epsilon is None or sample_size <= 0:
        return dist

    d = dist.model_copy(deep=True)
    eps = policy.noise_epsilon
    span = (
        (d.max - d.min)
        if (d.min is not None and d.max is not None and d.max > d.min)
        else (abs(d.std or 1.0) * 4.0)
    )
    sensitivity = max(span / max(sample_size, 1), 1e-6)
    scale = sensitivity / eps

    if d.kind == "normal" and d.mean is not None and d.std is not None:
        d.mean = float(d.mean + ephemeral_laplace_noise(scale, rng=rng))
        d.std = float(max(1e-6, d.std + ephemeral_laplace_noise(scale * 0.5, rng=rng)))
    elif d.kind == "exponential" and d.rate is not None:
        mean_est = 1.0 / d.rate
        noisy_mean = max(1e-6, mean_est + ephemeral_laplace_noise(scale, rng=rng))
        d.rate = float(1.0 / noisy_mean)
    elif d.kind == "histogram" and d.probabilities is not None:
        noisy_probs = [
            max(1e-6, p + ephemeral_laplace_noise(1.0 / (max(sample_size, 1) * eps), rng=rng))
            for p in d.probabilities
        ]
        s = sum(noisy_probs)
        d.probabilities = [p / s for p in noisy_probs]
    elif d.kind == "categorical" and d.probabilities is not None:
        noisy_probs = [
            max(1e-6, p + ephemeral_laplace_noise(1.0 / (max(sample_size, 1) * eps), rng=rng))
            for p in d.probabilities
        ]
        s = sum(noisy_probs)
        d.probabilities = [p / s for p in noisy_probs]
    return d



def sanitize_cpt_row(
    counts: dict[str, int],
    policy: PrivacyPolicy,
    allowed_target_str: set[str],
    rng: np.random.Generator | None = None,
) -> dict[str, float] | None:
    """Suppress rare joint CPT cells and optionally perturb kept probabilities.

    Mitigates Threat Model 2 (Portable TOML) disclosure of singleton/rare joint
    parent->target combinations that are individually frequent marginally.
    Under fidelity profile (min_category_count <= 1, noise_epsilon is None),
    this is a no-op.
    """
    tot = sum(counts.values())
    if tot <= 0:
        return None
    min_cnt = policy.min_category_count
    if min_cnt > 1 and tot < min_cnt:
        return None

    kept: dict[str, int] = {}
    suppressed_mass = 0
    for tk, cnt in counts.items():
        if min_cnt > 1 and cnt < min_cnt:
            suppressed_mass += cnt
        else:
            kept[tk] = cnt

    if suppressed_mass > 0 and "__OTHER__" in allowed_target_str:
        kept["__OTHER__"] = kept.get("__OTHER__", 0) + suppressed_mass

    if not kept:
        return None

    kept_tot = sum(kept.values())
    probs = {tk: cnt / kept_tot for tk, cnt in kept.items()}

    if policy.noise_epsilon is not None and kept_tot > 0:
        scale = 1.0 / (max(kept_tot, 1) * policy.noise_epsilon)
        noisy = {
            tk: max(1e-6, p + ephemeral_laplace_noise(scale, rng=rng))
            for tk, p in probs.items()
        }
        s = sum(noisy.values())
        probs = {tk: v / s for tk, v in noisy.items()}

    # Round and renormalize so rows sum cleanly to ~1.0
    rounded = {tk: round(p, 4) for tk, p in probs.items()}
    s_r = sum(rounded.values())
    if s_r <= 0:
        return None
    return rounded


def project_to_psd_correlation(matrix: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix to the nearest valid PSD correlation matrix."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, 1e-6, None)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.clip(np.diag(psd), 1e-12, None))
    corr = psd / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -0.9999, 0.9999)


def audit_portable_model(model: PortableModel) -> dict[str, Any]:
    """Model Sanitizer: audit a PortableModel before saving or exporting.

    Checks:
      1. No secret/credential-like keys in metadata or field names.
      2. No unmasked PII fields storing raw categorical vocabularies.
      3. Valid positive semi-definite Gaussian Copula correlation matrices.
      4. Valid foreign-key reference targets.
      5. Digest integrity.
    """
    findings: list[dict[str, str]] = []
    blockers = 0

    # 1. Secret scan in metadata
    meta_dump = str(model.metadata.model_dump())
    if SECRET_KEY_PATTERNS.search(meta_dump):
        findings.append({
            "severity": "error",
            "code": "SECRET_LIKE_METADATA",
            "message": "Metadata contains secret/credential-like keyword; remove before export.",
        })
        blockers += 1

    # 2. Per-entity checks
    for ent_name, ent in model.entities.items():
        for fname, fspec in ent.fields.items():
            if SECRET_KEY_PATTERNS.search(fname):
                findings.append({
                    "severity": "warning",
                    "code": "SENSITIVE_FIELD_NAME",
                    "message": f"Field '{ent_name}.{fname}' has a credential-like name.",
                })
            if fspec.pii and fspec.distribution and fspec.distribution.kind == "categorical":
                findings.append({
                    "severity": "error",
                    "code": "UNMASKED_PII_VOCABULARY",
                    "message": f"PII field '{ent_name}.{fname}' stores a categorical vocabulary instead of a synthetic generator.",
                })
                blockers += 1
            if fspec.reference:
                parts = fspec.reference.split(".")
                if len(parts) != 2 or parts[0] not in model.entities or parts[1] not in model.entities[parts[0]].fields:
                    findings.append({
                        "severity": "error",
                        "code": "BROKEN_REFERENCE",
                        "message": f"Field '{ent_name}.{fname}' references unknown target '{fspec.reference}'.",
                    })
                    blockers += 1
            if fspec.distribution and fspec.distribution.kind == "categorical" and fspec.distribution.probabilities:
                min_p = min(fspec.distribution.probabilities)
                if min_p < 0.005:
                    findings.append({
                        "severity": "warning",
                        "code": "RARE_CATEGORY_PRESENT",
                        "message": f"Field '{ent_name}.{fname}' has a rare category (p={min_p:.4f} < 0.005).",
                    })

        for dep in ent.dependencies:
            if isinstance(dep, GaussianCopulaDependency):
                missing = [f for f in dep.fields if f not in ent.fields]
                if missing:
                    findings.append({
                        "severity": "error",
                        "code": "COPULA_UNKNOWN_FIELD",
                        "message": f"Copula in '{ent_name}' references unknown fields: {missing}.",
                    })
                    blockers += 1
                else:
                    mat = np.array(dep.correlation_matrix, dtype=float)
                    eigvals = np.linalg.eigvalsh(0.5 * (mat + mat.T))
                    if float(np.min(eigvals)) < -1e-6:
                        findings.append({
                            "severity": "error",
                            "code": "NON_PSD_CORRELATION",
                            "message": f"Copula matrix in '{ent_name}' for {dep.fields} is not PSD (min eig={np.min(eigvals):.4f}).",
                        })
                        blockers += 1

    # 3. Digest verification
    expected_digest = model.compute_digest()
    if model.model_digest and model.model_digest != expected_digest:
        findings.append({
            "severity": "error",
            "code": "DIGEST_MISMATCH",
            "message": f"Model digest mismatch (stored={model.model_digest}, computed={expected_digest}).",
        })
        blockers += 1

    return {
        "passed": blockers == 0,
        "blocker_count": blockers,
        "warning_count": sum(1 for f in findings if f["severity"] == "warning"),
        "findings": findings,
        "digest": expected_digest,
    }
