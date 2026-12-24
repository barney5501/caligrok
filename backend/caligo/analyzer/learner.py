"""Caligo Analyzer — learns a PortableModel from tabular, relational, or nested data.

Faithfully implements the algorithms specified in the 10.12 Detailed Specification PDF:
  1. Continuous marginal fitting: tests Normal, Uniform, and Exponential via scipy.stats
     using both Kolmogorov-Smirnov (KS) and Anderson-Darling (AD) goodness-of-fit.
  2. Iterative Histogram-Based Sampling fallback: when no parametric distribution passes
     the KS+AD criteria, iteratively increases bin count from minimal bins until KS meets
     the threshold (capped at max_bins).
  3. Continuous-on-continuous dependencies: Gaussian Copula (rank-CDF -> norm.ppf ->
     PSD correlation matrix), with optional per-category correlation matrices.
  4. Discrete-on-discrete dependencies: Conditional Probability Tables (CPT).
  5. Mixed continuous-on-discrete dependencies: Conditional Distributions.
  6. Privacy masking applied at model-creation time (PII replacement, rare category
     bucketing, outlier clipping + boundary shifting, ephemeral Laplace noise).
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import ndtri

from caligo.core.schema import (
    CPTDependency,
    ConditionalDistributionDependency,
    DistributionSpec,
    EntitySpec,
    FieldSpec,
    GaussianCopulaDependency,
    ModelMetadata,
    PortableModel,
    PrivacyPolicy,
)
from caligo.privacy.engine import (
    clip_and_shift_numeric,
    detect_pii_generator,
    perturb_distribution,
    project_to_psd_correlation,
    sanitize_cpt_row,
    suppress_rare_categories,
)


def _histogram_cdf(x: np.ndarray, edges: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Evaluate piecewise-linear CDF of a histogram distribution at points x (vectorized)."""
    x = np.asarray(x, dtype=float)
    edges = np.asarray(edges, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(probs)])
    n_bins = len(probs)
    # Bin i covers [edges[i], edges[i+1]); later bins overwrite earlier ones, as in the sequential loop.
    idx = np.searchsorted(edges, x, side="right") - 1
    idx = np.clip(idx, 0, n_bins - 1)
    lo = edges[idx]
    hi = edges[idx + 1]
    width = hi - lo
    safe_width = np.where(width > 0, width, 1.0)
    inside = (x >= lo) & (x < hi)
    interp = cum[idx] + probs[idx] * ((x - lo) / safe_width)
    degenerate = cum[idx + 1]
    cdf = np.where(inside, np.where(width > 0, interp, degenerate), 0.0)
    # Points below the first edge are outside every bin (and idx was clipped to 0).
    cdf = np.where(x < edges[0], 0.0, cdf)
    cdf[x >= edges[-1]] = 1.0
    return cdf


def fit_histogram_iterative(
    values: np.ndarray,
    ks_threshold: float = 0.08,
    min_bins: int = 5,
    max_bins: int = 25,
) -> tuple[DistributionSpec, float]:
    """Iteratively fit a minimal-bin histogram until KS <= ks_threshold or max_bins reached."""
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmax <= vmin:
        edges = [vmin, vmin + 1e-6]
        return DistributionSpec(kind="histogram", bin_edges=edges, probabilities=[1.0], min=vmin, max=vmax), 0.0

    best_spec: DistributionSpec | None = None
    best_ks = 1.0
    sorted_vals = np.sort(values)
    emp_cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)

    for n_bins in range(min_bins, max_bins + 1, 2):
        counts, edges = np.histogram(values, bins=n_bins, range=(vmin, vmax))
        probs = counts / max(counts.sum(), 1)
        hist_cdf = _histogram_cdf(sorted_vals, edges, probs)
        ks_stat = float(np.max(np.abs(emp_cdf - hist_cdf)))
        if ks_stat < best_ks:
            best_ks = ks_stat
            best_spec = DistributionSpec(
                kind="histogram",
                bin_edges=[float(e) for e in edges],
                probabilities=[float(p) for p in probs],
                min=vmin,
                max=vmax,
            )
        if ks_stat <= ks_threshold:
            break

    assert best_spec is not None
    return best_spec, best_ks


def _ad_passes(values: np.ndarray, dist_name: str) -> bool:
    """Check Anderson-Darling tail goodness-of-fit at 5% significance level."""
    if len(values) < 15:
        return True
    try:
        if dist_name == "normal":
            res = stats.anderson(values, dist="norm", method="interpolate")
            return bool(res.pvalue >= 0.05)
        if dist_name == "exponential":
            shifted = values - float(np.min(values))
            if np.all(shifted <= 0):
                return False
            res = stats.anderson(shifted, dist="expon", method="interpolate")
            return bool(res.pvalue >= 0.05)
        if dist_name == "uniform":
            # Map uniform to normal via PIT and run AD tail check
            vmin, vmax = float(np.min(values)), float(np.max(values))
            if vmax <= vmin:
                return False
            u = np.clip((values - vmin) / (vmax - vmin), 1e-4, 1.0 - 1e-4)
            z = ndtri(u)
            res = stats.anderson(z, dist="norm", method="interpolate")
            return bool(res.pvalue >= 0.05)
    except Exception:
        return False
    return False


def fit_continuous_distribution(
    values: np.ndarray,
    ks_threshold: float = 0.10,
) -> tuple[DistributionSpec, dict[str, Any]]:
    """Fit Normal, Uniform, or Exponential using KS + Anderson-Darling; fallback to Histogram."""
    if len(values) == 0:
        return DistributionSpec(kind="uniform", min=0.0, max=1.0), {"selected": "uniform", "ks": 0.0}

    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmax - vmin < 1e-12:
        return (
            DistributionSpec(kind="uniform", min=vmin, max=vmax),
            {"selected": "uniform", "ks": 0.0, "ad_passed": True},
        )

    candidates: list[tuple[float, bool, DistributionSpec, str]] = []

    # 1. Normal
    mu, sigma = stats.norm.fit(values)
    if sigma > 1e-9:
        ks_n = float(stats.kstest(values, stats.norm(loc=mu, scale=sigma).cdf).statistic)
        ad_n = _ad_passes(values, "normal")
        candidates.append((
            ks_n,
            ad_n,
            DistributionSpec(kind="normal", mean=float(mu), std=float(sigma), min=vmin, max=vmax),
            "normal",
        ))

    # 2. Uniform
    loc_u, scale_u = stats.uniform.fit(values)
    if scale_u > 1e-9:
        ks_u = float(stats.kstest(values, stats.uniform(loc=loc_u, scale=scale_u).cdf).statistic)
        ad_u = _ad_passes(values, "uniform")
        candidates.append((
            ks_u,
            ad_u,
            DistributionSpec(kind="uniform", min=float(loc_u), max=float(loc_u + scale_u)),
            "uniform",
        ))

    # 3. Exponential
    loc_e, scale_e = stats.expon.fit(values, floc=vmin)
    if scale_e > 1e-9:
        ks_e = float(stats.kstest(values, stats.expon(loc=loc_e, scale=scale_e).cdf).statistic)
        ad_e = _ad_passes(values, "exponential")
        candidates.append((
            ks_e,
            ad_e,
            DistributionSpec(kind="exponential", rate=float(1.0 / scale_e), loc=float(loc_e), min=vmin, max=vmax),
            "exponential",
        ))

    # Pick best parametric candidate passing both KS <= threshold and AD
    passing = [c for c in candidates if c[0] <= ks_threshold and c[1]]
    if passing:
        passing.sort(key=lambda c: c[0])
        ks_val, ad_ok, spec, name = passing[0]
        return spec, {"selected": name, "ks": round(ks_val, 4), "ad_passed": ad_ok}

    # Fallback: iterative Histogram-Based Sampling (PDF spec)
    hist_spec, hist_ks = fit_histogram_iterative(values, ks_threshold=min(ks_threshold, 0.08))
    return hist_spec, {
        "selected": "histogram",
        "ks": round(hist_ks, 4),
        "bins": len(hist_spec.probabilities or []),
        "ad_passed": False,
    }


def _infer_field_kind(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "string"
    if all(isinstance(v, dict) for v in non_null):
        return "object"
    if all(isinstance(v, list) for v in non_null):
        return "array"
    if all(isinstance(v, bool) for v in non_null):
        return "boolean"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "integer"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "float"
    return "categorical"


def _cramers_v(xs: list[Any], ys: list[Any]) -> float:
    """Compute Cramér's V association between two discrete variables."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 10:
        return 0.0
    x_vals = sorted({p[0] for p in pairs}, key=str)
    y_vals = sorted({p[1] for p in pairs}, key=str)
    if len(x_vals) < 2 or len(y_vals) < 2:
        return 0.0
    xi = {v: i for i, v in enumerate(x_vals)}
    yi = {v: i for i, v in enumerate(y_vals)}
    table = np.zeros((len(x_vals), len(y_vals)), dtype=float)
    for x, y in pairs:
        table[xi[x], yi[y]] += 1.0
    chi2 = float(stats.chi2_contingency(table, correction=False)[0])
    n = table.sum()
    min_dim = min(table.shape) - 1
    if n <= 0 or min_dim <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def _eta_squared(cats: list[Any], nums: list[Any]) -> float:
    """Compute ANOVA eta-squared (variance of continuous target explained by categorical parent)."""
    groups: dict[Any, list[float]] = defaultdict(list)
    for c, y in zip(cats, nums):
        if c is not None and isinstance(y, (int, float)) and not isinstance(y, bool):
            groups[c].append(float(y))
    n_total = sum(len(g) for g in groups.values())
    if len(groups) < 2 or n_total < 15:
        return 0.0
    all_vals = np.concatenate([np.asarray(g, dtype=float) for g in groups.values()])
    grand_mean = float(np.mean(all_vals))
    ss_total = float(np.sum((all_vals - grand_mean) ** 2))
    if ss_total <= 1e-12:
        return 0.0
    ss_between = 0.0
    for g in groups.values():
        ss_between += len(g) * (float(np.mean(g)) - grand_mean) ** 2
    return float(ss_between / ss_total)


def _numeric_column(values: list[Any]) -> np.ndarray:
    """Convert a raw column to float array with non-numeric / boolean / missing entries as NaN."""
    return np.array(
        [float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan for v in values],
        dtype=float,
    )


def _fit_gaussian_copula_matrix(
    records: list[dict[str, Any]],
    fields: list[str],
    columns: dict[str, list[Any]] | None = None,
    row_index: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate Gaussian Copula correlation matrix via empirical rank-CDF -> norm.ppf.

    ``columns`` may supply pre-extracted raw columns (one list per field) to avoid re-scanning
    ``records``; ``row_index`` optionally restricts the estimation to a subset of rows.
    """
    cols = []
    for f in fields:
        if columns is not None and f in columns:
            raw = columns[f] if row_index is None else [columns[f][i] for i in row_index]
        else:
            raw = [r.get(f) for r in records]
        arr = _numeric_column(raw)
        # Impute NaNs with column median for copula estimation
        med = float(np.nanmedian(arr)) if not np.all(np.isnan(arr)) else 0.0
        arr = np.where(np.isnan(arr), med, arr)
        # Empirical rank CDF mapped to (0, 1) -> standard normal latent space
        ranks = stats.rankdata(arr, method="average")
        u = ranks / (len(arr) + 1.0)
        z = ndtri(np.clip(u, 1e-5, 1.0 - 1e-5))
        cols.append(z)

    z_mat = np.vstack(cols)  # shape (d, n)
    if z_mat.shape[1] < 3:
        return np.eye(len(fields))
    corr = np.corrcoef(z_mat)
    corr = np.nan_to_num(corr, nan=0.0)
    return project_to_psd_correlation(corr)


def _learn_field_spec(
    field_name: str,
    values: list[Any],
    policy: PrivacyPolicy,
    fit_notes: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> FieldSpec:
    total = len(values)
    non_null = [v for v in values if v is not None]
    null_rate = (total - len(non_null)) / max(total, 1)
    kind = _infer_field_kind(values)

    # PII detection & masking
    if policy.mask_pii and kind in {"categorical", "string"}:
        pii_gen = detect_pii_generator(field_name, non_null)
        if pii_gen:
            fit_notes[field_name] = {"pii_masked": True, "generator": pii_gen}
            return FieldSpec(
                type="string",
                nullable=null_rate > 0,
                null_rate=round(null_rate, 4),
                generator=pii_gen,
                pii=True,
            )

    # Primary key heuristic (sequential or unique integer id)
    if (
        field_name == "id"
        and kind == "integer"
        and len(non_null) == total
        and len(set(non_null)) == total
    ):
        return FieldSpec(type="integer", primary_key=True, nullable=False, null_rate=0.0)

    if kind in {"integer", "float"}:
        arr = np.array([float(v) for v in non_null], dtype=float)
        clipped, lo, hi = clip_and_shift_numeric(arr, policy)
        dist, info = fit_continuous_distribution(clipped)
        dist = perturb_distribution(dist, len(clipped), policy, rng=rng)
        fit_notes[field_name] = info
        decimals = 0 if kind == "integer" else 2
        return FieldSpec(
            type=kind,
            nullable=null_rate > 0,
            null_rate=round(null_rate, 4),
            distribution=dist,
            min=round(lo, decimals) if kind == "float" else float(round(lo)),
            max=round(hi, decimals) if kind == "float" else float(round(hi)),
            decimals=decimals,
        )

    if kind == "boolean":
        p_true = sum(1 for v in non_null if bool(v)) / max(len(non_null), 1)
        return FieldSpec(
            type="boolean",
            nullable=null_rate > 0,
            null_rate=round(null_rate, 4),
            distribution=DistributionSpec(kind="boolean", p_true=round(p_true, 4)),
        )

    if kind == "object":
        sub_keys = sorted({k for obj in non_null for k in obj.keys()})
        sub_fields: dict[str, FieldSpec] = {}
        for sk in sub_keys:
            sub_vals = [obj.get(sk) for obj in non_null]
            sub_fields[sk] = _learn_field_spec(sk, sub_vals, policy, fit_notes, rng=rng)
        return FieldSpec(
            type="object",
            nullable=null_rate > 0,
            null_rate=round(null_rate, 4),
            fields=sub_fields,
        )

    if kind == "array":
        lengths = [len(arr) for arr in non_null]
        len_counts = Counter(lengths)
        tot_len = max(sum(len_counts.values()), 1)
        len_probs = {int(k): round(v / tot_len, 4) for k, v in sorted(len_counts.items())}
        flat_items = [item for arr in non_null for item in arr]
        item_spec = (
            _learn_field_spec(f"{field_name}_item", flat_items, policy, fit_notes, rng=rng)
            if flat_items
            else FieldSpec(type="string", generator="skill")
        )
        return FieldSpec(
            type="array",
            nullable=null_rate > 0,
            null_rate=round(null_rate, 4),
            item_field=item_spec,
            min_items=min(lengths) if lengths else 0,
            max_items=max(lengths) if lengths else 3,
            length_probabilities=len_probs,
        )

    # Categorical / string
    counts = Counter(non_null)
    cats, probs, suppressed = suppress_rare_categories(counts, policy)
    dist = DistributionSpec(kind="categorical", categories=cats, probabilities=probs)
    dist = perturb_distribution(dist, len(non_null), policy, rng=rng)
    fit_notes[field_name] = {
        "categories": len(cats),
        "suppressed_rare_categories": suppressed,
    }
    return FieldSpec(
        type="categorical",
        nullable=null_rate > 0,
        null_rate=round(null_rate, 4),
        distribution=dist,
    )


def learn_portable_model(
    datasets: dict[str, list[dict[str, Any]]],
    model_id: str,
    description: str = "",
    policy: PrivacyPolicy | None = None,
    revision: int = 1,
    seed: int | None = None,
) -> PortableModel:
    """Learn a complete PortableModel from one or more entity datasets.

    Args:
        seed: Optional experimental RNG seed for reproducible parameter perturbation.
            Defaults to None, which preserves production OS CSPRNG randomness for
            ephemeral Laplace noise (separating experimental reproducibility from privacy).
    """
    t0 = time.perf_counter()
    pol = policy or PrivacyPolicy.from_profile("balanced")
    fit_rng = np.random.default_rng(seed) if seed is not None else None
    excluded = set(pol.excluded_fields)

    entities: dict[str, EntitySpec] = {}
    fit_summary: dict[str, Any] = {}

    # Collect primary key value sets for FK discovery across entities
    pk_values: dict[str, set[Any]] = {}
    for ent_name, records in datasets.items():
        if records and "id" in records[0]:
            ids = {r.get("id") for r in records if r.get("id") is not None}
            if len(ids) == len(records):
                pk_values[ent_name] = ids

    for ent_name, records in datasets.items():
        if not records:
            raise ValueError(f"Entity '{ent_name}' has no records to learn from")

        field_names = [k for k in records[0].keys() if k not in excluded]
        # Extract every column once per entity; reused by marginal fitting and dependency learning.
        columns: dict[str, list[Any]] = {fname: [r.get(fname) for r in records] for fname in field_names}
        ent_fit_notes: dict[str, Any] = {}
        fields: dict[str, FieldSpec] = {}

        for fname in field_names:
            vals = columns[fname]
            # Check FK reference across other entities
            fk_target = None
            if fname.endswith("_id") and fname != "id":
                non_null_vals = {v for v in vals if v is not None}
                if non_null_vals:
                    for other_ent, other_pks in pk_values.items():
                        if other_ent == ent_name:
                            continue
                        overlap = len(non_null_vals & other_pks) / len(non_null_vals)
                        if overlap >= 0.8:
                            fk_target = f"{other_ent}.id"
                            break
            if fk_target:
                null_rate = sum(1 for v in vals if v is None) / max(len(vals), 1)
                fields[fname] = FieldSpec(
                    type="integer",
                    nullable=null_rate > 0,
                    null_rate=round(null_rate, 4),
                    reference=fk_target,
                )
                ent_fit_notes[fname] = {"inferred_reference": fk_target}
            else:
                fields[fname] = _learn_field_spec(fname, vals, pol, ent_fit_notes, rng=fit_rng)

        dependencies: list[Any] = []

        # Identify continuous and categorical fields eligible for dependency learning
        cont_fields = [
            f
            for f, fs in fields.items()
            if fs.type in {"integer", "float"}
            and not fs.primary_key
            and not fs.reference
            and fs.distribution is not None
        ]
        cat_fields = [
            f
            for f, fs in fields.items()
            if fs.type == "categorical"
            and not fs.pii
            and fs.distribution is not None
            and fs.distribution.categories
            and len(fs.distribution.categories) >= 2
        ]

        # 1. Discrete-on-Discrete: CPT (pick strongest correlated pairs, avoid cycles)
        used_cpt_targets: set[str] = set()
        if len(cat_fields) >= 2:
            pairs_scored = []
            for i in range(len(cat_fields)):
                for j in range(i + 1, len(cat_fields)):
                    a, b = cat_fields[i], cat_fields[j]
                    v = _cramers_v(columns[a], columns[b])
                    if v >= 0.15:
                        pairs_scored.append((v, a, b))
            pairs_scored.sort(reverse=True)
            for v, parent, target in pairs_scored:
                if target in used_cpt_targets:
                    continue
                allowed_parent = set(fields[parent].distribution.categories or [])  # type: ignore[union-attr]
                allowed_target = set(fields[target].distribution.categories or [])  # type: ignore[union-attr]
                allowed_parent_str = {str(c) for c in allowed_parent}
                allowed_target_str = {str(c) for c in allowed_target}
                cond_counts: dict[str, Counter[str]] = defaultdict(Counter)
                for pv, tv in zip(columns[parent], columns[target]):
                    if pv is None or tv is None:
                        continue
                    p_key = str(pv if pv in allowed_parent else "__OTHER__")
                    t_key = str(tv if tv in allowed_target else "__OTHER__")
                    if p_key in allowed_parent_str and t_key in allowed_target_str:
                        cond_counts[p_key][t_key] += 1
                table: dict[str, dict[str, float]] = {}
                for p_key, ctr in cond_counts.items():
                    row = sanitize_cpt_row(dict(ctr), pol, allowed_target_str, rng=fit_rng)
                    if row:
                        table[p_key] = row
                if table:
                    dependencies.append(CPTDependency(parents=[parent], target=target, table=table))
                    used_cpt_targets.add(target)

        # 2. Mixed Continuous-on-Discrete: Conditional Distributions
        cond_targets: set[str] = set()
        best_condition_parent: str | None = None
        if cat_fields and cont_fields:
            for cf in cont_fields:
                best_eta = 0.0
                best_cat = None
                for cat in cat_fields:
                    eta = _eta_squared(columns[cat], columns[cf])
                    if eta > best_eta:
                        best_eta = eta
                        best_cat = cat
                if best_cat and best_eta >= 0.12:
                    allowed_cats = list(fields[best_cat].distribution.categories or [])  # type: ignore[union-attr]
                    per_cat_dists: dict[str, DistributionSpec] = {}
                    for cat_val in allowed_cats:
                        sub_vals = np.array(
                            [
                                float(v)
                                for c, v in zip(columns[best_cat], columns[cf])
                                if c == cat_val and isinstance(v, (int, float)) and not isinstance(v, bool)
                            ],
                            dtype=float,
                        )
                        min_sub_n = max(8, pol.min_category_count)
                        if len(sub_vals) >= min_sub_n:
                            clipped, _, _ = clip_and_shift_numeric(sub_vals, pol)
                            d_spec, _ = fit_continuous_distribution(clipped)
                            d_spec = perturb_distribution(d_spec, len(clipped), pol, rng=fit_rng)
                            per_cat_dists[str(cat_val)] = d_spec
                    if len(per_cat_dists) >= 2:
                        dependencies.append(
                            ConditionalDistributionDependency(
                                parent=best_cat, target=cf, distributions=per_cat_dists
                            )
                        )
                        cond_targets.add(cf)
                        if best_condition_parent is None:
                            best_condition_parent = best_cat

        # 3. Continuous-on-Continuous: Gaussian Copula (with optional per-category correlations)
        if len(cont_fields) >= 2:
            corr = _fit_gaussian_copula_matrix(records, cont_fields, columns=columns)
            per_cat_corrs: dict[str, list[list[float]]] | None = None
            cond_field_for_copula: str | None = None
            if best_condition_parent:
                allowed_cats = list(fields[best_condition_parent].distribution.categories or [])  # type: ignore[union-attr]
                sub_corrs: dict[str, list[list[float]]] = {}
                for cat_val in allowed_cats:
                    sub_idx = np.flatnonzero(
                        np.fromiter(
                            (c == cat_val for c in columns[best_condition_parent]),
                            dtype=bool,
                            count=len(records),
                        )
                    )
                    if len(sub_idx) >= max(20, len(cont_fields) * 4):
                        sc = _fit_gaussian_copula_matrix([], cont_fields, columns=columns, row_index=sub_idx)
                        sub_corrs[str(cat_val)] = [[round(float(x), 4) for x in row] for row in sc]
                if len(sub_corrs) >= 2:
                    cond_field_for_copula = best_condition_parent
                    per_cat_corrs = sub_corrs

            dependencies.append(
                GaussianCopulaDependency(
                    fields=cont_fields,
                    correlation_matrix=[[round(float(x), 4) for x in row] for row in corr],
                    condition_field=cond_field_for_copula,
                    per_category_correlations=per_cat_corrs,
                )
            )

        entities[ent_name] = EntitySpec(
            count=len(records),
            fields=fields,
            dependencies=dependencies,
            constraints=[],
        )
        fit_summary[ent_name] = {
            "rows_analyzed": len(records),
            "fields": ent_fit_notes,
            "dependencies_learned": len(dependencies),
        }

    fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    fit_summary["fit_time_ms"] = fit_ms

    model = PortableModel(
        version="1.0",
        model_id=model_id,
        description=description,
        revision=revision,
        entities=entities,
        metadata=ModelMetadata(
            mode="learn",
            privacy_profile=pol.profile,
            fit_summary=fit_summary,
        ),
    )
    model.model_digest = model.compute_digest()
    return model
