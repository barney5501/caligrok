"""Caligo Evaluation & Explainability Engine.

Computes statistical quality, privacy, and functional correctness metrics against
the exact success thresholds in the 10.12 Detailed Specification PDF, paired with
structured Explainability Cards (formula, interpretation, limitations).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from scipy import stats

from caligo.core.constraints import check_constraints
from caligo.core.schema import (
    CPTDependency,
    ConditionalDistributionDependency,
    GenerationPolicy,
    PortableModel,
)
from caligo.generator.engine import generate_dataset
from caligo.privacy.checks import (
    compute_dcr_ratio,
    compute_exact_match_rate,
    compute_outlier_leakage,
    compute_singling_out_risk,
)
from caligo.privacy.engine import audit_portable_model


def _card(
    metric: str,
    category: str,
    value: float | None,
    threshold: str,
    status: str,
    formula: str,
    interpretation: str,
    limitations: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "metric": metric,
        "category": category,
        "value": round(value, 4) if isinstance(value, float) else value,
        "threshold": threshold,
        "status": status,
        "formula": formula,
        "interpretation": interpretation,
        "limitations": limitations,
        "details": details or {},
    }


def _tvd_and_jsd(real_vals: list[Any], syn_vals: list[Any]) -> tuple[float, float]:
    c_r = Counter(real_vals)
    c_s = Counter(syn_vals)
    keys = sorted(set(c_r.keys()) | set(c_s.keys()), key=str)
    nr = max(sum(c_r.values()), 1)
    ns = max(sum(c_s.values()), 1)
    p = np.array([c_r.get(k, 0) / nr for k in keys], dtype=float)
    q = np.array([c_s.get(k, 0) / ns for k in keys], dtype=float)
    tvd = float(0.5 * np.sum(np.abs(p - q)))
    m = 0.5 * (p + q)
    # Safe KL divergence for JSD
    kl_pm = float(np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p / np.maximum(m, 1e-12), 1.0)), 0.0)))
    kl_qm = float(np.sum(np.where(q > 0, q * np.log2(np.where(q > 0, q / np.maximum(m, 1e-12), 1.0)), 0.0)))
    jsd = float(0.5 * (kl_pm + kl_qm))
    return tvd, jsd


def evaluate_model_and_data(
    model: PortableModel,
    synthetic_data: dict[str, list[dict[str, Any]]] | None = None,
    source_data: dict[str, list[dict[str, Any]]] | None = None,
    holdout_data: dict[str, list[dict[str, Any]]] | None = None,
    seed: int = 42,
    sample_size: int | None = None,
) -> dict[str, Any]:
    """Run full evaluation (structural, determinism, privacy, statistical) and return Explainability Cards."""
    counts = {e: (sample_size or spec.count) for e, spec in model.entities.items()}
    if synthetic_data is None:
        gen_out = generate_dataset(model, GenerationPolicy(seed=seed, counts=counts))
        synthetic_data = gen_out["data"]
        throughput_rps = gen_out["throughput_rps"]
        gen_time_ms = gen_out["generation_time_ms"]
    else:
        throughput_rps = None
        gen_time_ms = None

    cards: list[dict[str, Any]] = []

    # --- 1. Model Sanitizer (always) ---
    audit = audit_portable_model(model)
    cards.append(
        _card(
            metric="Model Sanitizer Audit",
            category="privacy",
            value=float(audit["blocker_count"]),
            threshold="0 blockers",
            status="PASS" if audit["passed"] else "FAIL",
            formula="count(blocker_findings: secrets, unmasked PII, broken FKs, non-PSD Copula, digest mismatch)",
            interpretation="Verifies the portable model artifact is safe to export and structurally sound without raw records or secrets.",
            limitations="Static artifact inspection does not replace empirical disclosure checks against source records.",
            details=audit,
        )
    )

    # --- 2. Determinism (always) ---
    det_counts = {e: min(25, len(synthetic_data.get(e, [])) or spec.count) for e, spec in model.entities.items()}
    run1 = generate_dataset(model, GenerationPolicy(seed=seed, counts=det_counts))["data"]
    run2 = generate_dataset(model, GenerationPolicy(seed=seed, counts=det_counts))["data"]
    det_match = 1.0 if run1 == run2 else 0.0
    cards.append(
        _card(
            metric="Determinism (Reproducibility)",
            category="correctness",
            value=det_match,
            threshold="1.00 (100%)",
            status="PASS" if det_match == 1.0 else "FAIL",
            formula="I(Generate(model, seed, config) == Generate(model, seed, config))",
            interpretation="1.0 means identical records are reproduced across repeated runs with the same model revision, seed, and config.",
            limitations="Guaranteed within the same engine version and Python/NumPy runtime.",
            details={"checked_counts": det_counts, "seed": seed},
        )
    )

    # --- 3. Data Validity (types, bounds, hard constraints) ---
    total_records = 0
    valid_records = 0
    constraint_violations: dict[str, int] = {}
    for ent_name, ent in model.entities.items():
        rows = synthetic_data.get(ent_name, [])
        for rec in rows:
            total_records += 1
            violated = check_constraints(ent.constraints, rec)
            for v in violated:
                constraint_violations[f"{ent_name}: {v}"] = constraint_violations.get(f"{ent_name}: {v}", 0) + 1
            bounds_ok = True
            for fname, fspec in ent.fields.items():
                val = rec.get(fname)
                if val is None:
                    if not fspec.nullable:
                        bounds_ok = False
                    continue
                if fspec.type in {"integer", "float"} and isinstance(val, (int, float)) and not isinstance(val, bool):
                    if fspec.min is not None and val < fspec.min - 1e-6:
                        bounds_ok = False
                    if fspec.max is not None and val > fspec.max + 1e-6:
                        bounds_ok = False
            if not violated and bounds_ok:
                valid_records += 1

    validity_rate = valid_records / max(total_records, 1)
    cards.append(
        _card(
            metric="Data & Constraint Validity",
            category="correctness",
            value=validity_rate,
            threshold="1.00 (100%)",
            status="PASS" if validity_rate == 1.0 else "FAIL",
            formula="valid_records / total_records (types, min/max bounds, and 0 hard constraint violations)",
            interpretation="Fraction of generated records satisfying all schema bounds and declarative hard constraints.",
            limitations="Checks only explicitly declared schema bounds and constraints.",
            details={
                "total_records": total_records,
                "valid_records": valid_records,
                "constraint_violations": constraint_violations,
            },
        )
    )

    # --- 4. Referential & PK Integrity ---
    pk_sets: dict[str, set[Any]] = {}
    fk_total = 0
    fk_valid = 0
    pk_duplicates = 0
    for ent_name, ent in model.entities.items():
        rows = synthetic_data.get(ent_name, [])
        for fname, fspec in ent.fields.items():
            if fspec.primary_key:
                vals = [r.get(fname) for r in rows]
                pk_sets[f"{ent_name}.{fname}"] = set(vals)
                pk_duplicates += len(vals) - len(set(vals))

    for ent_name, ent in model.entities.items():
        rows = synthetic_data.get(ent_name, [])
        for fname, fspec in ent.fields.items():
            if fspec.reference and fspec.reference in pk_sets:
                valid_pks = pk_sets[fspec.reference]
                for r in rows:
                    v = r.get(fname)
                    if v is not None:
                        fk_total += 1
                        if v in valid_pks:
                            fk_valid += 1

    ref_rate = (fk_valid / fk_total if fk_total > 0 else 1.0) if pk_duplicates == 0 else 0.0
    cards.append(
        _card(
            metric="Referential & PK Integrity",
            category="correctness",
            value=ref_rate,
            threshold="1.00 (100%)",
            status="PASS" if ref_rate == 1.0 and pk_duplicates == 0 else "FAIL",
            formula="valid_foreign_keys / total_foreign_keys (with 0 duplicate primary keys)",
            interpretation="1.0 confirms every foreign key references an existing parent primary key and all PKs are unique.",
            limitations="Evaluates intra-dataset referential integrity only.",
            details={"fk_checked": fk_total, "fk_valid": fk_valid, "pk_duplicates": pk_duplicates},
        )
    )

    # --- 5. Source-vs-Synthetic Statistical Quality & Privacy (when source_data provided) ---
    if not source_data:
        for m_name, cat, thr, desc in [
            ("Kolmogorov-Smirnov (KS) Statistic", "statistical", "<= 0.10", "Requires source/holdout data."),
            ("Total Variation Distance (TVD)", "statistical", "<= 0.10", "Requires source/holdout data."),
            ("Correlation Matrix Error", "statistical", "<= 0.10", "Requires source/holdout data."),
            ("Conditional Distribution Error", "statistical", "<= 0.15", "Requires source/holdout data."),
            ("Category & Range Coverage", "statistical", ">= 0.95", "Requires source/holdout data."),
            ("Exact Match Rate", "privacy", "== 0.00", "Requires source data."),
            ("Distance to Closest Record (DCR Ratio)", "privacy", ">= 0.90", "Requires source data."),
            ("Outlier & Config Leakage", "privacy", "== 0.00", "Requires source data."),
        ]:
            cards.append(
                _card(
                    metric=m_name,
                    category=cat,
                    value=None,
                    threshold=thr,
                    status="NOT_TESTED",
                    formula="N/A (offline target environment without source records)",
                    interpretation=desc,
                    limitations="Run evaluation in the authorized source environment with source/holdout records to measure.",
                )
            )
    else:
        ks_scores: dict[str, float] = {}
        tvd_scores: dict[str, float] = {}
        jsd_scores: dict[str, float] = {}
        corr_errors: dict[str, float] = {}
        cond_errors: dict[str, float] = {}
        cond_unscored: dict[str, Any] = {}
        coverage_scores: dict[str, float] = {}
        exact_rates: dict[str, Any] = {}
        dcr_results: dict[str, Any] = {}
        outlier_results: dict[str, Any] = {}
        singling_results: dict[str, Any] = {}

        for ent_name, ent in model.entities.items():
            real_rows = source_data.get(ent_name, [])
            syn_rows = synthetic_data.get(ent_name, [])
            hold_rows = (holdout_data or {}).get(ent_name)
            if not real_rows or not syn_rows:
                continue

            cont_cols = [
                f for f, fs in ent.fields.items()
                if fs.type in {"integer", "float"} and not fs.primary_key and not fs.reference
            ]
            cat_cols = [
                f for f, fs in ent.fields.items()
                if fs.type == "categorical" and not fs.pii and not fs.sensitive
            ]
            pii_cols = {f for f, fs in ent.fields.items() if fs.pii or fs.primary_key}

            # KS per continuous column
            for col in cont_cols:
                rvals = [float(r[col]) for r in real_rows if isinstance(r.get(col), (int, float)) and not isinstance(r.get(col), bool)]
                svals = [float(s[col]) for s in syn_rows if isinstance(s.get(col), (int, float)) and not isinstance(s.get(col), bool)]
                if len(rvals) >= 5 and len(svals) >= 5:
                    ks_scores[f"{ent_name}.{col}"] = float(stats.ks_2samp(rvals, svals).statistic)
                    # Range coverage (excluding 1%-99% extreme sensitivity)
                    r_lo, r_hi = float(np.quantile(rvals, 0.02)), float(np.quantile(rvals, 0.98))
                    s_lo, s_hi = float(min(svals)), float(max(svals))
                    if r_hi > r_lo:
                        overlap = max(0.0, min(r_hi, s_hi) - max(r_lo, s_lo))
                        coverage_scores[f"{ent_name}.{col}:range"] = min(1.0, overlap / (r_hi - r_lo))

            # TVD & JSD & Category Coverage per categorical column
            for col in cat_cols:
                rvals = [r.get(col) for r in real_rows if r.get(col) is not None]
                svals = [s.get(col) for s in syn_rows if s.get(col) is not None]
                if rvals and svals:
                    tvd, jsd = _tvd_and_jsd(rvals, svals)
                    tvd_scores[f"{ent_name}.{col}"] = tvd
                    jsd_scores[f"{ent_name}.{col}"] = jsd
                    # Non-rare real categories covered
                    rc = Counter(rvals)
                    kept_cats = {k for k, v in rc.items() if v / len(rvals) >= 0.02}
                    if kept_cats:
                        sc_set = set(svals)
                        coverage_scores[f"{ent_name}.{col}:cats"] = len(kept_cats & sc_set) / len(kept_cats)

            # Correlation Matrix Error (Pearson, pairwise complete-case — never mapping missing values to 0)
            if len(cont_cols) >= 2:
                def _pairwise_corr(rows: list[dict[str, Any]], cols: list[str]) -> np.ndarray:
                    k = len(cols)
                    mat = np.array([
                        [float(r[c]) if isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool) else np.nan for c in cols]
                        for r in rows
                    ], dtype=float)
                    out = np.eye(k, dtype=float)
                    for i in range(k):
                        for j in range(i + 1, k):
                            mask = ~np.isnan(mat[:, i]) & ~np.isnan(mat[:, j])
                            if int(np.sum(mask)) >= 5 and np.std(mat[mask, i]) > 1e-12 and np.std(mat[mask, j]) > 1e-12:
                                val = float(np.corrcoef(mat[mask, i], mat[mask, j])[0, 1])
                            else:
                                val = 0.0
                            out[i, j] = out[j, i] = val
                    return out

                if len(real_rows) >= 5 and len(syn_rows) >= 5:
                    rcorr = _pairwise_corr(real_rows, cont_cols)
                    scorr = _pairwise_corr(syn_rows, cont_cols)
                    iu = np.triu_indices(len(cont_cols), k=1)
                    if len(iu[0]) > 0:
                        corr_errors[ent_name] = float(np.mean(np.abs(rcorr[iu] - scorr[iu])))

            # Conditional Distribution Error (eligible groups fixed from reference; flag missing synthetic support)
            for dep in ent.dependencies:
                if isinstance(dep, CPTDependency):
                    pcol = dep.parents[0]
                    tcol = dep.target
                    cats = sorted({r.get(pcol) for r in real_rows if r.get(pcol) is not None}, key=str)
                    errs = []
                    unscored: list[str] = []
                    ref_total = sum(1 for r in real_rows if r.get(pcol) is not None and r.get(tcol) is not None)
                    skipped_rows = 0
                    for cat in cats:
                        rt = [r.get(tcol) for r in real_rows if r.get(pcol) == cat and r.get(tcol) is not None]
                        if len(rt) < 5:
                            continue
                        st = [s.get(tcol) for s in syn_rows if s.get(pcol) == cat and s.get(tcol) is not None]
                        if len(st) < 5:
                            unscored.append(f"{cat}(n_ref={len(rt)},n_syn={len(st)})")
                            skipped_rows += len(rt)
                            continue
                        tvd_c, _ = _tvd_and_jsd(rt, st)
                        errs.append(tvd_c)
                    key = f"{ent_name}:{pcol}->{tcol}"
                    if errs:
                        cond_errors[key] = float(np.mean(errs))
                    if unscored:
                        cond_unscored[key] = {
                            "unscored_groups": unscored,
                            "skipped_ref_mass": round(skipped_rows / max(ref_total, 1), 4),
                        }
                elif isinstance(dep, ConditionalDistributionDependency):
                    pcol = dep.parent
                    tcol = dep.target
                    cats = sorted({r.get(pcol) for r in real_rows if r.get(pcol) is not None}, key=str)
                    errs = []
                    unscored = []
                    ref_total = sum(1 for r in real_rows if r.get(pcol) is not None and isinstance(r.get(tcol), (int, float)))
                    skipped_rows = 0
                    for cat in cats:
                        rt = [float(r[tcol]) for r in real_rows if r.get(pcol) == cat and isinstance(r.get(tcol), (int, float))]
                        if len(rt) < 5:
                            continue
                        st = [float(s[tcol]) for s in syn_rows if s.get(pcol) == cat and isinstance(s.get(tcol), (int, float))]
                        if len(st) < 5:
                            unscored.append(f"{cat}(n_ref={len(rt)},n_syn={len(st)})")
                            skipped_rows += len(rt)
                            continue
                        errs.append(float(stats.ks_2samp(rt, st).statistic))
                    key = f"{ent_name}:{pcol}->{tcol}"
                    if errs:
                        cond_errors[key] = float(np.mean(errs))
                    if unscored:
                        cond_unscored[key] = {
                            "unscored_groups": unscored,
                            "skipped_ref_mass": round(skipped_rows / max(ref_total, 1), 4),
                        }

            # Privacy checks
            exact_rates[ent_name] = compute_exact_match_rate(real_rows, syn_rows, exclude_keys=pii_cols)
            dcr_results[ent_name] = compute_dcr_ratio(
                real_rows, syn_rows, holdout_records=hold_rows, numeric_cols=cont_cols
            )
            outlier_results[ent_name] = compute_outlier_leakage(real_rows, syn_rows, cont_cols, cat_cols)
            singling_results[ent_name] = compute_singling_out_risk(
                real_rows, syn_rows, cat_cols, holdout_records=hold_rows
            )

        # Build Statistical Cards
        ks_avg = float(np.mean(list(ks_scores.values()))) if ks_scores else None
        cards.append(
            _card(
                metric="Kolmogorov-Smirnov (KS) Statistic",
                category="statistical",
                value=ks_avg,
                threshold="<= 0.10",
                status=("PASS" if ks_avg <= 0.10 else "FAIL") if ks_avg is not None else "NOT_TESTED",
                formula="D = sup_x |F_real(x) - F_syn(x)| averaged across continuous fields",
                interpretation=(
                    f"Mean worst-case cumulative distribution gap is {ks_avg:.3f} (similarity 1-D = {1 - ks_avg:.3f})."
                    if ks_avg is not None else "No continuous fields evaluated."
                ),
                limitations="KS measures univariate marginal distance only; inspect per-field scores so an average does not hide a single failing column.",
                details={"per_field": {k: round(v, 4) for k, v in ks_scores.items()}},
            )
        )

        tvd_avg = float(np.mean(list(tvd_scores.values()))) if tvd_scores else None
        cards.append(
            _card(
                metric="Total Variation Distance (TVD)",
                category="statistical",
                value=tvd_avg,
                threshold="<= 0.10",
                status=("PASS" if tvd_avg <= 0.10 else "FAIL") if tvd_avg is not None else "NOT_TESTED",
                formula="TVD = 0.5 * sum_c |P_real(c) - P_syn(c)| averaged across categorical fields",
                interpretation=(
                    f"Mean categorical distribution shift is {tvd_avg:.3f} (0 = identical category proportions)."
                    if tvd_avg is not None else "No categorical fields evaluated."
                ),
                limitations="Rare categories intentionally bucketed into '__OTHER__' by PrivacyPolicy increase TVD slightly.",
                details={
                    "per_field_tvd": {k: round(v, 4) for k, v in tvd_scores.items()},
                    "per_field_jsd": {k: round(v, 4) for k, v in jsd_scores.items()},
                },
            )
        )

        corr_avg = float(np.mean(list(corr_errors.values()))) if corr_errors else None
        cards.append(
            _card(
                metric="Correlation Matrix Error",
                category="statistical",
                value=corr_avg,
                threshold="<= 0.10",
                status=("PASS" if corr_avg <= 0.10 else "FAIL") if corr_avg is not None else "NOT_TESTED",
                formula="MAE(R_real, R_syn) over upper-triangular pairs of continuous fields",
                interpretation=(
                    f"Mean absolute Pearson correlation difference is {corr_avg:.3f}."
                    if corr_avg is not None else "Fewer than 2 continuous fields available."
                ),
                limitations="Pearson captures linear association; non-linear dependencies require Spearman/MI inspection.",
                details={"per_entity": {k: round(v, 4) for k, v in corr_errors.items()}},
            )
        )

        cond_avg = float(np.mean(list(cond_errors.values()))) if cond_errors else None
        cond_has_missing_support = bool(cond_unscored)
        cond_status = (
            "FAIL"
            if cond_has_missing_support
            else (("PASS" if cond_avg <= 0.15 else "FAIL") if cond_avg is not None else "NOT_TESTED")
        )
        cards.append(
            _card(
                metric="Conditional Distribution Error",
                category="statistical",
                value=cond_avg,
                threshold="<= 0.15 (all eligible ref groups supported)",
                status=cond_status,
                formula="Mean KS (continuous) or TVD (discrete) across conditioned parent categories",
                interpretation=(
                    f"Mean conditional distribution error is {cond_avg:.3f}."
                    if cond_avg is not None else "No CPT or ConditionalDistribution dependencies present."
                ),
                limitations="Requires sufficient samples per conditioning category.",
                details={"per_dependency": {k: round(v, 4) for k, v in cond_errors.items()}, "insufficient_support": cond_unscored},
            )
        )

        cov_min = float(min(coverage_scores.values())) if coverage_scores else None
        cards.append(
            _card(
                metric="Category & Range Coverage",
                category="statistical",
                value=cov_min,
                threshold=">= 0.95",
                status=("PASS" if cov_min >= 0.95 else "FAIL") if cov_min is not None else "NOT_TESTED",
                formula="min(category_coverage, clipped_range_coverage) across non-sensitive fields",
                interpretation=(
                    f"Minimum coverage across evaluated fields is {cov_min * 100:.1f}%."
                    if cov_min is not None else "No eligible fields for coverage."
                ),
                limitations="Strong privacy clipping (privacy profile) intentionally narrows tail range coverage.",
                details={"per_field": {k: round(v, 4) for k, v in coverage_scores.items()}},
            )
        )

        # Build Privacy Cards
        max_exact = max((v["rate"] for v in exact_rates.values()), default=0.0)
        cards.append(
            _card(
                metric="Exact Match Rate",
                category="privacy",
                value=max_exact,
                threshold="== 0.00",
                status="PASS" if max_exact == 0.0 else "FAIL",
                formula="|{r in Synthetic : r in Real}| / |Synthetic| (excluding synthetic IDs/PII)",
                interpretation="0.00 indicates no synthetic record exactly duplicates a real training record.",
                limitations="Zero exact matches does not rule out near-neighbor disclosure; inspect DCR alongside.",
                details=exact_rates,
            )
        )

        valid_dcrs = [v["ratio"] for v in dcr_results.values() if v.get("ratio") is not None]
        min_dcr = float(min(valid_dcrs)) if valid_dcrs else None
        cards.append(
            _card(
                metric="Distance to Closest Record (DCR Ratio)",
                category="privacy",
                value=min_dcr,
                threshold=">= 0.90",
                status=("PASS" if min_dcr >= 0.90 else "FAIL") if min_dcr is not None else "NOT_TESTED",
                formula="median(DCR(syn, train)) / median(DCR(syn, holdout_or_baseline))",
                interpretation=(
                    f"DCR ratio is {min_dcr:.3f}. Values >= 0.90 indicate synthetic records are not memorized closer to training rows than to holdout/baseline."
                    if min_dcr is not None else "No continuous columns available for DCR."
                ),
                limitations="Empirical distance metric on standardized continuous features; not a formal Differential Privacy guarantee.",
                details=dcr_results,
            )
        )

        max_leak = max((v["leakage_rate"] for v in outlier_results.values()), default=0.0)
        cards.append(
            _card(
                metric="Outlier & Config Leakage",
                category="privacy",
                value=max_leak,
                threshold="== 0.00",
                status="PASS" if max_leak == 0.0 else "FAIL",
                formula="reconstructed_extremes_and_unique_combos / total_checked",
                interpretation="Measures whether extreme real outliers (<1% / >99%) or unique real combinations reappear verbatim.",
                limitations="Empirical check over the supplied dataset.",
                details=outlier_results,
            )
        )

        valid_so = [v["risk"] for v in singling_results.values() if v.get("risk") is not None]
        max_so = float(max(valid_so)) if valid_so else None
        if max_so is not None:
            cards.append(
                _card(
                    metric="Singling-Out Risk (Empirical)",
                    category="privacy",
                    value=max_so,
                    threshold="<= 0.05",
                    status="PASS" if max_so <= 0.05 else "FAIL",
                    formula="max(0, P(unique_syn hits unique_train) - P(unique_syn hits unique_holdout))",
                    interpretation=f"Estimated excess singling-out risk on categorical quasi-identifiers is {max_so:.3f}.",
                    limitations="Lightweight Anonymeter-inspired check; full Anonymeter suite recommended for formal release audits.",
                    details=singling_results,
                )
            )

    passed = sum(1 for c in cards if c["status"] == "PASS")
    failed = sum(1 for c in cards if c["status"] == "FAIL")
    not_tested = sum(1 for c in cards if c["status"] == "NOT_TESTED")

    return {
        "model_id": model.model_id,
        "revision": model.revision,
        "model_digest": model.model_digest,
        "seed": seed,
        "mode": "source_vs_synthetic" if source_data else "model_only_offline",
        "summary": {
            "passed": passed,
            "failed": failed,
            "not_tested": not_tested,
            "overall_status": "FAIL" if failed > 0 else "PASS",
            "generation_time_ms": gen_time_ms,
            "throughput_rps": throughput_rps,
        },
        "cards": cards,
    }
