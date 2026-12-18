"""Empirical privacy disclosure checks aligned with the 10.12 Detailed Specification PDF.

Implements:
  - Exact Match Rate (PDF threshold: == 0)
  - Distance to Closest Record (DCR) median ratio (PDF threshold: >= 0.9)
  - Outlier / Configuration Leakage (PDF threshold: 0%)
  - Lightweight Singling-Out empirical risk check (Anonymeter-inspired, threshold <= 0.05)

Disclaimer: Empirical privacy checks provide measurable risk evidence on a given sample
and do NOT constitute a formal Differential Privacy proof.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np


def _canonical_record_key(rec: dict[str, Any], exclude_keys: set[str]) -> str:
    filtered = {
        k: (round(v, 4) if isinstance(v, float) else v)
        for k, v in sorted(rec.items())
        if k not in exclude_keys
    }
    return json.dumps(filtered, sort_keys=True, default=str)


def compute_exact_match_rate(
    real_records: list[dict[str, Any]],
    synthetic_records: list[dict[str, Any]],
    exclude_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Compute fraction of synthetic records identical to any real training record."""
    if not real_records or not synthetic_records:
        return {"rate": 0.0, "matches": 0, "total": len(synthetic_records)}
    excl = exclude_keys or set()
    real_set = {_canonical_record_key(r, excl) for r in real_records}
    matches = sum(1 for s in synthetic_records if _canonical_record_key(s, excl) in real_set)
    return {
        "rate": matches / len(synthetic_records),
        "matches": matches,
        "total": len(synthetic_records),
    }


def _numeric_matrix(
    records: list[dict[str, Any]], numeric_cols: list[str]
) -> np.ndarray:
    rows = []
    for r in records:
        row = []
        for c in numeric_cols:
            v = r.get(c)
            row.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan)
        rows.append(row)
    return np.array(rows, dtype=float)


def compute_dcr_ratio(
    train_records: list[dict[str, Any]],
    synthetic_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]] | None = None,
    numeric_cols: list[str] | None = None,
    max_sample: int = 500,
) -> dict[str, Any]:
    """Compute Distance to Closest Record (DCR) median ratio.

    Per PDF: median(DCR(syn, train)) / median(DCR(syn, holdout)) >= 0.9.
    When no explicit holdout set is supplied, compares synthetic-to-train DCR against
    a leave-one-out train-to-train baseline so the check remains informative.
    """
    if not train_records or not synthetic_records:
        return {"ratio": None, "median_dcr_train": None, "median_dcr_ref": None}

    if numeric_cols is None:
        numeric_cols = [
            k
            for k, v in train_records[0].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not k.endswith("_id") and k != "id"
        ]
    if not numeric_cols:
        return {"ratio": None, "median_dcr_train": None, "median_dcr_ref": None}

    train_mat = _numeric_matrix(train_records[:max_sample], numeric_cols)
    syn_mat = _numeric_matrix(synthetic_records[:max_sample], numeric_cols)

    # Normalize by train std (fallback 1.0)
    col_means = np.nanmean(train_mat, axis=0)
    col_stds = np.nanstd(train_mat, axis=0)
    col_stds = np.where(col_stds < 1e-9, 1.0, col_stds)

    train_norm = np.nan_to_num((train_mat - col_means) / col_stds, nan=0.0)
    syn_norm = np.nan_to_num((syn_mat - col_means) / col_stds, nan=0.0)

    # Pairwise L2 distances syn -> train
    dists_train = np.sqrt(
        np.maximum(
            0.0,
            np.sum(syn_norm**2, axis=1, keepdims=True)
            + np.sum(train_norm**2, axis=1)
            - 2.0 * (syn_norm @ train_norm.T),
        )
    )
    min_d_train = np.min(dists_train, axis=1)
    med_train = float(np.median(min_d_train))

    if holdout_records and len(holdout_records) >= 5:
        hold_mat = _numeric_matrix(holdout_records[:max_sample], numeric_cols)
        hold_norm = np.nan_to_num((hold_mat - col_means) / col_stds, nan=0.0)
        dists_hold = np.sqrt(
            np.maximum(
                0.0,
                np.sum(syn_norm**2, axis=1, keepdims=True)
                + np.sum(hold_norm**2, axis=1)
                - 2.0 * (syn_norm @ hold_norm.T),
            )
        )
        med_ref = float(np.median(np.min(dists_hold, axis=1)))
        ref_mode = "holdout"
    else:
        # Leave-one-out train-to-train baseline
        dists_tt = np.sqrt(
            np.maximum(
                0.0,
                np.sum(train_norm**2, axis=1, keepdims=True)
                + np.sum(train_norm**2, axis=1)
                - 2.0 * (train_norm @ train_norm.T),
            )
        )
        np.fill_diagonal(dists_tt, np.inf)
        med_ref = float(np.median(np.min(dists_tt, axis=1)))
        ref_mode = "train_baseline"

    ratio = (med_train / med_ref) if med_ref > 1e-9 else (1.0 if med_train > 1e-9 else 0.0)
    return {
        "ratio": float(ratio),
        "median_dcr_train": med_train,
        "median_dcr_ref": med_ref,
        "reference_mode": ref_mode,
        "columns_used": numeric_cols,
    }


def compute_outlier_leakage(
    real_records: list[dict[str, Any]],
    synthetic_records: list[dict[str, Any]],
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, Any]:
    """Check reconstruction of extreme numeric outliers (<1% or >99%) and rare combinations."""
    if not real_records or not synthetic_records:
        return {"leakage_rate": 0.0, "extreme_hits": 0, "rare_combo_hits": 0}

    extreme_hits = 0
    total_extremes = 0
    for col in numeric_cols:
        rvals = [float(r[col]) for r in real_records if isinstance(r.get(col), (int, float)) and not isinstance(r.get(col), bool)]
        svals = [float(s[col]) for s in synthetic_records if isinstance(s.get(col), (int, float)) and not isinstance(s.get(col), bool)]
        if len(rvals) < 20 or not svals:
            continue
        r_min, r_max = min(rvals), max(rvals)
        q01, q99 = float(np.quantile(rvals, 0.01)), float(np.quantile(rvals, 0.99))
        if r_min < q01:
            total_extremes += 1
            if any(abs(v - r_min) <= 1e-6 for v in svals):
                extreme_hits += 1
        if r_max > q99:
            total_extremes += 1
            if any(abs(v - r_max) <= 1e-6 for v in svals):
                extreme_hits += 1

    # Rare categorical combinations (appearing exactly once in real data)
    rare_combo_hits = 0
    rare_total = 0
    qis = categorical_cols[:3]
    if len(qis) >= 2:
        real_combos = Counter(tuple(r.get(c) for c in qis) for r in real_records)
        unique_real = {k for k, v in real_combos.items() if v == 1}
        rare_total = len(unique_real)
        if unique_real:
            syn_combos = {tuple(s.get(c) for c in qis) for s in synthetic_records}
            rare_combo_hits = len(unique_real & syn_combos)

    denom = max(total_extremes + rare_total, 1)
    rate = (extreme_hits + rare_combo_hits) / denom if (total_extremes + rare_total) > 0 else 0.0
    return {
        "leakage_rate": float(rate),
        "extreme_hits": extreme_hits,
        "rare_combo_hits": rare_combo_hits,
    }


def compute_singling_out_risk(
    train_records: list[dict[str, Any]],
    synthetic_records: list[dict[str, Any]],
    categorical_cols: list[str],
    holdout_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Lightweight empirical singling-out risk estimate (Anonymeter-inspired).

    Measures how often a quasi-identifier tuple that is unique in synthetic data
    also singles out a unique record in train vs holdout (excess risk = max(0, p_train - p_holdout)).
    """
    qis = categorical_cols[:3]
    if len(qis) < 2 or not train_records or not synthetic_records:
        return {"risk": None, "note": "Requires at least 2 categorical quasi-identifier columns."}

    syn_counts = Counter(tuple(s.get(c) for c in qis) for s in synthetic_records)
    syn_uniques = [k for k, v in syn_counts.items() if v == 1]
    if not syn_uniques:
        return {"risk": 0.0, "syn_uniques_checked": 0}

    train_counts = Counter(tuple(r.get(c) for c in qis) for r in train_records)
    train_hits = sum(1 for k in syn_uniques if train_counts.get(k, 0) == 1)
    p_train = train_hits / len(syn_uniques)

    if holdout_records and len(holdout_records) >= 5:
        hold_counts = Counter(tuple(r.get(c) for c in qis) for r in holdout_records)
        hold_hits = sum(1 for k in syn_uniques if hold_counts.get(k, 0) == 1)
        p_hold = hold_hits / len(syn_uniques)
        risk = max(0.0, p_train - p_hold)
    else:
        risk = p_train

    return {
        "risk": float(risk),
        "syn_uniques_checked": len(syn_uniques),
        "train_singled_out": train_hits,
    }
