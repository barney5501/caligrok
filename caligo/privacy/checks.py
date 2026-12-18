"""Empirical privacy disclosure checks aligned with the 10.12 Detailed Specification PDF.

Implements:
  - Exact Match Rate (PDF threshold: == 0)
  - Distance to Closest Record (DCR) median ratio (PDF threshold: >= 0.9)
    with full-reference evaluation (no silent 500-row truncation), explicit
    zero-denominator handling, and equal-size train/holdout calibration.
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


def _min_l2_distances(query: np.ndarray, ref: np.ndarray, exclude_self: bool = False, chunk_size: int = 512) -> np.ndarray:
    """Chunked nearest-neighbor Euclidean distances (via cdist, exact 0.0 on identical rows)."""
    from scipy.spatial.distance import cdist

    n_q = query.shape[0]
    mins = np.empty(n_q, dtype=float)
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        dists = cdist(query[start:end], ref, metric="euclidean")
        if exclude_self:
            idx = np.arange(start, end)
            dists[np.arange(end - start), idx] = np.inf
        mins[start:end] = np.min(dists, axis=1)
    return mins


def compute_dcr_ratio(
    train_records: list[dict[str, Any]],
    synthetic_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]] | None = None,
    numeric_cols: list[str] | None = None,
    max_sample: int | None = None,
    calibration_seed: int = 42,
) -> dict[str, Any]:
    """Compute Distance to Closest Record (DCR) median ratio.

    Per PDF: median(DCR(syn, train)) / median(DCR(syn, holdout)) >= 0.9.
    Uses full reference sets by default (max_sample=None) so full-reference copies
    always yield median_dcr_train == 0.0 and ratio == 0.0. When median_dcr_ref <= 1e-12,
    ratio is returned as None (undefined).

    When holdout_records is supplied and differs in size from train_records, also
    computes equal_size_ratio using equal-sized subsamples (min(n_train, n_holdout))
    to isolate memorization from reference-size asymmetry (e.g. 70/30 splits).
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

    tr_slice = train_records[:max_sample] if max_sample is not None else train_records
    syn_slice = synthetic_records[:max_sample] if max_sample is not None else synthetic_records

    train_mat = _numeric_matrix(tr_slice, numeric_cols)
    syn_mat = _numeric_matrix(syn_slice, numeric_cols)

    col_means = np.nanmean(train_mat, axis=0)
    col_stds = np.nanstd(train_mat, axis=0)
    col_stds = np.where(col_stds < 1e-9, 1.0, col_stds)

    train_norm = np.nan_to_num((train_mat - col_means) / col_stds, nan=0.0)
    syn_norm = np.nan_to_num((syn_mat - col_means) / col_stds, nan=0.0)

    min_d_train = _min_l2_distances(syn_norm, train_norm)
    med_train = float(np.median(min_d_train))
    zero_dist_train_rate = float(np.mean(min_d_train <= 1e-12))

    equal_size_ratio: float | None = None
    equal_size_med_train: float | None = None
    equal_size_med_ref: float | None = None
    equal_size_n: int | None = None
    n_holdout_ref = 0

    if holdout_records and len(holdout_records) >= 5:
        hold_slice = holdout_records[:max_sample] if max_sample is not None else holdout_records
        n_holdout_ref = len(hold_slice)
        hold_mat = _numeric_matrix(hold_slice, numeric_cols)
        hold_norm = np.nan_to_num((hold_mat - col_means) / col_stds, nan=0.0)
        min_d_hold = _min_l2_distances(syn_norm, hold_norm)
        med_ref = float(np.median(min_d_hold))
        ref_mode = "holdout"

        n_eq = min(len(train_norm), len(hold_norm))
        equal_size_n = n_eq
        if len(train_norm) == len(hold_norm):
            equal_size_med_train = med_train
            equal_size_med_ref = med_ref
        else:
            rng = np.random.default_rng(calibration_seed)
            tr_eq = train_norm[rng.choice(len(train_norm), size=n_eq, replace=False)] if len(train_norm) > n_eq else train_norm
            ho_eq = hold_norm[rng.choice(len(hold_norm), size=n_eq, replace=False)] if len(hold_norm) > n_eq else hold_norm
            equal_size_med_train = float(np.median(_min_l2_distances(syn_norm, tr_eq)))
            equal_size_med_ref = float(np.median(_min_l2_distances(syn_norm, ho_eq)))
        equal_size_ratio = (
            float(equal_size_med_train / equal_size_med_ref)
            if equal_size_med_ref is not None and equal_size_med_ref > 1e-12
            else None
        )
    else:
        min_d_tt = _min_l2_distances(train_norm, train_norm, exclude_self=True)
        med_ref = float(np.median(min_d_tt))
        ref_mode = "train_baseline"

    ratio = float(med_train / med_ref) if med_ref > 1e-12 else None
    return {
        "ratio": ratio,
        "median_dcr_train": med_train,
        "median_dcr_ref": med_ref,
        "zero_distance_train_rate": zero_dist_train_rate,
        "n_train_ref": len(train_norm),
        "n_holdout_ref": n_holdout_ref,
        "n_syn_eval": len(syn_norm),
        "max_sample_applied": max_sample,
        "equal_size_ratio": equal_size_ratio,
        "equal_size_median_dcr_train": equal_size_med_train,
        "equal_size_median_dcr_ref": equal_size_med_ref,
        "equal_size_n": equal_size_n,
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
        return {"leakage_rate": 0.0, "extreme_hits": 0, "rare_combo_hits": 0, "total_extremes": 0, "rare_total": 0}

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
        "total_extremes": total_extremes,
        "rare_combo_hits": rare_combo_hits,
        "rare_total": rare_total,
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
        return {
            "risk": 0.0,
            "p_train": 0.0,
            "p_holdout": 0.0 if holdout_records else None,
            "syn_uniques_checked": 0,
            "train_singled_out": 0,
            "holdout_singled_out": 0 if holdout_records else None,
            "qis": qis,
        }

    train_counts = Counter(tuple(r.get(c) for c in qis) for r in train_records)
    train_hits = sum(1 for k in syn_uniques if train_counts.get(k, 0) == 1)
    p_train = train_hits / len(syn_uniques)

    hold_hits: int | None = None
    p_hold: float | None = None
    if holdout_records and len(holdout_records) >= 5:
        hold_counts = Counter(tuple(r.get(c) for c in qis) for r in holdout_records)
        hold_hits = sum(1 for k in syn_uniques if hold_counts.get(k, 0) == 1)
        p_hold = hold_hits / len(syn_uniques)
        risk = max(0.0, p_train - p_hold)
    else:
        risk = p_train

    return {
        "risk": float(risk),
        "p_train": float(p_train),
        "p_holdout": float(p_hold) if p_hold is not None else None,
        "syn_uniques_checked": len(syn_uniques),
        "train_singled_out": train_hits,
        "holdout_singled_out": hold_hits,
        "qis": qis,
    }
