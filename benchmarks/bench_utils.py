"""Shared helpers for the Caligo academic benchmark notebooks.

Everything here is deterministic and fully offline:
  * two controlled reference tables (Workforce, Credit) generated from known ground-truth
    processes with fixed seeds, plus two frozen public datasets from the 10.12 PDF
    (UCI Adult and UCI Forest Covertype, cached in benchmarks/data/ with SHA-256 manifest);
  * fidelity / privacy metrics following the 10.12 PDF definitions and thresholds, applied
    identically to Caligo and every baseline, with:
      - full-reference DCR (no 500-row truncation) + equal-size calibration (P0.1),
      - reference-fixed conditional error groups with explicit missing-support flags (P0.2),
      - verified per-seed SDV sampling via _set_random_state + canonical sample hashes (P0.3),
      - pairwise complete-case correlations (no missing->0 imputation) (P1.1),
      - Anonymeter-style attack counts/controls + TOML artifact disclosure checks (P1.2),
      - business-rule agreement checks (P1.3).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from caligo.analyzer.learner import learn_portable_model  # noqa: E402
from caligo.core.schema import GenerationPolicy, PortableModel, PrivacyPolicy  # noqa: E402
from caligo.core.semantic import FIRST_NAMES, LAST_NAMES, email_from_full_name  # noqa: E402
from caligo.core.serialization import dumps_model  # noqa: E402
from caligo.generator.engine import generate_dataset  # noqa: E402
from caligo.privacy.checks import (  # noqa: E402
    compute_dcr_ratio,
    compute_exact_match_rate,
    compute_outlier_leakage,
    compute_singling_out_risk,
)

MASTER_SEED = 20261218
PROFILES = ("fidelity", "balanced", "privacy")

# Success thresholds from the 10.12 PDF ("רפי הצלחה").
THRESHOLDS: dict[str, tuple[str, float]] = {
    "ks": ("<=", 0.10),
    "tvd": ("<=", 0.10),
    "corr_error": ("<=", 0.10),
    "cond_error": ("<=", 0.15),
    "coverage": (">=", 0.95),
    "exact_match": ("==", 0.0),
    "dcr_ratio": (">=", 0.90),
    "outlier_leakage": ("==", 0.0),
    "singling_out": ("<=", 0.05),
}

METRIC_LABELS = {
    "ks": "KS statistic",
    "tvd": "TVD",
    "corr_error": "Correlation error",
    "cond_error": "Conditional error",
    "coverage": "Coverage",
    "exact_match": "Exact match rate",
    "dcr_ratio": "DCR ratio (full)",
    "dcr_equal_size_ratio": "DCR ratio (equal-size)",
    "outlier_leakage": "Outlier/config leakage",
    "singling_out": "Singling-out risk",
}

PALETTE = {
    "source": "#4C4C4C",
    "caligo": "#1F6FB2",
    "fidelity": "#1F6FB2",
    "balanced": "#2E9E6B",
    "privacy": "#D9822B",
    "Independent Sampling": "#9E9E9E",
    "Bootstrap (rows)": "#B5651D",
    "Caligo": "#1F6FB2",
    "SDV GaussianCopula": "#7B4FA3",
    "SDV CTGAN": "#C0392B",
    "SDV TVAE": "#E0B000",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.facecolor": "white",
        }
    )


def color(name: str) -> str:
    return PALETTE.get(name, "#555555")


# ----------------------------------------------------------------- reference data
DEPARTMENTS = ["Engineering", "Data", "QA", "Product", "Security", "Operations"]
DEPT_PROBS = [0.30, 0.18, 0.16, 0.14, 0.10, 0.12]
ROLES = ["Developer", "Analyst", "Tester", "Manager"]
ROLE_CPT = {
    "Engineering": [0.70, 0.08, 0.12, 0.10],
    "Data": [0.25, 0.60, 0.05, 0.10],
    "QA": [0.15, 0.05, 0.72, 0.08],
    "Product": [0.20, 0.35, 0.10, 0.35],
    "Security": [0.55, 0.20, 0.15, 0.10],
    "Operations": [0.25, 0.25, 0.20, 0.30],
}
SENIORITY_LEVELS = ["Junior", "Mid", "Senior", "Lead"]
SENIORITY_PROBS = [0.30, 0.38, 0.24, 0.08]
SALARY_BY_SENIORITY = {
    "Junior": (10.25, 0.16),
    "Mid": (10.55, 0.15),
    "Senior": (10.85, 0.15),
    "Lead": (11.10, 0.14),
}
WORK_MODES = ["Office", "Hybrid", "Remote"]
MODE_CPT = {
    "Engineering": [0.25, 0.45, 0.30],
    "Data": [0.20, 0.40, 0.40],
    "QA": [0.45, 0.40, 0.15],
    "Product": [0.30, 0.50, 0.20],
    "Security": [0.70, 0.25, 0.05],
    "Operations": [0.65, 0.30, 0.05],
}
CITIES = ["Tel Aviv", "Jerusalem", "Haifa", "Beer Sheva", "Netanya", "Ashdod", "Eilat", "Tiberias"]
CITY_PROBS = [0.31, 0.19, 0.17, 0.12, 0.10, 0.08, 0.022, 0.008]


def make_workforce_dataset(n: int = 6000, seed: int = MASTER_SEED) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    corr = np.array(
        [
            [1.00, 0.78, 0.45, 0.10],
            [0.78, 1.00, 0.55, 0.25],
            [0.45, 0.55, 1.00, 0.35],
            [0.10, 0.25, 0.35, 1.00],
        ]
    )
    z = rng.standard_normal((n, 4)) @ np.linalg.cholesky(corr).T
    u = stats.norm.cdf(z)

    age = np.clip(np.round(stats.norm.ppf(u[:, 0], loc=37, scale=8.5)), 21, 67).astype(int)
    experience = np.clip(np.round(stats.gamma.ppf(u[:, 1], a=2.2, scale=3.2)), 0, None).astype(int)
    experience = np.minimum(experience, np.maximum(age - 18, 0))

    department = rng.choice(DEPARTMENTS, size=n, p=DEPT_PROBS)
    role = np.array([rng.choice(ROLES, p=ROLE_CPT[d]) for d in department])
    work_mode = np.array([rng.choice(WORK_MODES, p=MODE_CPT[d]) for d in department])
    seniority = rng.choice(SENIORITY_LEVELS, size=n, p=SENIORITY_PROBS)

    salary = np.array(
        [np.exp(SALARY_BY_SENIORITY[s][0] + SALARY_BY_SENIORITY[s][1] * stats.norm.ppf(u[i, 2])) for i, s in enumerate(seniority)]
    )
    outlier_idx = rng.choice(n, size=max(3, n // 1500), replace=False)
    salary[outlier_idx] *= rng.uniform(2.6, 3.4, size=len(outlier_idx))
    salary = np.round(salary, 2)

    mix = rng.random(n) < 0.6
    performance = np.where(mix, stats.norm.ppf(u[:, 3], 62, 7), stats.norm.ppf(u[:, 3], 84, 5))
    performance = np.round(np.clip(performance, 30, 100), 1)

    commute = np.round(stats.expon.ppf(rng.random(n), scale=9.0), 1)
    city = rng.choice(CITIES, size=n, p=CITY_PROBS)

    rows: list[dict[str, Any]] = []
    for i in range(n):
        name = f"{FIRST_NAMES[int(rng.integers(len(FIRST_NAMES)))]} {LAST_NAMES[int(rng.integers(len(LAST_NAMES)))]}"
        rows.append(
            {
                "id": i + 1,
                "full_name": name,
                "email": email_from_full_name(name, i + 1),
                "department": str(department[i]),
                "role": str(role[i]),
                "seniority": str(seniority[i]),
                "work_mode": str(work_mode[i]),
                "city": str(city[i]),
                "age": int(age[i]),
                "experience_years": int(experience[i]),
                "salary": float(salary[i]),
                "performance_score": float(performance[i]),
                "commute_km": float(commute[i]),
            }
        )
    return rows


def make_credit_dataset(n: int = 5000, seed: int = MASTER_SEED + 1) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    education_levels = ["High School", "Bachelor", "Master", "PhD"]
    edu_probs = [0.34, 0.42, 0.19, 0.05]
    employment_types = ["Salaried", "Self-employed", "Contract", "Unemployed"]
    emp_cpt = {
        "High School": [0.55, 0.15, 0.18, 0.12],
        "Bachelor": [0.68, 0.14, 0.13, 0.05],
        "Master": [0.72, 0.16, 0.09, 0.03],
        "PhD": [0.75, 0.12, 0.10, 0.03],
    }
    income_by_emp = {"Salaried": (10.6, 0.35), "Self-employed": (10.7, 0.55), "Contract": (10.3, 0.40), "Unemployed": (9.3, 0.45)}
    regions = ["North", "Center", "South", "Jerusalem", "Remote-Islands"]
    region_probs = [0.24, 0.46, 0.17, 0.122, 0.008]

    corr = np.array([[1.0, 0.62, 0.40], [0.62, 1.0, 0.30], [0.40, 0.30, 1.0]])
    z = rng.standard_normal((n, 3)) @ np.linalg.cholesky(corr).T
    u = stats.norm.cdf(z)

    education = rng.choice(education_levels, size=n, p=edu_probs)
    employment = np.array([rng.choice(employment_types, p=emp_cpt[e]) for e in education])
    income = np.array([np.exp(income_by_emp[e][0] + income_by_emp[e][1] * stats.norm.ppf(u[i, 0])) for i, e in enumerate(employment)])
    loan = np.round(np.clip(0.9 * income * (0.6 + 1.2 * u[:, 1]) + rng.normal(0, 4000, n), 1000, None), -2)
    credit = np.round(300 + 550 * stats.beta.ppf(u[:, 2], 5, 2))
    debt_ratio = np.round(np.clip(rng.lognormal(-1.6, 0.7, n), 0, 3), 3)
    age = np.clip(np.round(rng.normal(41, 11, n)), 18, 80).astype(int)
    region = rng.choice(regions, size=n, p=region_probs)
    approved = ((credit > 640) & (debt_ratio < 0.45) & (income > 25000)).astype(int)

    return [
        {
            "age": int(age[i]),
            "education": str(education[i]),
            "employment": str(employment[i]),
            "region": str(region[i]),
            "income": round(float(income[i]), 2),
            "loan_amount": float(loan[i]),
            "credit_score": float(credit[i]),
            "debt_ratio": float(debt_ratio[i]),
            "approved": "yes" if approved[i] else "no",
        }
        for i in range(n)
    ]


def load_public_dataset(name: str, data_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load a frozen public dataset ('adult' or 'covtype') and enforce mandatory SHA-256 verification (P0-H)."""
    base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    fname = {"adult": "adult_5000.csv", "covtype": "covtype_5000.csv"}[name.lower()]
    path = base_dir / fname
    manifest_path = base_dir / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Mandatory SHA-256 manifest missing at {manifest_path}")
    if not path.exists():
        raise FileNotFoundError(f"Frozen public dataset missing at {path}")
    manifest = json.loads(manifest_path.read_text())
    datasets_map = manifest.get("datasets", {})
    if fname not in datasets_map or "sha256" not in datasets_map[fname]:
        raise KeyError(f"Mandatory SHA-256 entry for {fname} missing from {manifest_path}")
    expected = datasets_map[fname]["sha256"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {fname}: expected {expected}, got {actual}")
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def strip_pii_and_ids(rows: list[dict[str, Any]], drop: set[str] | None = None) -> list[dict[str, Any]]:
    """Return analytical-only rows (same input schema for Caligo and external baselines)."""
    excl = set(drop or set()) | {"id", "full_name", "email"}
    return [{k: v for k, v in r.items() if k not in excl} for r in rows]


def split_train_holdout(
    rows: list[dict[str, Any]], holdout_fraction: float = 0.3, seed: int = MASTER_SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    idx = np.random.default_rng(seed).permutation(len(rows))
    n_hold = int(round(len(rows) * holdout_fraction))
    hold = [rows[i] for i in idx[:n_hold]]
    train = [rows[i] for i in idx[n_hold:]]
    return train, hold


def make_paired_splits(
    rows: list[dict[str, Any]], n_splits: int = 3, holdout_fraction: float = 0.3, base_seed: int = MASTER_SEED
) -> list[tuple[int, list[dict[str, Any]], list[dict[str, Any]]]]:
    """Generate deterministic paired train/holdout splits shared across all methods."""
    return [(base_seed + 1000 * k, *split_train_holdout(rows, holdout_fraction, base_seed + 1000 * k)) for k in range(n_splits)]


# ---------------------------------------------------------------- column typing
def infer_columns(rows: list[dict[str, Any]], exclude: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Infer continuous vs. categorical columns by validating types across all rows (P2-A)."""
    if not rows:
        return [], []
    exclude = set(exclude or set()) | {"id", "full_name", "email"}
    # Preserve deterministic key order across all rows
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    cont, cat = [], []
    for key in keys:
        if key in exclude or key.endswith("_id"):
            continue
        non_null = [r.get(key) for r in rows if r.get(key) is not None and not (isinstance(r.get(key), float) and np.isnan(r.get(key)))]
        if not non_null:
            cat.append(key)
            continue
        all_numeric = all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in non_null)
        if all_numeric:
            cont.append(key)
        else:
            cat.append(key)
    return cont, cat


# ------------------------------------------------------------------- metrics
def _num(rows: list[dict[str, Any]], col: str) -> np.ndarray:
    return np.array([float(r[col]) for r in rows if isinstance(r.get(col), (int, float)) and not isinstance(r.get(col), bool)])


def tvd(a: list[Any], b: list[Any]) -> float:
    ca, cb = Counter(a), Counter(b)
    keys = set(ca) | set(cb)
    na, nb = max(len(a), 1), max(len(b), 1)
    return float(0.5 * sum(abs(ca.get(k, 0) / na - cb.get(k, 0) / nb) for k in keys))


def ks_per_column(ref: list[dict[str, Any]], syn: list[dict[str, Any]], cont: list[str]) -> dict[str, float]:
    out = {}
    for c in cont:
        a, b = _num(ref, c), _num(syn, c)
        if len(a) >= 5 and len(b) >= 5:
            out[c] = float(stats.ks_2samp(a, b).statistic)
    return out


def tvd_per_column(ref: list[dict[str, Any]], syn: list[dict[str, Any]], cat: list[str]) -> dict[str, float]:
    out = {}
    for c in cat:
        a = [r.get(c) for r in ref if r.get(c) is not None]
        b = [s.get(c) for s in syn if s.get(c) is not None]
        if a and b:
            out[c] = tvd(a, b)
    return out


def _pairwise_corr(rows: list[dict[str, Any]], cont: list[str]) -> np.ndarray:
    """Pairwise complete-case Pearson correlation (omits missing values; never maps None -> 0)."""
    k = len(cont)
    mat = np.array([
        [float(r[c]) if isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool) else np.nan for c in cont]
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


def correlation_matrices(ref: list[dict[str, Any]], syn: list[dict[str, Any]], cont: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return _pairwise_corr(ref, cont), _pairwise_corr(syn, cont)


def conditional_errors_detailed(
    ref: list[dict[str, Any]],
    syn: list[dict[str, Any]],
    relations: list[tuple[str, str, str]],
    min_group_rows: int = 5,
) -> dict[str, dict[str, Any]]:
    """Reference-fixed conditional error evaluation (P0.2).

    Eligible parent groups are determined strictly from the reference table
    (n_ref >= min_group_rows). If a required reference group has n_syn < min_group_rows
    in the synthetic table, it is recorded in unscored_groups and flagged via
    insufficient_support=True (preventing silent omission / unconditional pass).
    """
    out: dict[str, dict[str, Any]] = {}
    for parent, target, kind in relations:
        if kind == "cat":
            ref_total = sum(1 for r in ref if r.get(parent) is not None and r.get(target) is not None)
        else:
            ref_total = sum(1 for r in ref if r.get(parent) is not None and isinstance(r.get(target), (int, float)) and not isinstance(r.get(target), bool))

        per_group: dict[str, dict[str, Any]] = {}
        scored_errs: list[float] = []
        unscored_groups: list[str] = []
        skipped_ref_rows = 0

        for value in sorted({r.get(parent) for r in ref if r.get(parent) is not None}, key=str):
            if kind == "cat":
                a = [r.get(target) for r in ref if r.get(parent) == value and r.get(target) is not None]
                b = [s.get(target) for s in syn if s.get(parent) == value and s.get(target) is not None]
            else:
                a = [float(r[target]) for r in ref if r.get(parent) == value and isinstance(r.get(target), (int, float)) and not isinstance(r.get(target), bool)]
                b = [float(s[target]) for s in syn if s.get(parent) == value and isinstance(s.get(target), (int, float)) and not isinstance(s.get(target), bool)]

            if len(a) < min_group_rows:
                continue  # ineligible in reference itself

            if len(b) < min_group_rows:
                unscored_groups.append(str(value))
                skipped_ref_rows += len(a)
                per_group[str(value)] = {"n_ref": len(a), "n_syn": len(b), "error": None, "status": "insufficient_support"}
            else:
                err = tvd(a, b) if kind == "cat" else float(stats.ks_2samp(a, b).statistic)
                scored_errs.append(err)
                per_group[str(value)] = {"n_ref": len(a), "n_syn": len(b), "error": float(err), "status": "scored"}

        n_elig = len(per_group)
        n_miss = len(unscored_groups)
        # P0-G [0, 1] sensitivity bounds (NOT confidence intervals):
        # assign every missing eligible group error 0 (lower bound) and then 1 (upper bound),
        # averaging over all eligible groups in this relation.
        if n_elig > 0:
            bound_lo = float(sum(scored_errs) / n_elig)
            bound_hi = float((sum(scored_errs) + n_miss * 1.0) / n_elig)
        else:
            bound_lo, bound_hi = np.nan, np.nan

        out[f"{parent}->{target}"] = {
            "mean_error": float(np.mean(scored_errs)) if scored_errs else np.nan,
            "bound_lo": bound_lo,
            "bound_hi": bound_hi,
            "n_eligible_groups": n_elig,
            "n_scored_groups": len(scored_errs),
            "n_missing_groups": n_miss,
            "unscored_groups": unscored_groups,
            "skipped_ref_mass": float(skipped_ref_rows / max(ref_total, 1)),
            "insufficient_support": bool(unscored_groups),
            "per_group": per_group,
            "ref_total": ref_total,
        }
    return out


def conditional_errors(
    ref: list[dict[str, Any]], syn: list[dict[str, Any]], relations: list[tuple[str, str, str]]
) -> dict[str, float]:
    det = conditional_errors_detailed(ref, syn, relations)
    return {k: v["mean_error"] for k, v in det.items() if not np.isnan(v["mean_error"])}


def coverage(ref: list[dict[str, Any]], syn: list[dict[str, Any]], cont: list[str], cat: list[str]) -> dict[str, float]:
    """Fixed evaluation rules: categories with ref freq >= 2%, numeric [2nd, 98th] percentile range."""
    out = {}
    for c in cat:
        a = [r.get(c) for r in ref if r.get(c) is not None]
        b = {s.get(c) for s in syn}
        counts = Counter(a)
        kept = {k for k, v in counts.items() if v / len(a) >= 0.02}
        if kept:
            out[f"{c}:cats"] = len(kept & b) / len(kept)
    for c in cont:
        a, b = _num(ref, c), _num(syn, c)
        if len(a) and len(b):
            lo, hi = float(np.quantile(a, 0.02)), float(np.quantile(a, 0.98))
            if hi > lo:
                out[f"{c}:range"] = min(1.0, max(0.0, min(hi, b.max()) - max(lo, b.min())) / (hi - lo))
    return out


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def evaluate_privacy_attacks(
    train: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    syn: list[dict[str, Any]],
    cat: list[str],
) -> dict[str, Any]:
    """Lightweight legacy singling-out & categorical-mode probe (see anonymeter_bridge.py
    and 03_privacy_evaluation.ipynb for full validated Anonymeter Singling-Out, Linkability,
    and Inference attacks). Never reports 0 attempts as 0 risk.
    """
    so = compute_singling_out_risk(train, syn, cat, holdout_records=holdout)
    n_so = int(so.get("syn_uniques_checked") or 0)
    k_tr = int(so.get("train_singled_out") or 0)
    k_ho = int(so.get("holdout_singled_out") or 0)
    so_ci = _wilson_ci(k_tr, n_so)

    # Attribute Inference attack: predict last categorical column from first two QIs using syn mode
    inf_result: dict[str, Any] = {"risk": np.nan, "p_train": np.nan, "p_holdout": np.nan, "n_attacks": 0}
    if len(cat) >= 3:
        qis, secret = cat[:2], cat[2]
        syn_map: dict[tuple[Any, ...], Counter[Any]] = {}
        for s in syn:
            syn_map.setdefault(tuple(s.get(c) for c in qis), Counter())[s.get(secret)] += 1
        pred_map = {k: ctr.most_common(1)[0][0] for k, ctr in syn_map.items()}
        tr_hits = sum(1 for r in train if pred_map.get(tuple(r.get(c) for c in qis)) == r.get(secret))
        ho_hits = sum(1 for r in holdout if pred_map.get(tuple(r.get(c) for c in qis)) == r.get(secret))
        p_tr = tr_hits / max(len(train), 1)
        p_ho = ho_hits / max(len(holdout), 1)
        inf_result = {
            "secret": secret,
            "qis": qis,
            "p_train": float(p_tr),
            "p_holdout": float(p_ho),
            "risk": float(max(0.0, p_tr - p_ho)),
            "n_train": len(train),
            "n_holdout": len(holdout),
        }

    return {
        "singling_out": {
            "risk": so.get("risk"),
            "p_train": so.get("p_train"),
            "p_holdout": so.get("p_holdout"),
            "n_attacks": n_so,
            "train_hits": k_tr,
            "holdout_hits": k_ho,
            "p_train_ci95": so_ci,
            "qis": so.get("qis", []),
        },
        "attribute_inference": inf_result,
    }


def check_toml_disclosure(model: PortableModel, train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Direct portable-model artifact disclosure audit (P1.2): inspect exported TOML text."""
    toml_text = dumps_model(model, "toml")
    names = {r["full_name"] for r in train_rows if "full_name" in r and r["full_name"]}
    emails = {r["email"] for r in train_rows if "email" in r and r["email"]}
    name_hits = sum(1 for n in names if n in toml_text)
    email_hits = sum(1 for e in emails if e in toml_text)
    return {
        "toml_bytes": len(toml_text.encode("utf-8")),
        "source_names_checked": len(names),
        "source_names_in_toml": name_hits,
        "source_emails_checked": len(emails),
        "source_emails_in_toml": email_hits,
        "clean": (name_hits == 0 and email_hits == 0),
    }


def check_business_rules(dataset_name: str, rows: list[dict[str, Any]]) -> dict[str, float]:
    """Check agreement with known deterministic domain rules (P1.3)."""
    if not rows:
        return {}
    if dataset_name == "Workforce" and "experience_years" in rows[0] and "age" in rows[0]:
        ok = sum(1 for r in rows if float(r["experience_years"]) <= float(r["age"]) - 18)
        return {"experience_le_age_minus_18": ok / len(rows)}
    if dataset_name == "Credit" and all(k in rows[0] for k in ("credit_score", "debt_ratio", "income", "approved")):
        ok = sum(
            1
            for r in rows
            if (r["approved"] == "yes")
            == (float(r["credit_score"]) > 640 and float(r["debt_ratio"]) < 0.45 and float(r["income"]) > 25000)
        )
        return {"credit_approval_rule": ok / len(rows)}
    return {}


def canonical_sample_hash(rows: list[dict[str, Any]], order_independent: bool = False) -> str:
    """Canonical SHA-256 hash of a synthetic sample (for P0.3 & P2 verification)."""
    lines = [json.dumps(r, sort_keys=True, default=str) for r in rows]
    if order_independent:
        lines.sort()
    payload = "\n".join(lines).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def evaluate_tables(
    train: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    syn: list[dict[str, Any]],
    relations: list[tuple[str, str, str]],
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    """Compute the full PDF metric suite for one synthetic table."""
    cont, cat = infer_columns(train, exclude)
    ks = ks_per_column(holdout, syn, cont)
    tv = tvd_per_column(holdout, syn, cat)
    rc, sc = correlation_matrices(holdout, syn, cont)
    iu = np.triu_indices(len(cont), k=1)

    cond_det = conditional_errors_detailed(holdout, syn, relations)
    cond_vals = [v["mean_error"] for v in cond_det.values() if not np.isnan(v["mean_error"])]
    cond_lo_vals = [v["bound_lo"] for v in cond_det.values() if not np.isnan(v["bound_lo"])]
    cond_hi_vals = [v["bound_hi"] for v in cond_det.values() if not np.isnan(v["bound_hi"])]
    cond_insuff = any(v["insufficient_support"] for v in cond_det.values())
    cond_skipped_mass = float(max((v["skipped_ref_mass"] for v in cond_det.values()), default=0.0))

    cov = coverage(holdout, syn, cont, cat)

    excl = set(exclude or set()) | {"id", "full_name", "email"}
    exact = compute_exact_match_rate(train, syn, exclude_keys=excl)["rate"]
    dcr = compute_dcr_ratio(train, syn, holdout_records=holdout, numeric_cols=cont, max_sample=None)
    leak = compute_outlier_leakage(train, syn, cont, cat)
    sing = compute_singling_out_risk(train, syn, cat, holdout_records=holdout)

    return {
        "ks": float(np.mean(list(ks.values()))) if ks else np.nan,
        "tvd": float(np.mean(list(tv.values()))) if tv else np.nan,
        "corr_error": float(np.mean(np.abs(rc[iu] - sc[iu]))) if len(cont) >= 2 else np.nan,
        "cond_error": float(np.mean(cond_vals)) if cond_vals else np.nan,
        "cond_bound_lo": float(np.mean(cond_lo_vals)) if cond_lo_vals else np.nan,
        "cond_bound_hi": float(np.mean(cond_hi_vals)) if cond_hi_vals else np.nan,
        "cond_insufficient_support": bool(cond_insuff),
        "cond_skipped_mass": cond_skipped_mass,
        "coverage": float(min(cov.values())) if cov else np.nan,
        "exact_match": float(exact),
        "dcr_ratio": float(dcr["ratio"]) if dcr["ratio"] is not None else np.nan,
        "dcr_equal_size_ratio": float(dcr["equal_size_ratio"]) if dcr.get("equal_size_ratio") is not None else np.nan,
        "dcr_median_train": float(dcr["median_dcr_train"]) if dcr.get("median_dcr_train") is not None else np.nan,
        "dcr_median_ref": float(dcr["median_dcr_ref"]) if dcr.get("median_dcr_ref") is not None else np.nan,
        "dcr_zero_dist_rate": float(dcr.get("zero_distance_train_rate", np.nan)),
        "outlier_leakage": float(leak["leakage_rate"]),
        "singling_out": float(sing["risk"]) if sing.get("risk") is not None else np.nan,
        "singling_out_n": int(sing.get("syn_uniques_checked") or 0),
        "singling_out_insufficient_evidence": bool(sing.get("insufficient_evidence", int(sing.get("syn_uniques_checked") or 0) == 0)),
        "singling_out_p_train": float(sing["p_train"]) if sing.get("p_train") is not None else np.nan,
        "singling_out_p_holdout": float(sing["p_holdout"]) if sing.get("p_holdout") is not None else np.nan,
    }


def passes(metric: str, value: float, cond_insufficient_support: bool = False) -> bool:
    if metric == "cond_error" and cond_insufficient_support:
        return False
    op, thr = THRESHOLDS[metric]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return {"<=": value <= thr + 1e-12, ">=": value >= thr - 1e-12, "==": abs(value - thr) <= 1e-12}[op]


def threshold_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    metrics = [m for m in THRESHOLDS if m in df.columns]
    view = df[[group_col] + metrics].copy()
    insuff_col = df["cond_insufficient_support"].tolist() if "cond_insufficient_support" in df.columns else [False] * len(df)
    for m in metrics:
        cells = []
        for idx, v in enumerate(df[m]):
            insuff = bool(insuff_col[idx]) if m == "cond_error" else False
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("N/A (0 attempts)" if m == "singling_out" else "N/A")
            elif m == "singling_out":
                row = df.iloc[idx]
                detail = (f"{int(row.valid_singling_out_splits)}/{int(row.splits)} splits, "
                          f"n={int(row.singling_out_n)}") if "splits" in row else "see counts"
                cells.append(f"{v:.3f} ({detail}, diagnostic)")
            elif insuff:
                cells.append(f"{v:.3f} ✗ (missing grp)")
            else:
                cells.append(f"{v:.3f} {'✓' if passes(m, v) else '✗'}")
        view[m] = cells
    view.columns = [group_col] + [f"{METRIC_LABELS[m]} ({THRESHOLDS[m][0]} {THRESHOLDS[m][1]:g})" for m in metrics]
    return view


# ------------------------------------------------------------------- Caligo runners
def fit_caligo(
    train: list[dict[str, Any]],
    profile: str = "balanced",
    model_id: str = "bench",
    entity: str = "records",
    seed: int | None = None,
) -> tuple[PortableModel, float]:
    t0 = time.perf_counter()
    model = learn_portable_model({entity: train}, model_id=model_id, policy=PrivacyPolicy.from_profile(profile), seed=seed)
    return model, time.perf_counter() - t0


def sample_caligo(model: PortableModel, n: int, seed: int, entity: str = "records") -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    out = generate_dataset(model, GenerationPolicy(seed=seed, counts={entity: n}))
    return out["data"][entity], time.perf_counter() - t0


def artifact_bytes(model: PortableModel) -> int:
    return len(dumps_model(model, "toml").encode("utf-8"))


def csv_bytes(rows: list[dict[str, Any]]) -> int:
    return len(pd.DataFrame(rows).to_csv(index=False).encode("utf-8"))


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


# ------------------------------------------------------------------- baselines
def independent_model(model: PortableModel) -> PortableModel:
    indep = model.model_copy(deep=True)
    for entity in indep.entities.values():
        entity.dependencies = []
    indep.model_id = f"{model.model_id}_independent"
    indep.model_digest = indep.compute_digest()
    return indep


def bootstrap_rows(train: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    idx = np.random.default_rng(seed).integers(0, len(train), size=n)
    return [dict(train[i]) for i in idx]


def sdv_available() -> bool:
    try:
        import sdv  # noqa: F401
        return True
    except Exception:
        return False


class SDVBaseline:
    """Thin wrapper around an SDV single-table synthesizer (CPU, seeded via _set_random_state).

    Expects analytical-only rows (same input columns as Caligo in notebook 02).
    """

    def __init__(self, kind: str, seed: int = MASTER_SEED, epochs: int = 300):
        self.kind = kind
        self.seed = seed
        self.epochs = epochs
        self.model = None

    def fit(self, train: list[dict[str, Any]]) -> float:
        import torch
        from sdv.metadata import Metadata
        from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

        t0 = time.perf_counter()
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        df = pd.DataFrame(train)
        metadata = Metadata.detect_from_dataframes({"table": df})
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                metadata.update_column(column_name=col, sdtype="categorical", table_name="table")
        if self.kind == "gaussian_copula":
            self.model = GaussianCopulaSynthesizer(metadata)
        elif self.kind == "ctgan":
            self.model = CTGANSynthesizer(metadata, epochs=self.epochs, enable_gpu=False, verbose=False)
        elif self.kind == "tvae":
            self.model = TVAESynthesizer(metadata, epochs=self.epochs, enable_gpu=False, verbose=False)
        else:
            raise ValueError(self.kind)
        self.model.fit({"table": df})
        return time.perf_counter() - t0

    def sample(self, n: int, seed: int) -> tuple[list[dict[str, Any]], float]:
        import torch

        t0 = time.perf_counter()
        np.random.seed(seed)
        torch.manual_seed(seed)
        # SDV 2.2.0 fixes its internal RNG after fit(); _set_random_state(seed) ensures
        # distinct draws across seeds and exact replay on the same seed (P0.3).
        self.model._set_random_state(seed)
        out = self.model.sample(n)["table"]
        rows = out.to_dict(orient="records")
        elapsed = time.perf_counter() - t0
        return rows, elapsed

    def artifact_bytes(self) -> int:
        import pickle

        return len(pickle.dumps(self.model))


def compute_repeated_equal_size_dcr(
    train: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    syn: list[dict[str, Any]],
    numeric_cols: list[str],
    n_subsamples: int = 5,
    base_seed: int = MASTER_SEED,
    exclude_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Full DCR + repeated matched-reference equal-size DCR subsamples + held-out natural duplicate rate (P0-D)."""
    seeds = [base_seed + 17 * k for k in range(n_subsamples)]
    eq_ratios: list[float] = []
    full_res: dict[str, Any] = {}
    for idx, sd in enumerate(seeds):
        r = compute_dcr_ratio(train, syn, holdout_records=holdout, numeric_cols=numeric_cols, max_sample=None, calibration_seed=sd)
        if idx == 0:
            full_res = r
        if r.get("equal_size_ratio") is not None:
            eq_ratios.append(float(r["equal_size_ratio"]))
    excl = set(exclude_keys or set()) | {"id", "full_name", "email"}
    syn_exact = compute_exact_match_rate(train, syn, exclude_keys=excl)["rate"]
    nat_dup = compute_exact_match_rate(train, holdout, exclude_keys=excl)["rate"]
    return {
        "full_ratio": float(full_res["ratio"]) if full_res.get("ratio") is not None else np.nan,
        "equal_size_mean": float(np.mean(eq_ratios)) if eq_ratios else np.nan,
        "equal_size_std": float(np.std(eq_ratios, ddof=1)) if len(eq_ratios) > 1 else 0.0,
        "equal_size_min": float(np.min(eq_ratios)) if eq_ratios else np.nan,
        "equal_size_max": float(np.max(eq_ratios)) if eq_ratios else np.nan,
        "equal_size_n": full_res.get("equal_size_n"),
        "n_subsamples": len(eq_ratios),
        "subsample_seeds": seeds,
        "zero_distance_train_rate": float(full_res.get("zero_distance_train_rate", np.nan)),
        "exact_match_train_syn": float(syn_exact),
        "heldout_natural_dup_rate": float(nat_dup),
        "columns_used": list(full_res.get("columns_used") or numeric_cols),
    }
