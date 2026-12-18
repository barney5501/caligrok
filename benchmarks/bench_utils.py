"""Shared helpers for the Caligo academic benchmark notebooks.

Everything here is deterministic and fully offline:
  * reference datasets are generated from known ground-truth processes (fixed seeds);
  * fidelity / privacy metrics follow the definitions and success thresholds of the
    10.12 Detailed Specification PDF and are computed identically for every method,
    so Caligo and external baselines are compared on exactly the same footing;
  * plotting helpers give all figures a consistent, publication-style look.
"""

from __future__ import annotations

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
    "dcr_ratio": "DCR ratio",
    "outlier_leakage": "Outlier/config leakage",
    "singling_out": "Singling-out risk",
}


# --------------------------------------------------------------------------- style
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
    """Apply a clean, consistent matplotlib style for all benchmark figures."""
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
ROLE_CPT = {  # P(role | department): strong categorical-categorical affinity
    "Engineering": [0.70, 0.08, 0.12, 0.10],
    "Data": [0.25, 0.60, 0.05, 0.10],
    "QA": [0.15, 0.05, 0.72, 0.08],
    "Product": [0.20, 0.35, 0.10, 0.35],
    "Security": [0.55, 0.20, 0.15, 0.10],
    "Operations": [0.25, 0.25, 0.20, 0.30],
}
SENIORITY_LEVELS = ["Junior", "Mid", "Senior", "Lead"]
SENIORITY_PROBS = [0.30, 0.38, 0.24, 0.08]
SALARY_BY_SENIORITY = {  # conditional distribution of salary given seniority (log-normal)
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
CITY_PROBS = [0.31, 0.19, 0.17, 0.12, 0.10, 0.08, 0.022, 0.008]  # last two are rare (<2-3%)


def make_workforce_dataset(n: int = 6000, seed: int = MASTER_SEED) -> list[dict[str, Any]]:
    """Employee-like reference table with known marginal and dependency structure.

    Ground truth:
      * department -> role and department -> work_mode  (categorical CPT affinity)
      * seniority  -> salary                             (conditional log-normal)
      * age ~ Normal, experience_years ~ right-skewed, performance_score ~ bimodal mixture,
        commute_km ~ Exponential  (non-parametric marginal -> histogram fallback)
      * Gaussian-copula dependence between age, experience_years, salary, performance_score
      * city contains rare categories; salary contains a few extreme outliers
      * full_name / email are direct identifiers (PII) with email derived from the name
    """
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
    # A handful of extreme salary outliers (executives) to probe outlier leakage.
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
    """Second reference table (loan applications) with a different structure.

    Ground truth: education -> employment (CPT), employment -> income (conditional),
    nonlinear dependence between income and loan_amount, credit_score ~ Beta-like,
    debt_ratio with a heavy right tail, region with one rare category.
    """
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


def split_train_holdout(
    rows: list[dict[str, Any]], holdout_fraction: float = 0.3, seed: int = MASTER_SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic train / holdout split (holdout is never seen by any learner)."""
    idx = np.random.default_rng(seed).permutation(len(rows))
    n_hold = int(round(len(rows) * holdout_fraction))
    hold = [rows[i] for i in idx[:n_hold]]
    train = [rows[i] for i in idx[n_hold:]]
    return train, hold


# ---------------------------------------------------------------- column typing
def infer_columns(rows: list[dict[str, Any]], exclude: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Return (continuous_cols, categorical_cols), skipping identifiers and PII-like columns."""
    exclude = set(exclude or set()) | {"id", "full_name", "email"}
    cont, cat = [], []
    for key, value in rows[0].items():
        if key in exclude or key.endswith("_id"):
            continue
        if isinstance(value, bool):
            cat.append(key)
        elif isinstance(value, (int, float)):
            cont.append(key)
        else:
            cat.append(key)
    return cont, cat


# ------------------------------------------------------------------- metrics
def _num(rows: list[dict[str, Any]], col: str) -> np.ndarray:
    return np.array([float(r[col]) for r in rows if isinstance(r.get(col), (int, float)) and not isinstance(r.get(col), bool)])


def tvd(a: list[Any], b: list[Any]) -> float:
    """Total variation distance between two empirical categorical distributions."""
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


def correlation_matrices(ref: list[dict[str, Any]], syn: list[dict[str, Any]], cont: list[str]) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([[float(r.get(c) or 0.0) for c in cont] for r in ref])
    b = np.array([[float(s.get(c) or 0.0) for c in cont] for s in syn])
    return np.nan_to_num(np.corrcoef(a, rowvar=False)), np.nan_to_num(np.corrcoef(b, rowvar=False))


def conditional_errors(
    ref: list[dict[str, Any]], syn: list[dict[str, Any]], relations: list[tuple[str, str, str]]
) -> dict[str, float]:
    """Conditional error for declared relations (parent, target, kind in {'cat','cont'}).

    For each parent category: TVD between conditional target distributions (categorical
    target) or KS statistic (continuous target); averaged over parent categories.
    """
    out = {}
    for parent, target, kind in relations:
        errs = []
        for value in sorted({r.get(parent) for r in ref if r.get(parent) is not None}, key=str):
            if kind == "cat":
                a = [r.get(target) for r in ref if r.get(parent) == value and r.get(target) is not None]
                b = [s.get(target) for s in syn if s.get(parent) == value and s.get(target) is not None]
                if len(a) >= 5 and len(b) >= 5:
                    errs.append(tvd(a, b))
            else:
                a = [float(r[target]) for r in ref if r.get(parent) == value and isinstance(r.get(target), (int, float))]
                b = [float(s[target]) for s in syn if s.get(parent) == value and isinstance(s.get(target), (int, float))]
                if len(a) >= 5 and len(b) >= 5:
                    errs.append(float(stats.ks_2samp(a, b).statistic))
        if errs:
            out[f"{parent}->{target}"] = float(np.mean(errs))
    return out


def coverage(ref: list[dict[str, Any]], syn: list[dict[str, Any]], cont: list[str], cat: list[str]) -> dict[str, float]:
    """Category coverage (non-rare categories, >=2%) and range coverage ([2%, 98%] range)."""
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


def evaluate_tables(
    train: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    syn: list[dict[str, Any]],
    relations: list[tuple[str, str, str]],
    exclude: set[str] | None = None,
) -> dict[str, float]:
    """Compute the PDF metric suite for one synthetic table.

    Fidelity is measured against the unseen *holdout* split (generalization), while the
    privacy checks compare the synthetic table with the *training* records (and use the
    holdout as the control group for DCR and singling-out), as specified in the PDF.
    """
    cont, cat = infer_columns(train, exclude)
    ks = ks_per_column(holdout, syn, cont)
    tv = tvd_per_column(holdout, syn, cat)
    rc, sc = correlation_matrices(holdout, syn, cont)
    iu = np.triu_indices(len(cont), k=1)
    cond = conditional_errors(holdout, syn, relations)
    cov = coverage(holdout, syn, cont, cat)

    excl = set(exclude or set()) | {"id", "full_name", "email"}
    exact = compute_exact_match_rate(train, syn, exclude_keys=excl)["rate"]
    dcr = compute_dcr_ratio(train, syn, holdout_records=holdout, numeric_cols=cont)["ratio"]
    leak = compute_outlier_leakage(train, syn, cont, cat)["leakage_rate"]
    sing = compute_singling_out_risk(train, syn, cat, holdout_records=holdout)["risk"]

    return {
        "ks": float(np.mean(list(ks.values()))) if ks else np.nan,
        "tvd": float(np.mean(list(tv.values()))) if tv else np.nan,
        "corr_error": float(np.mean(np.abs(rc[iu] - sc[iu]))) if len(cont) >= 2 else np.nan,
        "cond_error": float(np.mean(list(cond.values()))) if cond else np.nan,
        "coverage": float(min(cov.values())) if cov else np.nan,
        "exact_match": float(exact),
        "dcr_ratio": float(dcr) if dcr is not None else np.nan,
        "outlier_leakage": float(leak),
        "singling_out": float(sing) if sing is not None else np.nan,
    }


def passes(metric: str, value: float) -> bool:
    op, thr = THRESHOLDS[metric]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return {"<=": value <= thr + 1e-12, ">=": value >= thr - 1e-12, "==": abs(value - thr) <= 1e-12}[op]


def threshold_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Return a PASS/FAIL view of metric columns against the PDF thresholds."""
    metrics = [m for m in THRESHOLDS if m in df.columns]
    view = df[[group_col] + metrics].copy()
    for m in metrics:
        view[m] = [f"{v:.3f} {'✓' if passes(m, v) else '✗'}" for v in df[m]]
    view.columns = [group_col] + [f"{METRIC_LABELS[m]} ({THRESHOLDS[m][0]} {THRESHOLDS[m][1]:g})" for m in metrics]
    return view


# ------------------------------------------------------------------- Caligo runners
def fit_caligo(train: list[dict[str, Any]], profile: str = "balanced", model_id: str = "bench", entity: str = "records") -> tuple[PortableModel, float]:
    """Learn a Caligo portable model under a privacy profile; return (model, fit_seconds)."""
    t0 = time.perf_counter()
    model = learn_portable_model({entity: train}, model_id=model_id, policy=PrivacyPolicy.from_profile(profile))
    return model, time.perf_counter() - t0


def sample_caligo(model: PortableModel, n: int, seed: int, entity: str = "records") -> tuple[list[dict[str, Any]], float]:
    """Generate n records from a Caligo model; return (rows, generation_seconds)."""
    t0 = time.perf_counter()
    out = generate_dataset(model, GenerationPolicy(seed=seed, counts={entity: n}))
    return out["data"][entity], time.perf_counter() - t0


def artifact_bytes(model: PortableModel) -> int:
    """Size of the portable TOML artifact in bytes."""
    return len(dumps_model(model, "toml").encode("utf-8"))


def csv_bytes(rows: list[dict[str, Any]]) -> int:
    return len(pd.DataFrame(rows).to_csv(index=False).encode("utf-8"))


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0



# ------------------------------------------------------------------- baselines
def independent_model(model: PortableModel) -> PortableModel:
    """Independent Marginal Sampling baseline: the same learned marginals, no dependencies."""
    indep = model.model_copy(deep=True)
    for entity in indep.entities.values():
        entity.dependencies = []
    indep.model_id = f"{model.model_id}_independent"
    indep.model_digest = indep.compute_digest()
    return indep


def bootstrap_rows(train: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Row bootstrap baseline: resample training records with replacement (a memorizing 'model')."""
    idx = np.random.default_rng(seed).integers(0, len(train), size=n)
    return [dict(train[i]) for i in idx]


def sdv_available() -> bool:
    try:
        import sdv  # noqa: F401
        return True
    except Exception:
        return False


class SDVBaseline:
    """Thin wrapper around an SDV single-table synthesizer (CPU, seeded).

    kind is one of gaussian_copula, ctgan, tvae. Identifier / PII columns are dropped
    before fitting so every method is judged on the same analytical columns.
    """

    def __init__(self, kind: str, seed: int = MASTER_SEED, epochs: int = 300, drop: set[str] | None = None):
        self.kind = kind
        self.seed = seed
        self.epochs = epochs
        self.drop = set(drop or set()) | {"id", "full_name", "email"}
        self.model = None

    def _frame(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame([{k: v for k, v in r.items() if k not in self.drop} for r in rows])

    def fit(self, train: list[dict[str, Any]]) -> float:
        import torch
        from sdv.metadata import Metadata
        from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        df = self._frame(train)
        metadata = Metadata.detect_from_dataframes({"table": df})
        # Force every non-numeric column to be treated as categorical. Automatic detection
        # can misread text categories (e.g. a column named "city") as addresses/PII and
        # replace them with fake values, which would unfairly penalize the SDV baselines.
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
        t0 = time.perf_counter()
        self.model.fit({"table": df})
        return time.perf_counter() - t0

    def sample(self, n: int, seed: int) -> tuple[list[dict[str, Any]], float]:
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        out = self.model.sample(n)["table"]
        elapsed = time.perf_counter() - t0
        return out.to_dict(orient="records"), elapsed

    def artifact_bytes(self) -> int:
        import pickle

        return len(pickle.dumps(self.model))
