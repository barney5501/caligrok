"""Build 03_privacy_evaluation.ipynb — comprehensive Round 3 privacy evaluation (P0-A..P0-F)."""

from __future__ import annotations

import nbformat as nbf


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip("\n"))


def build_nb3() -> list:
    return [
        md(r"""
# Caligo — Comprehensive Privacy Evaluation & Threat-Model Audit (Round 3)

This notebook implements the Round 3 peer-review privacy protocol (**P0-A through P0-F**) using the
real **Anonymeter** library (Giomi et al., 2023; doi:10.56553/popets-2023-0055) executed in an
isolated Python 3.12 environment (.venv-anonymeter, exact version recorded in
reproducibility_manifest.json).

**Scope & honesty statement:** Caligo applies heuristic masking (PII semantic replacement, rare
category & rare joint CPT cell suppression, quantile clipping + boundary shifting, and ephemeral
Laplace parameter noise). It does **not** provide a formal end-to-end Differential Privacy guarantee,
and all unfavorable or inconclusive empirical results are reported verbatim.
"""),
        md(r"""
## 1. Frozen Threat Models, Scenarios, and Decision Rules (P0-A)

We separate two distinct release threat models on public or simulated data only:

| Dimension | Threat Model 1: Generated Table Release | Threat Model 2: Portable TOML Release |
|---|---|---|
| **Recipient capability** | Receives one synthetic table S of size n_syn = n_holdout | Receives the exported .toml model + generator (unlimited repeated sampling) |
| **Auxiliary knowledge** | Partial quasi-identifiers (demographics, department/age/city, education/marital_status) | Same auxiliary knowledge + full inspection of TOML bounds, category labels, CPTs, conditional specs, copula |
| **Sensitive attributes** | Workforce: salary, work_mode; Credit: approved, income; Adult: income, hours_per_week; Covtype: cover_type, Elevation | Planted fabricated identifiers, rare categories, rare joint CPT cells, and extreme numeric outliers |
| **Plausible attacks** | Anonymeter Singling-Out (univariate 1-col & multivariate 3-col), Linkability (2 auxiliary views, k in {1, 5}), Inference (regression & classification); DCR & exact-match checks | Direct TOML inspection comparing matched models trained with vs. without planted records + repeated-sampling recovery across budgets N in {1k, 10k, 100k} |
| **Predefined budget & precision** | n_attacks = 200 per attack (capped at min(n_train, n_ctrl)), 95% residual excess-risk CIs (Giomi et al.) + 95% Wilson rate CIs | Exact presence/absence in TOML + exact recovery count across 1k, 10k, 100k draws |
| **Zero-attempt rule (P0-C)** | Zero effective attacks => N/A / NaN (insufficient evidence), **never** 0.0 or pass | N/A |
| **Limitations** | Finite-sample attack power on low-cardinality tables; high raw inference accuracy can reflect population structure rather than training memorization (measured via train-vs-control excess risk) | Does not prove formal (eps, delta)-DP; inspects specific planted disclosure vectors |
"""),
        code(r"""
import json, sys, time, warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sdv")
warnings.filterwarnings("ignore", category=FutureWarning, module="sdv")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

HERE = Path.cwd() if (Path.cwd() / "bench_utils.py").exists() else Path.cwd() / "benchmarks"
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

import bench_utils as bu
import anonymeter_bridge as ab
from caligo.core.schema import PrivacyPolicy
from caligo.core.serialization import dumps_model
from caligo.analyzer.learner import learn_portable_model

bu.set_style()
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

env_info = ab.anonymeter_env_info()
print("Real Anonymeter environment:", env_info)

DATASETS = {
    "Workforce": {
        "rows": bu.strip_pii_and_ids(bu.make_workforce_dataset(6000, seed=bu.MASTER_SEED)),
        "link_views": [
            (["department", "age", "city"], ["role", "salary", "work_mode"]),
            (["seniority", "experience_years", "city"], ["department", "performance_score", "commute_km"]),
        ],
        "inferences": [
            (["seniority", "age", "experience_years", "department"], "salary", True),
            (["department", "role", "city", "commute_km"], "work_mode", False),
        ],
    },
    "Credit": {
        "rows": bu.make_credit_dataset(5000, seed=bu.MASTER_SEED + 1),
        "link_views": [
            (["age", "education", "region"], ["employment", "income", "approved"]),
            (["education", "credit_score", "region"], ["loan_amount", "debt_ratio", "approved"]),
        ],
        "inferences": [
            (["credit_score", "debt_ratio", "income", "employment"], "approved", False),
            (["education", "employment", "age", "loan_amount"], "income", True),
        ],
    },
    "Adult": {
        "rows": bu.load_public_dataset("adult"),
        "link_views": [
            (["age", "sex", "education"], ["occupation", "marital_status", "income"]),
            (["workclass", "education_num", "sex"], ["hours_per_week", "capital_gain", "income"]),
        ],
        "inferences": [
            (["age", "education", "marital_status", "occupation", "hours_per_week", "sex"], "income", False),
            (["age", "sex", "occupation", "workclass", "marital_status"], "hours_per_week", True),
        ],
    },
    "Covtype": {
        "rows": bu.load_public_dataset("covtype"),
        "link_views": [
            (["Elevation", "Aspect", "Slope"], ["wilderness_area", "Horizontal_Distance_To_Roadways", "cover_type"]),
            (["Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways"], ["Hillshade_9am", "Hillshade_Noon", "cover_type"]),
        ],
        "inferences": [
            (["Elevation", "Aspect", "Slope", "wilderness_area", "Horizontal_Distance_To_Roadways"], "cover_type", False),
            (["wilderness_area", "Horizontal_Distance_To_Roadways", "cover_type", "Slope"], "Elevation", True),
        ],
    },
}

N_SPLITS = 3
for name, ds in DATASETS.items():
    ds["splits"] = bu.make_paired_splits(ds["rows"], n_splits=N_SPLITS, holdout_fraction=0.30, base_seed=bu.MASTER_SEED)
print("Loaded all 4 frozen datasets with 3 paired 70/30 splits.")
"""),
        md(r"""
## 2. Attack Sensitivity Validation & Positive Controls (P0-C)

Compare partial copying on Workforce with a fresh population draw. On each Adult split,
take disjoint target, control and negative-release blocks. Randomly permute all target rows
for the positive release so every attacked target is included. Value overlap can also occur
naturally in the negative arm. The two views are each tested at both k values. Uniqueness
counts synthetic rows with no duplicate in that view.

Flag sensitivity as demonstrated only when the positive arm beats its naive baseline
and its lower 95% risk limit exceeds the negative arm's upper limit. This descriptive
screen is specific to the tested dataset, view and split. A small risk with unresolved
sensitivity offers weak evidence about disclosure.
"""),
        code(r"""
ATTACK_BUDGET = 200
wf_sp_seed, wf_tr, wf_ho = DATASETS["Workforce"]["splits"][0]
wf_indep_pop = bu.strip_pii_and_ids(bu.make_workforce_dataset(len(wf_ho), seed=bu.MASTER_SEED + 77777))

def build_partial_copy(train_rows, indep_rows, copy_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    n = len(indep_rows)
    n_copy = int(round(n * copy_frac))
    copied_idx = rng.choice(len(train_rows), size=n_copy, replace=False) if n_copy > 0 else []
    copied = [dict(train_rows[i]) for i in copied_idx]
    fresh = [dict(indep_rows[i]) for i in range(n - n_copy)]
    out = copied + fresh
    rng.shuffle(out)
    return out

def make_dataset_attacks(ds_cfg: dict, budget: int = 200) -> list[dict]:
    atks = [
        {"kind": "singling_out_univariate", "n_attacks": budget},
        {"kind": "singling_out_multivariate", "n_attacks": budget, "n_cols": 3},
    ]
    for va, vb in ds_cfg["link_views"]:
        for k in (1, 5):
            atks.append({"kind": "linkability", "aux_cols": [va, vb], "n_attacks": budget, "n_neighbors": k})
    for aux, secret, reg in ds_cfg["inferences"]:
        atks.append({"kind": "inference", "aux_cols": aux, "secret": secret, "regression": reg, "n_attacks": budget})
    return atks

wf_attacks_ctrl = make_dataset_attacks(DATASETS["Workforce"])
ctrl_jobs = []
for frac in (0.0, 0.10, 0.30, 1.00):
    syn_c = build_partial_copy(wf_tr, wf_indep_pop, frac, seed=bu.MASTER_SEED + int(frac * 1000))
    ctrl_jobs.append({
        "ori": wf_tr, "syn": syn_c, "ctrl": wf_ho, "seed": 42,
        "meta": {"dataset": "Workforce", "split": 0, "control_copy_frac": frac},
        "attacks": wf_attacks_ctrl,
    })

for split, (_, train, holdout) in enumerate(DATASETS["Adult"]["splits"]):
    n = len(holdout)
    known = train[:n]
    assert len(train) >= 2*n
    order = np.random.default_rng(42 + split).permutation(n)
    for frac, release in [(0, train[n:2*n]), (1, known)]:
        ctrl_jobs.append(dict(ori=known, ctrl=holdout, syn=[release[i] for i in order],
                              seed=42 + split, attacks=make_dataset_attacks(DATASETS["Adult"]),
                              meta=dict(dataset="Adult", split=split, control_copy_frac=frac)))

ctrl_df = pd.DataFrame(ab.run_anonymeter_batch(ctrl_jobs)["rows"])
keys = ["dataset", "split", "attack_type", "target"]
sep_flags = {}
for key, grp in ctrl_df.groupby(keys):
    neg = grp[grp.control_copy_frac == 0].iloc[0]
    pos = grp[grp.control_copy_frac == 1].iloc[0]
    separated = pos.risk_ci_lo > neg.risk_ci_hi and not pos.insufficient_evidence
    sep_flags[key] = "separated" if separated else "unresolved"

def sensitivity(row):
    return sep_flags.get(tuple(row[k] for k in keys), "untested")

ctrl_df["sensitivity_status"] = ctrl_df.apply(sensitivity, axis=1)
ctrl_df.to_csv(RESULTS / "nb3_anonymeter_controls.csv", index=False)
display(ctrl_df[ctrl_df.control_copy_frac == 1][keys + [
    "target_value_overlap", "risk", "risk_ci_lo", "risk_ci_hi", "sensitivity_status"]].round(4))
"""),
        md(r"""
## 3. Anonymeter Evaluation Across Datasets, Profiles, and Baselines (P0-B, P0-C)

We run real Anonymeter (singling_out_univariate, singling_out_multivariate, two justified
linkability views at k=1 and k=5, and two justified inference targets per dataset) across:
- **All 4 datasets** (Workforce, Credit, Adult, Covtype),
- **All 3 Caligo profiles** (fidelity, balanced, privacy) across all 3 paired splits,
- **Comparable baselines** (Independent Sampling derived from the same balanced Caligo artifact,
  Bootstrap (rows), SDV GaussianCopula across all 3 splits; SDV CTGAN and SDV TVAE on Split 0 —
  split 1/2 neural baselines are omitted here solely for CPU runtime budget and noted explicitly;
  all 3 splits of CTGAN/TVAE are evaluated in NB2). Compare these methods on split 0 only.

The local adapter counts generated predicates before scoring and matches unique reference
sizes after deduplication. This measures singleton success on a subsample of training rows.
The full-reference counts, legacy adjusted estimates and `legacy_warnings` are diagnostics only.
Rates are raw proportions. Risk uses Anonymeter's Wilson-centered estimates and per-run 95% intervals.
The random inference baseline pairs samples by position. Numeric success uses the library
default of 5% relative to the guess. Weak attacks and zero attempts are flagged separately.
Runtime errors abort the run. View-specific estimates stay separate. Anonymeter 1.1.0
uses unordered Polars unique/group-by operations for singling-out query candidates;
seeds do not ensure identical predicates across processes. Legacy size correction also
uses unseeded subsamples. The saved results describe this run.

Repeat Adult income inference at 1,000 targets per arm with three paired seeds per fixed
release. The original 200-target protocol remains separate. Within-release variation reflects
target sampling. Target hashes include selected row contents, not just positions.
Across splits the training data, fit and draw all change together.
"""),
        code(r"""
jobs = []
for ds_name, ds in DATASETS.items():
    atks = make_dataset_attacks(ds, budget=ATTACK_BUDGET)
    for sp_idx, (sp_seed, tr_k, ho_k) in enumerate(ds["splits"]):
        draw_seed = sp_seed + 101 + sp_idx
        fit_seed = sp_seed + 11
        m_bal = None
        for prof in bu.PROFILES:
            m_p, _ = bu.fit_caligo(tr_k, prof, model_id=f"cmp_{ds_name.lower()}_s{sp_idx}", seed=fit_seed)
            if prof == "balanced":
                m_bal = m_p
            syn_p, _ = bu.sample_caligo(m_p, len(ho_k), draw_seed)
            jobs.append({
                "ori": tr_k, "syn": syn_p, "ctrl": ho_k, "seed": 42 + sp_idx,
                "meta": {"dataset": ds_name, "method": f"Caligo ({prof})", "split": sp_idx},
                "attacks": atks,
            })
        syn_ind, _ = bu.sample_caligo(bu.independent_model(m_bal), len(ho_k), draw_seed)
        jobs.append({
            "ori": tr_k, "syn": syn_ind, "ctrl": ho_k, "seed": 42 + sp_idx,
            "meta": {"dataset": ds_name, "method": "Independent Sampling", "split": sp_idx},
            "attacks": atks,
        })
        syn_boot = bu.bootstrap_rows(tr_k, len(ho_k), draw_seed)
        jobs.append({
            "ori": tr_k, "syn": syn_boot, "ctrl": ho_k, "seed": 42 + sp_idx,
            "meta": {"dataset": ds_name, "method": "Bootstrap (rows)", "split": sp_idx},
            "attacks": atks,
        })
        gc = bu.SDVBaseline("gaussian_copula", seed=fit_seed)
        gc.fit(tr_k)
        syn_gc, _ = gc.sample(len(ho_k), draw_seed)
        jobs.append({
            "ori": tr_k, "syn": syn_gc, "ctrl": ho_k, "seed": 42 + sp_idx,
            "meta": {"dataset": ds_name, "method": "SDV GaussianCopula", "split": sp_idx},
            "attacks": atks,
        })
def run_releases(batch):
    for job in batch:
        meta = job["meta"]
        meta["sample_hash"] = bu.canonical_sample_hash(job["syn"], order_independent=True)[:12]
        if meta["dataset"] == "Adult":
            income = next(a for a in job["attacks"] if a.get("secret") == "income")
            job["attacks"] = job["attacks"] + [
                dict(income, seed=job["seed"] + offset, n_attacks=1000) for offset in (0, 100, 200)]
    return pd.DataFrame(ab.run_anonymeter_batch(batch)["rows"])

core = run_releases(jobs)
print("Primary evaluations including Adult repeats", len(core))
"""),
        code(r"""
neural_jobs = []
for ds_name, ds in DATASETS.items():
    sp_idx = 0
    sp_seed, tr_k, ho_k = ds["splits"][0]
    draw_seed, fit_seed = sp_seed + 101, sp_seed + 11
    atks = make_dataset_attacks(ds)
    for label, kind in [("SDV CTGAN", "ctgan"), ("SDV TVAE", "tvae")]:
        sdv_m = bu.SDVBaseline(kind, seed=fit_seed, epochs=300)
        sdv_m.fit(tr_k)
        syn_s, _ = sdv_m.sample(len(ho_k), draw_seed)
        neural_jobs.append({
            "ori": tr_k, "syn": syn_s, "ctrl": ho_k, "seed": 42 + sp_idx,
            "meta": {"dataset": ds_name, "method": label, "split": sp_idx},
            "attacks": atks,
        })
all_rows = pd.concat([core, run_releases(neural_jobs)], ignore_index=True)
all_rows["sensitivity_status"] = all_rows.apply(sensitivity, axis=1)
all_rows.loc[all_rows.requested_attacks != ATTACK_BUDGET, "sensitivity_status"] = "untested"
all_rows["interval_width"] = all_rows.risk_ci_hi - all_rows.risk_ci_lo
atk_df = all_rows[all_rows.requested_attacks == ATTACK_BUDGET].copy()
atk_df.to_csv(RESULTS / "nb3_anonymeter_attacks.csv", index=False)
group_keys = ["dataset", "method", "attack_type", "target"]
sum_df = atk_df.groupby(group_keys).agg(
    estimated_splits=("risk", "count"), total_splits=("split", "size"),
    weak_or_missing=("insufficient_evidence", "sum"),
    separated_controls=("sensitivity_status", lambda x: x.eq("separated").sum()),
    mean_eff_attacks=("effective_attacks", "mean"), mean_risk=("risk", "mean"),
    widest_split_ci=("interval_width", "max")).reset_index()
sum_df["weak_or_missing"] = sum_df["weak_or_missing"].astype(int)
sum_df.to_csv(RESULTS / "nb3_anonymeter_summary.csv", index=False)
display(sum_df.groupby("dataset")[["total_splits", "weak_or_missing", "separated_controls"]].sum())

adult = all_rows[(all_rows.dataset == "Adult") & (all_rows.attack_type == "inference_cls")]
paired = adult.groupby(["split", "requested_attacks", "attack_seed"])
assert (paired[["train_target_hash", "control_target_hash"]].nunique() == 1).all().all()
adult.to_csv(RESULTS / "nb3_adult_income.csv", index=False)
by_fit = adult.groupby(["method", "split", "requested_attacks"]).agg(
    seeds=("attack_seed", "size"), mean_risk=("risk", "mean"), target_sd=("risk", "std"),
    train=("main_rate", "mean"), majority=("train_constant_accuracy", "mean"),
    balanced=("train_balanced_accuracy", "mean"), control=("control_rate", "mean"))
display(by_fit.round(4))
display(Markdown("**Same-split comparison including both neural methods**"))
display(atk_df.query("split == 0 and attack_type == 'inference_cls'")[
    ["dataset", "method", "risk", "risk_ci_lo", "risk_ci_hi", "status"]].round(4))
"""),
        md(r"""
## 4. DCR Calibration, Partial-Copy Controls, 50/50 Split, and Held-Out Natural Duplicates (P0-D)

We preserve the original full-reference DCR verdict (>= 0.90 threshold, with its 70/30 size
calibration caveat) alongside repeated matched-reference equal-size DCR (5 subsamples, seeds recorded),
a 50/50 split experiment (n_train == n_holdout), partial-copy controls (0%, 10%, 30%, 100%), and
held-out natural duplicate rates across all 4 datasets. See NB2 for per-split overlap on
all methods. The 70/30 split-0 diagnostics reuse the exact main releases, identified by sample_hash.
Matched DCR can miss partial copying. Only full DCR carries the original threshold.
"""),
        code(r"""
dcr_rows = []
for ds_name, ds in DATASETS.items():
    cont_d, _ = bu.infer_columns(ds["rows"])
    sp_seed, tr0, ho0 = ds["splits"][0]
    for label in ("Caligo (balanced)", "Independent Sampling", "Bootstrap (rows)"):
        release = next(j for j in jobs if j["meta"]["dataset"] == ds_name
                       and j["meta"]["split"] == 0 and j["meta"]["method"] == label)
        s_rows = release["syn"]
        r = bu.compute_repeated_equal_size_dcr(tr0, ho0, s_rows, cont_d, n_subsamples=5, base_seed=bu.MASTER_SEED)
        dcr_rows.append({"experiment": "70_30_split0", "dataset": ds_name, "method": label,
                         "sample_hash": release["meta"]["sample_hash"], **r})

    tr50, ho50 = bu.split_train_holdout(ds["rows"], holdout_fraction=0.50, seed=bu.MASTER_SEED + 5050)
    m50, _ = bu.fit_caligo(tr50, "balanced", model_id=f"dcr50_{ds_name}", seed=bu.MASTER_SEED + 5061)
    syn50, _ = bu.sample_caligo(m50, len(ho50), bu.MASTER_SEED + 5051)
    r50 = bu.compute_repeated_equal_size_dcr(tr50, ho50, syn50, cont_d, n_subsamples=1, base_seed=bu.MASTER_SEED)
    dcr_rows.append({"experiment": "50_50_split", "dataset": ds_name, "method": "Caligo (balanced)",
                     "sample_hash": bu.canonical_sample_hash(syn50, order_independent=True)[:12], **r50})

cont_wf, _ = bu.infer_columns(DATASETS["Workforce"]["rows"])
for frac in (0.0, 0.10, 0.30, 1.00):
    syn_c = build_partial_copy(wf_tr, wf_indep_pop, frac, seed=bu.MASTER_SEED + int(frac * 1000))
    rc = bu.compute_repeated_equal_size_dcr(wf_tr, wf_ho, syn_c, cont_wf, n_subsamples=5, base_seed=bu.MASTER_SEED)
    dcr_rows.append({"experiment": "partial_copy_control", "dataset": "Workforce", "method": f"copy_{int(frac*100)}pct",
                     "sample_hash": bu.canonical_sample_hash(syn_c, order_independent=True)[:12], **rc})

dcr_df = pd.DataFrame(dcr_rows)
dcr_df.round(4).to_csv(RESULTS / "nb3_dcr_diagnostics.csv", index=False)
display(Markdown("**P0-D DCR diagnostics (full 70/30, repeated equal-size, 50/50 split, partial-copy controls, & held-out natural duplicates):**"))
display(dcr_df[["experiment", "dataset", "method", "full_ratio", "equal_size_mean", "equal_size_std", "zero_distance_train_rate", "exact_match_train_syn", "heldout_natural_dup_rate"]].round(4))
"""),
        md(r"""
## 5. Threat Model 2: Portable TOML Artifact Disclosure & Repeated-Sampling Audit (P0-E)

A TOML recipient can inspect bounds before generating a single record. Until a tested
release policy addresses the exact salary disclosure, share fidelity artifacts only
with trusted recipients. Compare serialized base and planted artifacts and same-seed
unpaired draws. Budgets are nested prefixes within each of two seeds.

The separate CPT experiment removes QA–Analyst before planting, so a missing pair
cannot be explained by a rare parent or child. A missing dependency is inapplicable.
The 50-row arm checks positive retention. A finite sample can miss a retained cell.
"""),
        code(r"""
from caligo.core.serialization import loads_model

tr_base, _ = bu.split_train_holdout(bu.make_workforce_dataset(6000, seed=bu.MASTER_SEED),
                                    0.30, bu.MASTER_SEED)
plant = dict(tr_base[0], id=999999, full_name="Zorblax Quuxington",
             email="zorblax.quux999@secret-corp.invalid", city="PlantedRareTown_X99",
             salary=9876543.21, age=99)
toml_rows = []
for prof in bu.PROFILES:
    for arm, rows in [("base", tr_base), ("planted", tr_base + [plant])]:
        fitted, _ = bu.fit_caligo(rows, prof, model_id="tm2_" + prof, seed=42)
        text = dumps_model(fitted, "toml")
        exported = loads_model(text)
        fields = exported.entities["records"].fields
        bounds = {col: fields[col].distribution.max for col in ("salary", "age")}
        for seed in (9001, 9002):
            sample, _ = bu.sample_caligo(exported, 100_000, seed=seed)
            for budget in (1000, 10_000, 100_000):
                prefix = sample[:budget]
                toml_rows.append(dict(
                    profile=prof, arm=arm, seed=seed, budget=budget,
                    pii_name_in_toml=plant["full_name"] in text,
                    pii_email_in_toml=plant["email"] in text, rare_city_in_toml=plant["city"] in text,
                    salary_max=bounds["salary"], age_max=bounds["age"],
                    salary_exact_bound=bounds["salary"] == plant["salary"],
                    age_exact_bound=bounds["age"] == plant["age"],
                    salary_exact_hits=sum(r["salary"] == plant["salary"] for r in prefix),
                    age_exact_hits=sum(r["age"] == plant["age"] for r in prefix),
                    salary_ge_500k=sum(r["salary"] >= 500_000 for r in prefix),
                    city_hits=sum(r["city"] == plant["city"] for r in prefix)))
            del sample, prefix
audit = pd.DataFrame(toml_rows)
audit.to_csv(RESULTS / "nb3_toml_audit.csv", index=False)
display(audit.query("budget == 100000"))
"""),
        code(r"""
def is_pair(r):
    return r["department"] == "QA" and r["role"] == "Analyst"

base = [r for r in tr_base if not is_pair(r)]
examples = [r for r in tr_base if r["department"] == "QA"][:50]
assert len(examples) == 50 and not any(map(is_pair, base))
joint = []
for prof in bu.PROFILES:
    k = PrivacyPolicy.from_profile(prof).min_category_count
    for count in sorted({0, 1, 3, k - 1, k, 50}):
        rows = base + [dict(r, id=900000+i, role="Analyst") for i, r in enumerate(examples[:count])]
        model, _ = bu.fit_caligo(rows, prof, model_id="joint_" + prof, seed=42)
        entity = loads_model(dumps_model(model, "toml")).entities["records"]
        parents = set(entity.fields["department"].distribution.categories)
        targets = set(entity.fields["role"].distribution.categories)
        assert "QA" in parents and "Analyst" in targets
        mapped = Counter((r["department"] if r["department"] in parents else "__OTHER__",
                          r["role"] if r["role"] in targets else "__OTHER__") for r in rows)
        assert mapped["QA", "Analyst"] == count
        dep = next((d for d in entity.dependencies if type(d).__name__ == "CPTDependency"
                    and list(d.parents) == ["department"] and d.target == "role"), None)
        probability = None if dep is None else dep.table.get("QA", {}).get("Analyst", 0)
        generated, _ = bu.sample_caligo(model, 10_000, seed=9001)
        hits = sum(map(is_pair, generated))
        joint.append(dict(profile=prof, k=k, mapped_count=count, applicable=dep is not None,
                          probability=probability, retained=None if dep is None else probability > 0,
                          draws=len(generated), generated_hits=hits, generated_rate=hits/len(generated)))
joint_df = pd.DataFrame(joint)
joint_df.to_csv(RESULTS / "nb3_joint_cells.csv", index=False)
display(joint_df)
"""),
        md(r"""
## 6. Exploratory same-fit CPT comparison (P0-F)

Reconstruct raw conditional counts on a copy of each fitted model. This proxy combines
suppression and perturbation effects. It cannot recover an earlier engine or isolate
numeric policies. Adult and Covtype reuse split 1. Simulated cohorts include fresh
draws. Both arms use the same fit and generation seed, but the changed model digest
selects a different PRNG stream. Generated rows are not paired; utility differences include
sampling variation. A reduction in exported rare cells alone cannot establish reduced
attack risk. We also report the dataset's classification
attack on each arm, with the same targets.
"""),
        code(r"""
def fit_cpt_proxy(train_rows, profile: str, seed: int):
    pol = PrivacyPolicy.from_profile(profile)
    m_mit = learn_portable_model({"records": train_rows}, model_id=f"mit_{profile}", policy=pol, seed=seed)
    m_raw = m_mit.model_copy(deep=True)
    for dep in m_raw.entities["records"].dependencies:
        if type(dep).__name__ == "CPTDependency":
            parent, target = dep.parents[0], dep.target
            allowed_p = set(m_raw.entities["records"].fields[parent].distribution.categories or [])
            allowed_t = set(m_raw.entities["records"].fields[target].distribution.categories or [])
            ap_s, at_s = {str(c) for c in allowed_p}, {str(c) for c in allowed_t}
            cond_counts = {}
            for r in train_rows:
                pv, tv = r.get(parent), r.get(target)
                if pv is None or tv is None:
                    continue
                pk = str(pv if pv in allowed_p else "__OTHER__")
                tk = str(tv if tv in allowed_t else "__OTHER__")
                if pk in ap_s and tk in at_s:
                    cond_counts.setdefault(pk, Counter())[tk] += 1
            dep.table = {pk: {tk: round(cnt / sum(ctr.values()), 4) for tk, cnt in ctr.items()} for pk, ctr in cond_counts.items() if sum(ctr.values()) > 0}
    m_raw.model_digest = m_raw.compute_digest()
    return m_raw, m_mit

wf_fresh = bu.strip_pii_and_ids(bu.make_workforce_dataset(6000, seed=bu.MASTER_SEED + 50000))
cr_fresh = bu.make_credit_dataset(5000, seed=bu.MASTER_SEED + 50001)

cohorts = [
    ("dev", "Workforce_dev", DATASETS["Workforce"]["splits"][0][1], DATASETS["Workforce"]["splits"][0][2], [("department", "role", "cat"), ("department", "work_mode", "cat"), ("seniority", "salary", "cont")]),
    ("dev", "Credit_dev", DATASETS["Credit"]["splits"][0][1], DATASETS["Credit"]["splits"][0][2], [("education", "employment", "cat"), ("employment", "income", "cont"), ("approved", "credit_score", "cont")]),
    ("fresh", "Workforce_fresh", *bu.split_train_holdout(wf_fresh, 0.30, bu.MASTER_SEED + 50000), [("department", "role", "cat"), ("department", "work_mode", "cat"), ("seniority", "salary", "cont")]),
    ("fresh", "Credit_fresh", *bu.split_train_holdout(cr_fresh, 0.30, bu.MASTER_SEED + 50001), [("education", "employment", "cat"), ("employment", "income", "cont"), ("approved", "credit_score", "cont")]),
    ("reused", "Adult_split1", DATASETS["Adult"]["splits"][1][1], DATASETS["Adult"]["splits"][1][2], [("education", "income", "cat"), ("marital_status", "income", "cat"), ("sex", "hours_per_week", "cont")]),
    ("reused", "Covtype_split1", DATASETS["Covtype"]["splits"][1][1], DATASETS["Covtype"]["splits"][1][2], [("wilderness_area", "cover_type", "cat"), ("cover_type", "Elevation", "cont"), ("wilderness_area", "Elevation", "cont")]),
]

mit_rows, proxy_jobs = [], []
for stage, cname, tr_c, ho_c, rels in cohorts:
    for prof in bu.PROFILES:
        m_raw, m_mit = fit_cpt_proxy(tr_c, prof, seed=42)
        s_raw, t_raw = bu.sample_caligo(m_raw, len(ho_c), seed=777)
        s_mit, t_mit = bu.sample_caligo(m_mit, len(ho_c), seed=777)
        ev_raw = bu.evaluate_tables(tr_c, ho_c, s_raw, rels)
        ev_mit = bu.evaluate_tables(tr_c, ho_c, s_mit, rels)

        pol = PrivacyPolicy.from_profile(prof)
        def count_rare_cpt_cells(model, train_rows):
            leaked = 0
            for dep in model.entities["records"].dependencies:
                if type(dep).__name__ == "CPTDependency":
                    p, t = dep.parents[0], dep.target
                    # Count on the learner's mapped keys: suppressed marginal categories are pooled into
                    # "__OTHER__", so raw-string lookups would mis-flag "__OTHER__" parent rows (count 0).
                    fields = model.entities["records"].fields
                    ap = set(fields[p].distribution.categories or [])
                    at = set(fields[t].distribution.categories or [])
                    ap_s, at_s = {str(c) for c in ap}, {str(c) for c in at}
                    ctr = Counter()
                    for r in train_rows:
                        pv, tv = r.get(p), r.get(t)
                        if pv is None or tv is None:
                            continue
                        pk = str(pv if pv in ap else "__OTHER__")
                        tk_ = str(tv if tv in at else "__OTHER__")
                        if pk in ap_s and tk_ in at_s:
                            ctr[(pk, tk_)] += 1
                    for pk, row in dep.table.items():
                        for tk in row:
                            if tk != "__OTHER__" and ctr.get((pk, tk), 0) < pol.min_category_count:
                                leaked += 1
            return leaked

        leaked_before = count_rare_cpt_cells(m_raw, tr_c)
        leaked_after = count_rare_cpt_cells(m_mit, tr_c)
        ds = DATASETS[cname.split("_")[0]]
        cls = next(a for a in make_dataset_attacks(ds) if a["kind"] == "inference" and not a["regression"])
        for arm, release in [("proxy", s_raw), ("fitted", s_mit)]:
            proxy_jobs.append(dict(ori=tr_c, syn=release, ctrl=ho_c, seed=42, attacks=[cls],
                                   meta=dict(cohort=cname, profile=prof, arm=arm)))
        mit_rows.append({
            "missing_proxy": ev_raw["cond_insufficient_support"],
            "missing_fitted": ev_mit["cond_insufficient_support"],
            "throughput_proxy_rows_s": len(ho_c) / max(t_raw, 1e-9),
            "stage": stage, "cohort": cname, "profile": prof,
            "rare_cpt_cells_before": leaked_before, "rare_cpt_cells_after": leaked_after,
            "ks_before": ev_raw["ks"], "ks_after": ev_mit["ks"], "ks_delta": ev_mit["ks"] - ev_raw["ks"],
            "tvd_before": ev_raw["tvd"], "tvd_after": ev_mit["tvd"], "tvd_delta": ev_mit["tvd"] - ev_raw["tvd"],
            "cond_before": ev_raw["cond_error"], "cond_after": ev_mit["cond_error"], "cond_delta": ev_mit["cond_error"] - ev_raw["cond_error"],
            "dcr_eq_before": ev_raw["dcr_equal_size_ratio"], "dcr_eq_after": ev_mit["dcr_equal_size_ratio"],
            "throughput_mit_rows_s": len(ho_c) / max(t_mit, 1e-9),
        })

proxy_attacks = pd.DataFrame(ab.run_anonymeter_batch(proxy_jobs)["rows"])
proxy_attacks.to_csv(RESULTS / "nb3_cpt_inference.csv", index=False)
mit_df = pd.DataFrame(mit_rows)
mit_df.round(4).to_csv(RESULTS / "nb3_mitigation_validation.csv", index=False)
display(Markdown("**P0-F Exploratory comparison (before = raw CPT proxy, after = fitted):**"))
display(mit_df[["stage", "cohort", "profile", "rare_cpt_cells_before", "rare_cpt_cells_after", "tvd_delta", "cond_delta", "dcr_eq_after"]].round(4))
"""),
    ]
