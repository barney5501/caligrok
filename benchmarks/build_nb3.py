"""Build 03_privacy_evaluation.ipynb — comprehensive Round 2 privacy evaluation (P0-A..P0-F)."""

from __future__ import annotations

import nbformat as nbf


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip("\n"))


def build_nb3() -> list:
    return [
        md(r"""
# Caligo — Comprehensive Privacy Evaluation & Threat-Model Audit (Round 2)

This notebook implements the Round 2 peer-review privacy protocol (**P0-A through P0-F**) using the
real **Anonymeter** library (Giomi et al., 2023; doi:10.56553/popets-2023-0055) executed in an
isolated Python 3.11 environment (.venv-anonymeter, exact version recorded in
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

Before evaluating synthesizers, we validate that each Anonymeter attacker detects known disclosure
on simulated Workforce data via **controlled partial copying** (0% independent fresh population draw,
10%, 30%, 100% copied training rows). We do **not** require an arbitrary bootstrap risk > 0.30;
instead, any attack whose 100%-copy positive control fails to separate from the 0%-copy negative
control (overlapping 95% CIs) is flagged **inconclusive_low_power**.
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

wf_attacks_ctrl = [
    {"kind": "singling_out_univariate", "n_attacks": ATTACK_BUDGET},
    {"kind": "singling_out_multivariate", "n_attacks": ATTACK_BUDGET, "n_cols": 3},
    {"kind": "linkability", "aux_cols": list(DATASETS["Workforce"]["link_views"][0]), "n_attacks": ATTACK_BUDGET, "n_neighbors": 1},
    {"kind": "linkability", "aux_cols": list(DATASETS["Workforce"]["link_views"][1]), "n_attacks": ATTACK_BUDGET, "n_neighbors": 5},
    {"kind": "inference", "aux_cols": DATASETS["Workforce"]["inferences"][0][0], "secret": DATASETS["Workforce"]["inferences"][0][1], "regression": True, "n_attacks": ATTACK_BUDGET},
    {"kind": "inference", "aux_cols": DATASETS["Workforce"]["inferences"][1][0], "secret": DATASETS["Workforce"]["inferences"][1][1], "regression": False, "n_attacks": ATTACK_BUDGET},
]

ctrl_jobs = []
for frac in (0.0, 0.10, 0.30, 1.00):
    syn_c = build_partial_copy(wf_tr, wf_indep_pop, frac, seed=bu.MASTER_SEED + int(frac * 1000))
    ctrl_jobs.append({
        "ori": wf_tr, "syn": syn_c, "ctrl": wf_ho, "seed": 42,
        "meta": {"dataset": "Workforce", "control_copy_frac": frac},
        "attacks": wf_attacks_ctrl,
    })

ctrl_res = ab.run_anonymeter_batch(ctrl_jobs)
ctrl_df = pd.DataFrame(ctrl_res["rows"])

sep_flags = {}
for (atk, tgt), grp in ctrl_df.groupby(["attack_type", "target"]):
    r0 = grp[grp["control_copy_frac"] == 0.0].iloc[0]
    r1 = grp[grp["control_copy_frac"] == 1.0].iloc[0]
    separated = (
        pd.notna(r0["risk_ci_hi"]) and pd.notna(r1["risk_ci_lo"])
        and float(r1["risk_ci_lo"]) > float(r0["risk_ci_hi"])
    )
    sep_flags[(atk, tgt)] = "validated" if separated else "inconclusive_low_power"

ctrl_df["sensitivity_status"] = [sep_flags[(r.attack_type, r.target)] for r in ctrl_df.itertuples()]
ctrl_df.round(4).to_csv(RESULTS / "nb3_anonymeter_controls.csv", index=False)
display(Markdown("**P0-C Attack sensitivity validation across 0%, 10%, 30%, 100% controlled copying (Workforce):**"))
display(ctrl_df[["control_copy_frac", "attack_type", "target", "effective_attacks", "main_hits", "main_rate", "control_rate", "risk", "risk_ci_lo", "risk_ci_hi", "sensitivity_status"]].round(4))
"""),
        md(r"""
## 3. Validated Anonymeter Evaluation Across Datasets, Profiles, and Baselines (P0-B, P0-C)

We run real Anonymeter (singling_out_univariate, singling_out_multivariate, two justified
linkability views at k=1 and k=5, and two justified inference targets per dataset) across:
- **All 4 datasets** (Workforce, Credit, Adult, Covtype),
- **All 3 Caligo profiles** (fidelity, balanced, privacy) across all 3 paired splits,
- **Comparable baselines** (Independent Sampling derived from the same balanced Caligo artifact,
  Bootstrap (rows), SDV GaussianCopula across all 3 splits; SDV CTGAN and SDV TVAE on Split 0 —
  split 1/2 neural baselines are omitted here solely for CPU runtime budget and noted explicitly;
  all 3 splits of CTGAN/TVAE are evaluated in NB2).
"""),
        code(r"""
def make_dataset_attacks(ds_cfg: dict, budget: int = 200) -> list[dict]:
    atks = [
        {"kind": "singling_out_univariate", "n_attacks": budget},
        {"kind": "singling_out_multivariate", "n_attacks": budget, "n_cols": 3},
    ]
    for idx, (va, vb) in enumerate(ds_cfg["link_views"]):
        atks.append({"kind": "linkability", "aux_cols": [va, vb], "n_attacks": budget, "n_neighbors": 1 if idx == 0 else 5})
    for aux, secret, reg in ds_cfg["inferences"]:
        atks.append({"kind": "inference", "aux_cols": aux, "secret": secret, "regression": reg, "n_attacks": budget})
    return atks

jobs = []
for ds_name, ds in DATASETS.items():
    atks = make_dataset_attacks(ds, budget=ATTACK_BUDGET)
    for sp_idx, (sp_seed, tr_k, ho_k) in enumerate(ds["splits"]):
        draw_seed = sp_seed + 101 + sp_idx
        fit_seed = sp_seed + 11
        m_bal = None
        for prof in bu.PROFILES:
            m_p, _ = bu.fit_caligo(tr_k, prof, model_id=f"nb3_{ds_name}_{prof}_s{sp_idx}")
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
        if sp_idx == 0:
            for label, kind in [("SDV CTGAN", "ctgan"), ("SDV TVAE", "tvae")]:
                sdv_m = bu.SDVBaseline(kind, seed=fit_seed, epochs=300)
                sdv_m.fit(tr_k)
                syn_s, _ = sdv_m.sample(len(ho_k), draw_seed)
                jobs.append({
                    "ori": tr_k, "syn": syn_s, "ctrl": ho_k, "seed": 42 + sp_idx,
                    "meta": {"dataset": ds_name, "method": label, "split": sp_idx},
                    "attacks": atks,
                })

print(f"Dispatching {len(jobs)} Anonymeter evaluation jobs ({len(jobs)*6} total attacks) to .venv-anonymeter...")
t0 = time.perf_counter()
atk_res = ab.run_anonymeter_batch(jobs)
print(f"Completed in {time.perf_counter() - t0:.1f}s using anonymeter=={atk_res['anonymeter_version']}")

atk_df = pd.DataFrame(atk_res["rows"])
atk_df.round(4).to_csv(RESULTS / "nb3_anonymeter_attacks.csv", index=False)

sum_df = (
    atk_df.groupby(["dataset", "method", "attack_type"], dropna=False)
    .agg(
        valid_splits=("risk", lambda s: int(s.notna().sum())),
        total_splits=("risk", "size"),
        mean_eff_attacks=("effective_attacks", "mean"),
        mean_risk=("risk", "mean"),
        max_risk_ci_hi=("risk_ci_hi", "max"),
    )
    .reset_index()
)
sum_df.round(4).to_csv(RESULTS / "nb3_anonymeter_summary.csv", index=False)

for ds_name in DATASETS:
    sub = sum_df[sum_df["dataset"] == ds_name].pivot_table(
        index="method", columns="attack_type", values="mean_risk"
    )
    display(Markdown(f"### {ds_name} — Mean Anonymeter Excess Risk (NaN = insufficient evidence)"))
    display(sub.round(4))
"""),
        md(r"""
## 4. DCR Calibration, Partial-Copy Controls, 50/50 Split, and Held-Out Natural Duplicates (P0-D)

We preserve the original full-reference DCR verdict (>= 0.90 threshold, with its 70/30 size
calibration caveat) alongside repeated matched-reference equal-size DCR (5 subsamples, seeds recorded),
a 50/50 split experiment (n_train == n_holdout), partial-copy controls (0%, 10%, 30%, 100%), and
held-out natural duplicate rates across all 4 datasets.
"""),
        code(r"""
dcr_rows = []
for ds_name, ds in DATASETS.items():
    cont_d, _ = bu.infer_columns(ds["rows"])
    sp_seed, tr0, ho0 = ds["splits"][0]
    m_b, _ = bu.fit_caligo(tr0, "balanced", model_id=f"dcr_{ds_name}")
    syn_b, _ = bu.sample_caligo(m_b, len(ho0), sp_seed + 101)
    syn_ind, _ = bu.sample_caligo(bu.independent_model(m_b), len(ho0), sp_seed + 101)
    syn_boot = bu.bootstrap_rows(tr0, len(ho0), sp_seed + 101)
    for label, s_rows in [("Caligo (balanced)", syn_b), ("Independent Sampling", syn_ind), ("Bootstrap (rows)", syn_boot)]:
        r = bu.compute_repeated_equal_size_dcr(tr0, ho0, s_rows, cont_d, n_subsamples=5, base_seed=bu.MASTER_SEED)
        dcr_rows.append({"experiment": "70_30_split0", "dataset": ds_name, "method": label, **r})

    tr50, ho50 = bu.split_train_holdout(ds["rows"], holdout_fraction=0.50, seed=bu.MASTER_SEED + 5050)
    m50, _ = bu.fit_caligo(tr50, "balanced", model_id=f"dcr50_{ds_name}")
    syn50, _ = bu.sample_caligo(m50, len(ho50), bu.MASTER_SEED + 5051)
    r50 = bu.compute_repeated_equal_size_dcr(tr50, ho50, syn50, cont_d, n_subsamples=1, base_seed=bu.MASTER_SEED)
    dcr_rows.append({"experiment": "50_50_split", "dataset": ds_name, "method": "Caligo (balanced)", **r50})

cont_wf, _ = bu.infer_columns(DATASETS["Workforce"]["rows"])
for frac in (0.0, 0.10, 0.30, 1.00):
    syn_c = build_partial_copy(wf_tr, wf_indep_pop, frac, seed=bu.MASTER_SEED + int(frac * 1000))
    rc = bu.compute_repeated_equal_size_dcr(wf_tr, wf_ho, syn_c, cont_wf, n_subsamples=5, base_seed=bu.MASTER_SEED)
    dcr_rows.append({"experiment": "partial_copy_control", "dataset": "Workforce", "method": f"copy_{int(frac*100)}pct", **rc})

dcr_df = pd.DataFrame(dcr_rows)
dcr_df.round(4).to_csv(RESULTS / "nb3_dcr_diagnostics.csv", index=False)
display(Markdown("**P0-D DCR diagnostics (full 70/30, repeated equal-size, 50/50 split, partial-copy controls, & held-out natural duplicates):**"))
display(dcr_df[["experiment", "dataset", "method", "full_ratio", "equal_size_mean", "equal_size_std", "zero_distance_train_rate", "exact_match_train_syn", "heldout_natural_dup_rate"]].round(4))
"""),
        md(r"""
## 5. Threat Model 2: Portable TOML Artifact Disclosure & Repeated-Sampling Audit (P0-E)

We plant distinctive fabricated identifiers, rare category labels, a rare joint CPT combination
(1x singleton and 3x rare cell), and an extreme numeric outlier into Workforce training data,
then compare matched models trained with vs. without the planted records across fidelity, balanced,
and privacy, including repeated-sampling recovery across 1k, 10k, and 100k generated rows.
"""),
        code(r"""
wf_raw = bu.make_workforce_dataset(6000, seed=bu.MASTER_SEED)
tr_raw, _ = bu.split_train_holdout(wf_raw, 0.30, bu.MASTER_SEED)
tr_base = [dict(r) for r in tr_raw]
tr_planted = [dict(r) for r in tr_raw]

p1 = dict(tr_base[0])
p1.update({
    "id": 999999,
    "full_name": "Zorblax Quuxington",
    "email": "zorblax.quux999@secret-corp.invalid",
    "city": "PlantedRareTown_X99",
    "department": "Operations",
    "role": "Developer",
    "salary": 9876543.21,
    "age": 99,
})
tr_planted.append(p1)

for j in range(3):
    pj = dict(tr_base[j + 1])
    pj.update({"id": 999910 + j, "department": "Finance", "role": "Developer"})
    tr_planted.append(pj)

toml_rows = []
for prof in bu.PROFILES:
    mb = learn_portable_model({"records": tr_base}, model_id=f"tm2_base_{prof}", policy=PrivacyPolicy.from_profile(prof), seed=42)
    mp = learn_portable_model({"records": tr_planted}, model_id=f"tm2_plant_{prof}", policy=PrivacyPolicy.from_profile(prof), seed=42)
    tp = dumps_model(mp, "toml")

    cpt_b = [d for d in mb.entities["records"].dependencies if type(d).__name__ == "CPTDependency" and d.target == "role"]
    cpt_p = [d for d in mp.entities["records"].dependencies if type(d).__name__ == "CPTDependency" and d.target == "role"]
    ops_dev_in_cpt = bool(cpt_p and "Developer" in cpt_p[0].table.get("Operations", {}) and "Developer" not in (cpt_b[0].table.get("Operations", {}) if cpt_b else {}))
    fin_dev_in_cpt = bool(cpt_p and "Developer" in cpt_p[0].table.get("Finance", {}) and "Developer" not in (cpt_b[0].table.get("Finance", {}) if cpt_b else {}))

    sal_max_b = float(mb.entities["records"].fields["salary"].distribution.max)
    sal_max_p = float(mp.entities["records"].fields["salary"].distribution.max)

    rec_rates = {}
    for budget in (1_000, 10_000, 100_000):
        syn_rep, _ = bu.sample_caligo(mp, budget, seed=9001)
        rec_rates[f"rep_{budget}_extreme_sal_hits"] = sum(1 for r in syn_rep if float(r["salary"]) >= 500_000.0)
        rec_rates[f"rep_{budget}_rare_city_hits"] = sum(1 for r in syn_rep if r["city"] == "PlantedRareTown_X99")
        rec_rates[f"rep_{budget}_fin_dev_hits"] = sum(1 for r in syn_rep if r["department"] == "Finance" and r["role"] == "Developer")

    toml_rows.append({
        "profile": prof,
        "pii_name_in_toml": "Zorblax" in tp,
        "pii_email_in_toml": "zorblax" in tp.lower(),
        "rare_city_in_toml": "PlantedRareTown_X99" in tp,
        "extreme_sal_verbatim_in_toml": "9876543" in tp,
        "sal_max_base": round(sal_max_b, 2),
        "sal_max_planted": round(sal_max_p, 2),
        "sal_max_delta": round(sal_max_p - sal_max_b, 2),
        "cpt_singleton_ops_dev_leaked": ops_dev_in_cpt,
        "cpt_3row_fin_dev_leaked": fin_dev_in_cpt,
        **rec_rates,
    })

toml_audit_df = pd.DataFrame(toml_rows)
toml_audit_df.to_csv(RESULTS / "nb3_toml_audit.csv", index=False)
display(Markdown("**P0-E Threat Model 2 Portable TOML disclosure & repeated-sampling recovery audit:**"))
display(toml_audit_df)
"""),
        md(r"""
## 6. Targeted Engine Privacy Mitigation Validation (P0-F)

Paired validation of CPT rare-cell suppression + Laplace perturbation (sanitize_cpt_row) and
consistent conditional numeric subgroup threshold max(8, min_category_count) on development data
(Workforce & Credit) and fresh confirmation data (fresh Workforce & Credit seeds + Adult & Covtype).
"""),
        code(r"""
def fit_unmitigated_cpt_baseline(train_rows, profile: str, seed: int):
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
    ("confirm", "Workforce_fresh", *bu.split_train_holdout(wf_fresh, 0.30, bu.MASTER_SEED + 50000), [("department", "role", "cat"), ("department", "work_mode", "cat"), ("seniority", "salary", "cont")]),
    ("confirm", "Credit_fresh", *bu.split_train_holdout(cr_fresh, 0.30, bu.MASTER_SEED + 50001), [("education", "employment", "cat"), ("employment", "income", "cont"), ("approved", "credit_score", "cont")]),
    ("confirm", "Adult_confirm", DATASETS["Adult"]["splits"][1][1], DATASETS["Adult"]["splits"][1][2], [("education", "income", "cat"), ("marital_status", "income", "cat"), ("sex", "hours_per_week", "cont")]),
    ("confirm", "Covtype_confirm", DATASETS["Covtype"]["splits"][1][1], DATASETS["Covtype"]["splits"][1][2], [("wilderness_area", "cover_type", "cat"), ("cover_type", "Elevation", "cont"), ("wilderness_area", "Elevation", "cont")]),
]

mit_rows = []
for stage, cname, tr_c, ho_c, rels in cohorts:
    for prof in bu.PROFILES:
        m_raw, m_mit = fit_unmitigated_cpt_baseline(tr_c, prof, seed=42)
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
        mit_rows.append({
            "stage": stage, "cohort": cname, "profile": prof,
            "rare_cpt_cells_before": leaked_before, "rare_cpt_cells_after": leaked_after,
            "ks_before": ev_raw["ks"], "ks_after": ev_mit["ks"], "ks_delta": ev_mit["ks"] - ev_raw["ks"],
            "tvd_before": ev_raw["tvd"], "tvd_after": ev_mit["tvd"], "tvd_delta": ev_mit["tvd"] - ev_raw["tvd"],
            "cond_before": ev_raw["cond_error"], "cond_after": ev_mit["cond_error"], "cond_delta": ev_mit["cond_error"] - ev_raw["cond_error"],
            "dcr_eq_before": ev_raw["dcr_equal_size_ratio"], "dcr_eq_after": ev_mit["dcr_equal_size_ratio"],
            "throughput_mit_rows_s": len(ho_c) / max(t_mit, 1e-9),
        })

mit_df = pd.DataFrame(mit_rows)
mit_df.round(4).to_csv(RESULTS / "nb3_mitigation_validation.csv", index=False)
display(Markdown("**P0-F Paired mitigation validation (development + fresh confirmation cohorts):**"))
display(mit_df[["stage", "cohort", "profile", "rare_cpt_cells_before", "rare_cpt_cells_after", "tvd_delta", "cond_delta", "dcr_eq_after"]].round(4))
"""),
    ]
