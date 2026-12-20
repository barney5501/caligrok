"""Build the (unexecuted) peer-review-revised benchmark notebooks from cell definitions.

Usage: .venv/bin/python benchmarks/build_notebooks.py
Then execute with nbconvert (see benchmarks/README.md).
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip("\n"))


def write_notebook(path: Path, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nbf.write(nb, path)
    print("wrote", path)


SETUP_IMPORTS = r'''
import sys, time, warnings, platform, subprocess, tracemalloc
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
from caligo.core.schema import GenerationPolicy, PrivacyPolicy
from caligo.generator.engine import generate_dataset, generate_record

bu.set_style()
pd.set_option("display.precision", 4)
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

import numpy, scipy, matplotlib
print(f"Python {platform.python_version()} | numpy {numpy.__version__} | scipy {scipy.__version__} | "
      f"matplotlib {matplotlib.__version__} | master seed {bu.MASTER_SEED}")
'''

NB1 = [
md(r'''
# Caligo Benchmark 1 — Statistical Fidelity, Privacy Trade-off, Determinism and Scalability

**Caligo — offline-first, deterministic, privacy-aware synthetic data generation**
*Information Systems Engineering final project, Ben-Gurion University of the Negev*

This notebook evaluates the Caligo engine against the evaluation plan of the detailed
specification (*מסמך איפיון 10.12*) on a controlled reference dataset (*Workforce*), covering:

1. **Marginal & multivariate fidelity** (KS, TVD, Correlation Matrix Error, reference-fixed Conditional Distribution Error with explicit missing-support flags, and fixed 2% / [2nd, 98th] Coverage).
2. **Paired multi-split dependency ablation** (5 paired train/holdout splits, reporting per-group counts and skipped mass).
3. **Privacy–utility trade-off** across the bundled profiles (`fidelity`, `balanced`, `privacy`), separating **output privacy** (full-reference + equal-size calibrated DCR, legacy singling-out counts/controls with Wilson 95% CIs, and known positive/negative controls) from **portable-model TOML artifact disclosure** (direct checks for source names and emails).
4. **Determinism & stateless record-by-ID generation** (all 2,000 IDs in random order across a fresh Python process, plus canonical-byte equivalence).
5. **Scalability & peak memory** from $10^3$ to $10^5$ rows, with explicit raw-CSV vs. parameter-artifact size ratios.
6. **Relational integrity and the small lookup-table effect** (6-row `departments` table).

The companion notebook `02_baseline_comparison.ipynb` runs controlled comparisons across **four**
datasets (Workforce, Credit, and frozen public UCI **Adult** and **Covtype**) against Independent
Sampling, row bootstrap, and SDV GaussianCopula / CTGAN / TVAE.
'''),
md("## 1. Setup"),
code(SETUP_IMPORTS),
md(r'''
## 2. Reference dataset, protocol, and metric definitions

The *Workforce* reference table (6,000 rows) is generated offline from a known ground-truth process
combining categorical affinities (`department -> role`, `department -> work_mode`), a conditional
log-normal distribution (`seniority -> salary`), a 4D Gaussian copula (`age`, `experience_years`,
`salary`, `performance_score`), an independent Exponential column (`commute_km`), rare `city`
categories (< 2.5%), extreme `salary` outliers, and direct PII (`full_name`, `email`).

* **Protocol:** 70% training / 30% unseen holdout split. Fidelity is measured against the **holdout**;
  privacy checks compare synthetic records against **training** records using the holdout as the control.
* **Reference-fixed conditional error (P0.2):** eligible parent groups are fixed from the reference
  ($n_{\text{ref}} \ge 5$). Any eligible group with $n_{\text{syn}} < 5$ is flagged as
  `insufficient_support` (cannot silently pass).
* **Full-reference & equal-size DCR (P0.1):** DCR is computed against the full training and holdout
  sets (no 500-row truncation), with exact Euclidean `cdist` so full-reference copies yield `0.0`
  and zero denominators are returned as `None`. Because a 70/30 split gives a larger training pool
  than holdout pool, we also report `dcr_equal_size_ratio` on equal-sized subsamples ($n = n_{\text{holdout}}$).
'''),
code(r'''
N_ROWS = 6000
source = bu.make_workforce_dataset(N_ROWS, seed=bu.MASTER_SEED)
train, holdout = bu.split_train_holdout(source, holdout_fraction=0.30, seed=bu.MASTER_SEED)
CONT, CAT = bu.infer_columns(train)
RELATIONS = [("department", "role", "cat"), ("department", "work_mode", "cat"), ("seniority", "salary", "cont")]

model, fit_s = bu.fit_caligo(train, profile="balanced", model_id="workforce_bench", seed=bu.MASTER_SEED)
syn, gen_s = bu.sample_caligo(model, n=len(holdout), seed=42)
print(f"Workforce full workflow (with PII masking): fit {fit_s*1000:.0f} ms | gen {len(syn)} rows in {gen_s*1000:.0f} ms "
      f"({len(syn)/gen_s:,.0f} rows/s) | TOML {bu.artifact_bytes(model)/1024:.1f} KiB")

# Verify P0.1 DCR calibration on known positive (Bootstrap) and negative (independent ground-truth draw) controls
from caligo.privacy.checks import compute_dcr_ratio
indep_gt = bu.make_workforce_dataset(len(holdout), seed=bu.MASTER_SEED + 999)
boot_syn = bu.bootstrap_rows(train, len(holdout), seed=42)
dcr_cal = pd.DataFrame([
    {"control": "Bootstrap (positive: exact copies)", **compute_dcr_ratio(train, boot_syn, holdout_records=holdout, numeric_cols=CONT)},
    {"control": "Independent ground-truth draw (negative)", **compute_dcr_ratio(train, indep_gt, holdout_records=holdout, numeric_cols=CONT)},
    {"control": "Caligo (balanced)", **compute_dcr_ratio(train, syn, holdout_records=holdout, numeric_cols=CONT)},
])[["control", "n_train_ref", "n_holdout_ref", "median_dcr_train", "median_dcr_ref", "ratio", "equal_size_ratio", "zero_distance_train_rate"]]
display(dcr_cal.round(4))
dcr_cal.round(4).to_csv(RESULTS / "nb1_dcr_calibration.csv", index=False)
'''),
md(r'''
*Notice the 70/30 size effect directly visible above:* even an **independent draw from the true
ground-truth distribution** has full-reference DCR ratio slightly below 1.0 because `n_train_ref=4200`
is 2.33× larger than `n_holdout_ref=1800`, whereas its `equal_size_ratio` (1,800 vs. 1,800) is
centered at ≈ 1.0. Meanwhile, Bootstrap yields exact `median_dcr_train = 0.0`, `ratio = 0.0`, and
`zero_distance_train_rate = 1.0`.
'''),
md("## 3. Statistical fidelity and paired 5-split dependency ablation"),
code(r'''
df_hold, df_syn = pd.DataFrame(holdout), pd.DataFrame(syn)
ks = bu.ks_per_column(holdout, syn, CONT)
tv = bu.tvd_per_column(holdout, syn, CAT)

fig, axes = plt.subplots(2, len(CONT), figsize=(3.4 * len(CONT), 6.0))
for j, col in enumerate(CONT):
    a, b = df_hold[col].astype(float), df_syn[col].astype(float)
    bins = np.histogram_bin_edges(np.concatenate([a, b]), bins=35)
    axes[0, j].hist(a, bins=bins, density=True, alpha=0.55, color=bu.color("source"), label="holdout")
    axes[0, j].hist(b, bins=bins, density=True, alpha=0.55, color=bu.color("caligo"), label="Caligo")
    axes[0, j].set_title(f"{col}\nKS = {ks[col]:.3f}")
    xs_a, xs_b = np.sort(a), np.sort(b)
    axes[1, j].step(xs_a, np.arange(1, len(a) + 1) / len(a), color=bu.color("source"), lw=1.6)
    axes[1, j].step(xs_b, np.arange(1, len(b) + 1) / len(b), color=bu.color("caligo"), lw=1.6, ls="--")
    axes[1, j].set_title("empirical CDF")
    if np.ptp(a) / max(np.median(a), 1e-9) > 3 and a.min() >= 0:
        axes[0, j].set_xscale("symlog"); axes[1, j].set_xscale("symlog")
axes[0, 0].legend(loc="upper right")
fig.suptitle("Continuous marginals: holdout vs. Caligo synthetic (balanced profile)", fontweight="bold")
fig.tight_layout()
plt.show()

rc, sc = bu.correlation_matrices(holdout, syn, CONT)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
for ax, mat, title, cmap, lim in [
    (axes[0], rc, "Holdout correlation", "coolwarm", 1),
    (axes[1], sc, "Caligo synthetic correlation", "coolwarm", 1),
    (axes[2], sc - rc, "Difference (synthetic − holdout)", "PuOr", 0.2),
]:
    im = ax.imshow(mat, cmap=cmap, vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(CONT)), CONT, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(CONT)), CONT, fontsize=8)
    ax.grid(False)
    for i in range(len(CONT)):
        for j in range(len(CONT)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
iu = np.triu_indices(len(CONT), 1)
fig.suptitle(f"Gaussian Copula dependence — correlation error = {np.mean(np.abs(sc[iu] - rc[iu])):.3f} (threshold ≤ 0.10)", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
code(r'''
# Paired 5-split dependency ablation (Caligo vs Independent on identical train/holdout splits)
splits = bu.make_paired_splits(source, n_splits=5, holdout_fraction=0.30, base_seed=bu.MASTER_SEED)
abl_rows = []
group_rows = []
for k, (sp_seed, tr_k, ho_k) in enumerate(splits):
    m_k, _ = bu.fit_caligo(tr_k, profile="balanced", model_id=f"wf_s{k}", seed=sp_seed + 11)
    mi_k = bu.independent_model(m_k)
    s_cal, _ = bu.sample_caligo(m_k, len(ho_k), seed=100 + k)
    s_ind, _ = bu.sample_caligo(mi_k, len(ho_k), seed=100 + k)
    for label, syn_k in [("Caligo (with dependencies)", s_cal), ("Independent marginals", s_ind)]:
        ev = bu.evaluate_tables(tr_k, ho_k, syn_k, RELATIONS)
        abl_rows.append({"split": k, "method": label, **ev})
        if k == 0 and label == "Caligo (with dependencies)":
            det = bu.conditional_errors_detailed(ho_k, syn_k, RELATIONS)
            for rel_name, info in det.items():
                for grp, ginfo in info["per_group"].items():
                    group_rows.append({"relation": rel_name, "group": grp, **ginfo, "skipped_ref_mass": info["skipped_ref_mass"]})

abl_df = pd.DataFrame(abl_rows)
abl_summary = abl_df.groupby("method")[["ks", "tvd", "corr_error", "cond_error", "coverage", "cond_skipped_mass"]].agg(["mean", "std"])
display(abl_summary.round(4))
abl_df.round(4).to_csv(RESULTS / "nb1_ablation_5splits.csv", index=False)

grp_df = pd.DataFrame(group_rows)
display(Markdown("**Per-group conditional counts and errors (Split 0, Caligo balanced — 0 skipped groups):**"))
display(grp_df.round(4))

fig, ax = plt.subplots(figsize=(8.0, 3.8))
metrics = ["ks", "tvd", "corr_error", "cond_error", "coverage"]
x = np.arange(len(metrics))
for idx, (label, col) in enumerate([("Caligo (with dependencies)", bu.color("caligo")), ("Independent marginals", bu.color("Independent Sampling"))]):
    means = [abl_summary.loc[label, (m, "mean")] for m in metrics]
    stds = [abl_summary.loc[label, (m, "std")] for m in metrics]
    ax.bar(x + (idx - 0.5) * 0.36, means, 0.36, yerr=stds, capsize=3, color=col, label=label)
for xi, thr in zip([0, 1, 2, 3, 4], [0.10, 0.10, 0.10, 0.15, 0.95]):
    ax.plot([xi - 0.42, xi + 0.42], [thr, thr], color="black", ls=":", lw=1.2)
ax.set_xticks(x, [bu.METRIC_LABELS[m] for m in metrics], rotation=12)
ax.set_ylabel("metric value (mean ± SD, 5 paired splits)")
ax.set_title("Paired 5-split dependency ablation (dotted lines = PDF thresholds)")
ax.legend()
fig.tight_layout()
plt.show()
'''),
md(r'''
## 4. Privacy–utility trade-off, output attacks, and portable-model TOML audit (P1.2)

We explicitly distinguish two layers of privacy:
1. **Output privacy** (what an attacker can learn from generated records): Exact Match Rate,
   full-reference & equal-size DCR, outlier/rare-combination leakage, and a legacy
   singling-out diagnostic with holdout controls. For inference, linkability and calibrated
   singling out, see Notebook 03, which uses a separate Anonymeter environment.
2. **Portable-model artifact disclosure** (what is stored inside `.caligo.toml`): direct string checks
   confirming zero source `full_name` and zero source `email` values appear in the exported TOML.

*Note on bundled profile mechanisms:* each profile (`fidelity`, `balanced`, `privacy`) changes
rare-category suppression, quantile clipping, boundary shift, and Laplace noise together; results
reflect the bundled profile rather than a single isolated mechanism. The fixed evaluation coverage
rules (≥ 2% categories, [2nd, 98th] percentile range) are held constant across all profiles.
'''),
code(r'''
SEEDS = [11, 22, 33, 44, 55]
prof_rows, toml_audits, attack_rows, outlier_detail_rows = [], [], [], []
for prof in bu.PROFILES:
    mp, _ = bu.fit_caligo(train, profile=prof, model_id=f"workforce_{prof}", seed=bu.MASTER_SEED)
    toml_audits.append({"profile": prof, **bu.check_toml_disclosure(mp, train)})
    per_seed = []
    for sd in SEEDS:
        sp, _ = bu.sample_caligo(mp, n=len(holdout), seed=sd)
        ev = bu.evaluate_tables(train, holdout, sp, RELATIONS)
        per_seed.append(ev)
        atk = bu.evaluate_privacy_attacks(train, holdout, sp, CAT)
        lo_w, hi_w = atk["singling_out"]["p_train_ci95"]
        attack_rows.append({
            "source": f"Caligo ({prof})",
            "seed": sd,
            "so_attacks": atk["singling_out"]["n_attacks"],
            "so_train_hits": atk["singling_out"]["train_hits"],
            "so_hold_hits": atk["singling_out"]["holdout_hits"],
            "so_p_train": atk["singling_out"]["p_train"],
            "so_p_train_wilson_lo": lo_w,
            "so_p_train_wilson_hi": hi_w,
            "so_p_hold": atk["singling_out"]["p_holdout"],
            "so_excess_risk": atk["singling_out"]["risk"],
            "so_insufficient_evidence": atk["singling_out"]["n_attacks"] == 0,
        })
        lk = bu.compute_outlier_leakage(train, sp, CONT, CAT)
        outlier_detail_rows.append({"notebook": "NB1", "split": 0, "profile": prof, "seed": sd, **lk})
    df_ps = pd.DataFrame(per_seed)
    mean = df_ps.mean(numeric_only=True).to_dict()
    std = df_ps.std(numeric_only=True).to_dict()
    valid_so = int(df_ps["singling_out"].notna().sum())
    prof_rows.append({
        "profile": prof,
        "valid_singling_out_draws": valid_so,
        **mean,
        **{f"{k}_std": v for k, v in std.items()},
    })

for cname, cdata in [("Bootstrap (positive control)", boot_syn), ("Independent GT draw (negative control)", indep_gt)]:
    atk = bu.evaluate_privacy_attacks(train, holdout, cdata, CAT)
    lo_w, hi_w = atk["singling_out"]["p_train_ci95"]
    attack_rows.append({
        "source": cname,
        "seed": 11,
        "so_attacks": atk["singling_out"]["n_attacks"],
        "so_train_hits": atk["singling_out"]["train_hits"],
        "so_hold_hits": atk["singling_out"]["holdout_hits"],
        "so_p_train": atk["singling_out"]["p_train"],
        "so_p_train_wilson_lo": lo_w,
        "so_p_train_wilson_hi": hi_w,
        "so_p_hold": atk["singling_out"]["p_holdout"],
        "so_excess_risk": atk["singling_out"]["risk"],
        "so_insufficient_evidence": atk["singling_out"]["n_attacks"] == 0,
    })
pd.DataFrame(outlier_detail_rows).to_csv(RESULTS / "nb1_outlier_leakage_detail.csv", index=False)

prof_df = pd.DataFrame(prof_rows)
display(Markdown("**Privacy profiles (mean over 5 seeds):**"))
display(bu.threshold_table(prof_df, "profile"))
prof_df.round(4).to_csv(RESULTS / "nb1_privacy_profiles.csv", index=False)

display(Markdown("**Portable-model TOML artifact disclosure audit (direct source name & email check):**"))
toml_df = pd.DataFrame(toml_audits)
display(toml_df)
assert toml_df["clean"].all()

display(Markdown("**Empirical attack counts & control rates (legacy singling out only, see NB3 for inference):**"))
atk_df = pd.DataFrame(attack_rows)
display(atk_df.round(4))
atk_df.round(4).to_csv(RESULTS / "nb1_privacy_attacks.csv", index=False)
'''),
code(r'''
# Raw-metric privacy-profile comparison with ± SD error bars (no composite score)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
fid = ["ks", "tvd", "corr_error", "cond_error"]
x = np.arange(len(fid))
for i, prof in enumerate(bu.PROFILES):
    r = prof_df.set_index("profile").loc[prof]
    axes[0].bar(x + (i - 1) * 0.27, [r[m] for m in fid], 0.27, yerr=[r[f"{m}_std"] for m in fid],
                color=bu.color(prof), label=prof, capsize=2)
axes[0].axhline(0.10, color="black", ls=":", lw=1)
axes[0].set_xticks(x, [bu.METRIC_LABELS[m] for m in fid], rotation=15)
axes[0].set_title("(a) Fidelity errors (lower is better)")
axes[0].legend()

pm = ["coverage", "outlier_leakage"]
x2 = np.arange(len(pm))
for i, prof in enumerate(bu.PROFILES):
    r = prof_df.set_index("profile").loc[prof]
    axes[1].bar(x2 + (i - 1) * 0.27, [r[m] for m in pm], 0.27, yerr=[r[f"{m}_std"] for m in pm],
                color=bu.color(prof), label=prof, capsize=2)
axes[1].axhline(0.95, color="black", ls=":", lw=1)
axes[1].set_xticks(x2, ["Coverage (≥ 0.95)", "Outlier leakage (= 0)"])
axes[1].set_title("(b) Coverage vs. leakage")

dm = ["dcr_ratio", "dcr_equal_size_ratio"]
x3 = np.arange(len(dm))
for i, prof in enumerate(bu.PROFILES):
    r = prof_df.set_index("profile").loc[prof]
    axes[2].bar(x3 + (i - 1) * 0.27, [r[m] for m in dm], 0.27, yerr=[r[f"{m}_std"] for m in dm],
                color=bu.color(prof), label=prof, capsize=2)
axes[2].axhline(0.90, color="black", ls=":", lw=1)
axes[2].set_xticks(x3, ["DCR (full 70/30)", "DCR (equal-size)"])
axes[2].set_title("(c) DCR ratio: full vs. equal-size")
fig.suptitle("Privacy profiles: raw fidelity & privacy metrics (mean ± SD, 5 seeds)", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md("## 5. Determinism, canonical bytes, and cross-process random-order 2,000-ID verification (P2)"),
code(r'''
from caligo.core.serialization import dumps_model, loads_model
from caligo.core.semantic import email_from_full_name

N_DET = 2000
run_a = generate_dataset(model, GenerationPolicy(seed=7, counts={"records": N_DET}))["data"]["records"]
run_b = generate_dataset(model, GenerationPolicy(seed=7, counts={"records": N_DET}))["data"]["records"]
run_c = generate_dataset(model, GenerationPolicy(seed=8, counts={"records": N_DET}))["data"]["records"]
toml_str = dumps_model(model, "toml")
reloaded = loads_model(toml_str)
run_d = generate_dataset(reloaded, GenerationPolicy(seed=7, counts={"records": N_DET}))["data"]["records"]

# Verify all 2,000 IDs in shuffled order inside a fresh subprocess
tmp_toml = RESULTS / "_det_check.caligo.toml"
tmp_toml.write_text(toml_str)
sub_code = (
    "import json, hashlib, numpy as np; from pathlib import Path; "
    "from caligo.core.serialization import loads_model; "
    "from caligo.generator.engine import generate_record; "
    f"m = loads_model(Path({str(tmp_toml)!r}).read_text()); "
    f"order = np.random.default_rng(99).permutation(range(1, {N_DET + 1})).tolist(); "
    "recs = {i: generate_record(m, 'records', i, seed=7, parent_counts={'records': " + str(N_DET) + "}) for i in order}; "
    "ordered = [recs[i] for i in range(1, " + str(N_DET + 1) + ")]; "
    "payload = '\\n'.join(json.dumps(r, sort_keys=True, default=str) for r in ordered).encode('utf-8'); "
    "print(hashlib.sha256(payload).hexdigest())"
)
sub_hash = subprocess.check_output([sys.executable, "-c", sub_code], text=True).strip()
tmp_toml.unlink(missing_ok=True)
batch_hash = bu.canonical_sample_hash(run_a, order_independent=False)

det = pd.DataFrame([
    {"check": "same model, seed, config → identical canonical bytes", "result": batch_hash == bu.canonical_sample_hash(run_b)},
    {"check": "different seed → different canonical bytes", "result": batch_hash != bu.canonical_sample_hash(run_c)},
    {"check": "reloaded from .caligo.toml → identical digest & bytes",
     "result": batch_hash == bu.canonical_sample_hash(run_d) and reloaded.model_digest == model.model_digest},
    {"check": "all 2,000 IDs shuffled in separate Python process == batch bytes", "result": sub_hash == batch_hash},
    {"check": "TOML artifact contains 0 source full_names and 0 source emails", "result": bu.check_toml_disclosure(model, train)["clean"]},
    {"check": "generated email matches email_from_full_name(full_name, id)",
     "result": all(r["email"] == email_from_full_name(r["full_name"], r["id"]) for r in run_a)},
])
det["status"] = np.where(det["result"], "PASS", "FAIL")
display(det)
assert det["result"].all()
'''),
md("## 6. Scalability, peak memory, and raw-CSV vs. parameter-artifact ratio (P2)"),
code(r'''
import gc, psutil
proc = psutil.Process()

sizes = [1_000, 5_000, 10_000, 50_000, 100_000]
scale_rows = []
for n in sizes:
    data_n = bu.make_workforce_dataset(n, seed=bu.MASTER_SEED + n)
    m_n, t_fit = bu.fit_caligo(data_n, "balanced", model_id=f"scale_{n}", seed=bu.MASTER_SEED)
    _, t_gen = bu.sample_caligo(m_n, n, seed=1)

    # Full-size memory measurements at exact row count n (P2-A: no 10k cap!)
    gc.collect()
    tracemalloc.start()
    m_mem, _ = bu.fit_caligo(data_n, "balanced", model_id=f"mem_{n}", seed=bu.MASTER_SEED)
    _, peak_fit_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_fit = proc.memory_info().rss

    gc.collect()
    tracemalloc.start()
    _syn_mem = bu.sample_caligo(m_mem, n, seed=1)
    _, peak_gen_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_gen = proc.memory_info().rss
    del _syn_mem

    art_kib = bu.artifact_bytes(m_n) / 1024
    csv_kib = bu.csv_bytes(data_n) / 1024
    scale_rows.append({
        "rows": n,
        "memory_probe_rows": n,
        "fit_time_s": t_fit,
        "gen_time_s": t_gen,
        "throughput_rows_per_s": n / t_gen,
        "peak_fit_py_tracemalloc_mib": peak_fit_py / (1024 * 1024),
        "peak_gen_py_tracemalloc_mib": peak_gen_py / (1024 * 1024),
        "rss_after_fit_mib": rss_after_fit / (1024 * 1024),
        "rss_after_gen_mib": rss_after_gen / (1024 * 1024),
        "toml_artifact_kib": art_kib,
        "raw_csv_kib": csv_kib,
        "raw_csv_over_toml_ratio": csv_kib / art_kib,
    })
scale = pd.DataFrame(scale_rows)
display(scale.round(3))
scale.round(4).to_csv(RESULTS / "nb1_scalability.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
axes[0].plot(scale["rows"], scale["fit_time_s"], "o-", color=bu.color("caligo"))
axes[0].set_xscale("log"); axes[0].set_xlabel("training rows"); axes[0].set_ylabel("fit time (s)")
axes[0].set_title("(a) Fit time vs. dataset size")
axes[1].plot(scale["rows"], scale["throughput_rows_per_s"], "s-", color=bu.color("balanced"))
axes[1].set_xscale("log"); axes[1].set_xlabel("generated rows"); axes[1].set_ylabel("rows / second")
axes[1].set_ylim(bottom=0); axes[1].set_title("(b) Generation throughput")
axes[2].plot(scale["rows"], scale["raw_csv_kib"], "o-", color=bu.color("source"), label="raw CSV")
axes[2].plot(scale["rows"], scale["toml_artifact_kib"], "o-", color=bu.color("caligo"), label="TOML parameter artifact")
axes[2].set_xscale("log"); axes[2].set_yscale("log")
axes[2].set_xlabel("rows"); axes[2].set_ylabel("size (KiB, log)")
axes[2].set_title("(c) Raw CSV vs. parameter artifact size")
axes[2].legend()
fig.suptitle("Scalability and portability of Caligo (note: TOML stores parameters, not lossless raw data)", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md("## 7. Relational integrity and the small lookup-table effect"),
code(r'''
from caligo.examples.demo_data import build_demo_source_dataset
from caligo.analyzer.learner import learn_portable_model
from caligo.evaluation.evaluator import evaluate_model_and_data

demo_src = build_demo_source_dataset(2000, seed=9)
demo_model = learn_portable_model(demo_src, model_id="demo_relational", seed=bu.MASTER_SEED)
demo_out = generate_dataset(demo_model, GenerationPolicy(seed=42))["data"]
demo_rep = evaluate_model_and_data(demo_model, synthetic_data=demo_out, source_data=demo_src, seed=42)
display(pd.DataFrame(demo_rep["cards"]).query("category == 'correctness'")[["metric", "value", "threshold", "status"]])

names = pd.DataFrame({
    "source": pd.Series([r["name"] for r in demo_src["departments"]]).value_counts(),
    "synthetic": pd.Series([r["name"] for r in demo_out["departments"]]).value_counts(),
}).fillna(0)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
names.plot.bar(ax=axes[0], color=[bu.color("source"), bu.color("caligo")], rot=30)
axes[0].set_title("departments.name — 6-row lookup table\n(resampled from marginal → duplicates / omissions)")
emp, emp_s = pd.DataFrame(demo_src["employees"]), pd.DataFrame(demo_out["employees"])
bins = np.histogram_bin_edges(emp["salary"], bins=30)
axes[1].hist(emp["salary"], bins=bins, density=True, alpha=0.55, color=bu.color("source"), label="source")
axes[1].hist(emp_s["salary"], bins=bins, density=True, alpha=0.55, color=bu.color("caligo"), label="synthetic")
axes[1].set_title("employees.salary — 2,000-row fact table")
axes[1].legend()
fig.tight_layout()
plt.show()
'''),
md(r'''
## 8. Limitations & scope

* Workforce is a simulated table designed to exercise all three relationship types; Notebook 02 extends the evaluation to Credit plus two frozen public datasets from the 10.12 specification (**UCI Adult** and **UCI Covtype**).
* Privacy metrics are empirical disclosure indicators, not a formal differential-privacy proof.
* Small lookup tables (Section 7) should be handled via a future *lookup-table mode* rather than distributional resampling.
* Schema-width / cardinality sweeps and downstream branch-coverage benchmarks (P2) are scoped as future work to keep the final-project notebooks focused and reproducible on CPU.
'''),
]

NB2 = [
md(r'''
# Caligo Benchmark 2 — Multi-Dataset Baseline Comparison (Controlled + Public UCI Data)

**Caligo — offline-first, deterministic, privacy-aware synthetic data generation**
*Information Systems Engineering final project, Ben-Gurion University of the Negev*

This notebook compares **Caligo** (`balanced` profile) against the baselines specified in the 10.12 PDF
(**Independent Sampling**, **SDV GaussianCopula**, **SDV CTGAN**, **SDV TVAE**) plus a **row bootstrap**
control across **four** datasets and **3 paired train/holdout splits** each:

| Dataset | Type | Rows | Columns | Key challenges |
|---|---|---:|---:|---|
| **Workforce** | Controlled | 6,000 | 10 analytical | CPT affinities, conditional log-normal, 4D copula, rare cities, outliers (`id`/`full_name`/`email` stripped for ALL methods) |
| **Credit** | Controlled | 5,000 | 9 | Nonlinear loan–income dependence, approval business rule, rare region |
| **UCI Adult** | Public (frozen) | 5,000 | 10 | Real missingness (`"Missing"`), heavy-tailed `capital_gain`, high-cardinality occupation/education |
| **UCI Covtype** | Public (frozen) | 5,000 | 12 | 10 strongly correlated topographic continuous features + 7-class cover type & wilderness area |

**Peer-review methodological hardening applied throughout:**
* **P0.1:** Full-reference DCR (Bootstrap verified at `0.0`) + equal-size DCR calibration ($n = n_{\text{holdout}}$).
* **P0.2:** Reference-fixed conditional error groups; missing synthetic support ($n_{\text{syn}} < 5$) is explicitly flagged and prevents an unconditional pass.
* **P0.3:** SDV sampling seeded via `_set_random_state(seed)` and verified via canonical order-independent hashes.
* **P1.1:** Identical analytical columns fed to Caligo and SDV; paired splits; pairwise complete-case correlations; identical stage timing (including output conversion to records).
* **P1.3 & P2:** Business-rule agreement checks (Workforce & Credit) and raw-metric ± SD plots replacing radar/composite plots. Deep-model conclusions are strictly scoped to the 300-epoch CPU settings tested.
'''),
md("## 1. Setup & SDV sample replay verification (P0.3)"),
code(SETUP_IMPORTS + r'''
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
SDV_OK = bu.sdv_available()
if SDV_OK:
    import sdv, torch
    print(f"SDV {sdv.__version__} | torch {torch.__version__} | CUDA: {torch.cuda.is_available()} (CPU benchmark, 300 epochs default)")
else:
    print("SDV not installed — skipping SDV baselines.")
'''),
code(r'''
# P0.3 verification: confirm distinct canonical hashes across different seeds and exact replay on the same seed
if SDV_OK:
    probe_df = bu.make_credit_dataset(500, seed=bu.MASTER_SEED + 1)
    p03_rows = []
    for label, kind, ep in [("SDV GaussianCopula", "gaussian_copula", 1), ("SDV TVAE", "tvae", 5), ("SDV CTGAN", "ctgan", 5)]:
        b = bu.SDVBaseline(kind, seed=101, epochs=ep)
        b.fit(probe_df)
        s1, _ = b.sample(150, seed=101)
        s2, _ = b.sample(150, seed=202)
        s3, _ = b.sample(150, seed=101)
        h1 = bu.canonical_sample_hash(s1, order_independent=True)[:12]
        h2 = bu.canonical_sample_hash(s2, order_independent=True)[:12]
        h3 = bu.canonical_sample_hash(s3, order_independent=True)[:12]
        p03_rows.append({"method": label, "seed_101": h1, "seed_202": h2, "replay_101": h3,
                         "distinct_seeds": h1 != h2, "exact_replay": h1 == h3})
    p03_df = pd.DataFrame(p03_rows)
    display(p03_df)
    assert p03_df["distinct_seeds"].all() and p03_df["exact_replay"].all()
'''),
md("## 2. Frozen datasets, declared + undeclared relationships, and paired splits"),
code(r'''
DATASETS = {
    "Workforce": {
        "rows": bu.strip_pii_and_ids(bu.make_workforce_dataset(6000, seed=bu.MASTER_SEED)),
        "relations": [
            ("department", "role", "cat"),
            ("department", "work_mode", "cat"),
            ("seniority", "salary", "cont"),
            ("work_mode", "role", "cat"),  # predeclared indirect dependence via department (P1-A)
        ],
        "negative_controls": [
            ("role", "salary", "cont"),  # independent in ground-truth generator (P1-A negative control)
        ],
    },
    "Credit": {
        "rows": bu.make_credit_dataset(5000, seed=bu.MASTER_SEED + 1),
        "relations": [
            ("education", "employment", "cat"),
            ("employment", "income", "cont"),
            ("approved", "credit_score", "cont"),
        ],
    },
    "Adult": {
        "rows": bu.load_public_dataset("adult"),
        "relations": [
            ("education", "income", "cat"),
            ("marital_status", "income", "cat"),
            ("sex", "hours_per_week", "cont"),
        ],
    },
    "Covtype": {
        "rows": bu.load_public_dataset("covtype"),
        "relations": [
            ("wilderness_area", "cover_type", "cat"),
            ("cover_type", "Elevation", "cont"),
            ("wilderness_area", "Elevation", "cont"),
        ],
    },
}

N_SPLITS = 3
for name, ds in DATASETS.items():
    ds["splits"] = bu.make_paired_splits(ds["rows"], n_splits=N_SPLITS, holdout_fraction=0.30, base_seed=bu.MASTER_SEED)
    cont, cat = bu.infer_columns(ds["rows"])
    print(f"{name:10s}: {len(ds['rows'])} rows | {len(cont)} cont, {len(cat)} cat | {N_SPLITS} paired 70/30 splits")

METHODS = ["Independent Sampling", "Bootstrap (rows)", "Caligo"] + (
    ["SDV GaussianCopula", "SDV CTGAN", "SDV TVAE"] if SDV_OK else []
)
'''),
md("## 3. Running the paired 3-split benchmark across all four datasets"),
code(r'''
def run_one(method, ds_name, train, holdout, relations, fit_seed, draw_seed, shared_caligo=None):
    n_syn = len(holdout)
    if method == "Caligo":
        model, fit_s = shared_caligo
        syn, gen_s = bu.sample_caligo(model, n_syn, draw_seed)
        size = bu.artifact_bytes(model)
        artifact_kind = "TOML params"
    elif method == "Independent Sampling":
        base_model, fit_s = shared_caligo
        model = bu.independent_model(base_model)
        syn, gen_s = bu.sample_caligo(model, n_syn, draw_seed)
        size = bu.artifact_bytes(model)
        artifact_kind = "TOML params"
    elif method == "Bootstrap (rows)":
        fit_s = 0.0
        syn, gen_s = bu.timed(lambda: bu.bootstrap_rows(train, n_syn, draw_seed))
        size = bu.csv_bytes(train)
        artifact_kind = "raw CSV"
    else:
        kind = {"SDV GaussianCopula": "gaussian_copula", "SDV CTGAN": "ctgan", "SDV TVAE": "tvae"}[method]
        base = bu.SDVBaseline(kind, seed=fit_seed, epochs=300)
        fit_s = base.fit(train)
        syn, gen_s = base.sample(n_syn, draw_seed)
        size = base.artifact_bytes()
        artifact_kind = "pickle object"

    metrics = bu.evaluate_tables(train, holdout, syn, relations)
    rules = bu.check_business_rules(ds_name, syn)
    return {
        "fit_time_s": fit_s,
        "generation_time_s": gen_s,
        "throughput_rows_per_s": n_syn / max(gen_s, 1e-9),
        "artifact_kib": size / 1024,
        "artifact_kind": artifact_kind,
        "sample_hash": bu.canonical_sample_hash(syn, order_independent=True)[:12],
        **metrics,
        **rules,
    }, syn

records, samples, per_rel_rows, per_grp_rows, neg_ctrl_rows, thresh_sens_rows, outlier_rows = [], {}, [], [], [], [], []
caligo_cache = {}
for ds_name, ds in DATASETS.items():
    for sp_idx, (sp_seed, tr_k, ho_k) in enumerate(ds["splits"]):
        caligo_cache[(ds_name, sp_idx)] = bu.fit_caligo(tr_k, "balanced", model_id=f"cmp_{ds_name.lower()}_s{sp_idx}", seed=sp_seed + 11)

for ds_name, ds in DATASETS.items():
    cont_d, cat_d = bu.infer_columns(ds["rows"])
    for method in METHODS:
        for sp_idx, (sp_seed, tr_k, ho_k) in enumerate(ds["splits"]):
            fit_seed = sp_seed + 11
            draw_seed = sp_seed + 101 + sp_idx
            res, syn = run_one(method, ds_name, tr_k, ho_k, ds["relations"], fit_seed, draw_seed, shared_caligo=caligo_cache[(ds_name, sp_idx)])
            natural = bu.compute_exact_match_rate(tr_k, ho_k, exclude_keys={"id", "full_name", "email"})["rate"]
            records.append({"dataset": ds_name, "method": method, "split": sp_idx,
                            "fit_seed": fit_seed if method != "Bootstrap (rows)" else None,
                            "draw_seed": draw_seed, "natural_overlap": natural,
                            "overlap_delta": res["exact_match"] - natural, **res})
            if sp_idx == 0:
                samples[(ds_name, method)] = syn

            lk = bu.compute_outlier_leakage(tr_k, syn, cont_d, cat_d)
            outlier_rows.append({"dataset": ds_name, "method": method, "split": sp_idx, **lk})

            det = bu.conditional_errors_detailed(ho_k, syn, ds["relations"], min_group_rows=5)
            for rname, info in det.items():
                per_rel_rows.append({
                    "dataset": ds_name, "method": method, "split": sp_idx, "relation": rname,
                    "mean_error": info["mean_error"],
                    "sensitivity_bound_lo": info["bound_lo"],
                    "sensitivity_bound_hi": info["bound_hi"],
                    "scored_groups": f"{info['n_scored_groups']}/{info['n_eligible_groups']}",
                    "n_eligible": info["n_eligible_groups"],
                    "n_missing": info["n_missing_groups"],
                    "skipped_ref_mass": info["skipped_ref_mass"],
                    "insufficient_support": info["insufficient_support"],
                })
                for gname, ginfo in info["per_group"].items():
                    per_grp_rows.append({
                        "dataset": ds_name, "method": method, "split": sp_idx, "relation": rname,
                        "group": gname, "n_ref": ginfo["n_ref"], "n_syn": ginfo["n_syn"],
                        "ref_weight": ginfo["n_ref"] / max(info["ref_total"], 1),
                        "error": ginfo["error"], "status": ginfo["status"],
                    })

            for min_n in (5, 10, 15):
                d_alt = bu.conditional_errors_detailed(ho_k, syn, ds["relations"], min_group_rows=min_n)
                vals = [v["mean_error"] for v in d_alt.values() if not np.isnan(v["mean_error"])]
                los = [v["bound_lo"] for v in d_alt.values() if not np.isnan(v["bound_lo"])]
                his = [v["bound_hi"] for v in d_alt.values() if not np.isnan(v["bound_hi"])]
                thresh_sens_rows.append({
                    "dataset": ds_name, "method": method, "split": sp_idx, "min_group_rows": min_n,
                    "cond_error_scored": float(np.mean(vals)) if vals else np.nan,
                    "sensitivity_bound_lo": float(np.mean(los)) if los else np.nan,
                    "sensitivity_bound_hi": float(np.mean(his)) if his else np.nan,
                    "any_missing_group": any(v["insufficient_support"] for v in d_alt.values()),
                })

            for nc in ds.get("negative_controls", []):
                d_nc = bu.conditional_errors_detailed(ho_k, syn, [nc], min_group_rows=5)
                for rname, info in d_nc.items():
                    neg_ctrl_rows.append({
                        "dataset": ds_name, "method": method, "split": sp_idx, "relation": rname,
                        "mean_error": info["mean_error"], "insufficient_support": info["insufficient_support"],
                    })
        print(f"done: {ds_name:10s} {method}")

runs = pd.DataFrame(records)
runs["utility_pass"] = (
    (runs[["ks", "tvd", "corr_error"]] <= 0.10).all(axis=1)
    & (runs.cond_error <= 0.15) & ~runs.cond_insufficient_support & (runs.coverage >= 0.95)
)
runs.round(4).to_csv(RESULTS / "nb2_baseline_runs.csv", index=False)
per_rel_df = pd.DataFrame(per_rel_rows)
per_rel_df.round(4).to_csv(RESULTS / "nb2_per_relation_cond.csv", index=False)
per_grp_df = pd.DataFrame(per_grp_rows)
per_grp_df.round(4).to_csv(RESULTS / "nb2_per_group_diagnostics.csv", index=False)
thresh_sens_df = pd.DataFrame(thresh_sens_rows)
thresh_sens_df.round(4).to_csv(RESULTS / "nb2_cond_threshold_sensitivity.csv", index=False)
neg_ctrl_df = pd.DataFrame(neg_ctrl_rows)
neg_ctrl_df.round(4).to_csv(RESULTS / "nb2_negative_control_relations.csv", index=False)
pd.DataFrame(outlier_rows).to_csv(RESULTS / "nb2_outlier_leakage_detail.csv", index=False)
print("Total runs completed:", len(runs))
'''),
md("## 4. Results across all four datasets (mean ± SD over 3 paired splits)"),
code(r'''
METRIC_COLS = [
    "ks", "tvd", "corr_error", "cond_error", "cond_bound_lo", "cond_bound_hi", "coverage",
    "exact_match", "dcr_ratio", "dcr_equal_size_ratio",
    "outlier_leakage", "singling_out", "fit_time_s", "throughput_rows_per_s", "artifact_kib",
]
mean_tbl = runs.groupby(["dataset", "method"], observed=True)[METRIC_COLS].mean().reset_index()
insuff_tbl = runs.groupby(["dataset", "method"], observed=True)["cond_insufficient_support"].any().reset_index()
valid_so_tbl = runs.groupby(["dataset", "method"], observed=True)["singling_out"].count().rename("valid_singling_out_splits").reset_index()
mean_tbl = mean_tbl.merge(insuff_tbl, on=["dataset", "method"]).merge(valid_so_tbl, on=["dataset", "method"])
counts = runs.groupby(["dataset", "method"]).agg(
    splits=("split", "size"), singling_out_n=("singling_out_n", "sum"),
    utility_passes=("utility_pass", "sum")).reset_index()
mean_tbl = mean_tbl.merge(counts, on=["dataset", "method"])
display(counts[["dataset", "method", "utility_passes", "splits"]])
mean_tbl["method"] = pd.Categorical(mean_tbl["method"], METHODS, ordered=True)
mean_tbl = mean_tbl.sort_values(["dataset", "method"]).reset_index(drop=True)
mean_tbl.round(4).to_csv(RESULTS / "nb2_baseline_summary.csv", index=False)

for ds_name in DATASETS:
    sub = mean_tbl[mean_tbl.dataset == ds_name]
    display(Markdown(f"### {ds_name} (mean over {N_SPLITS} paired splits; ✓/✗ vs. PDF thresholds)"))
    display(bu.threshold_table(sub, "method"))
    perf = sub[["method", "dcr_equal_size_ratio", "fit_time_s", "throughput_rows_per_s", "artifact_kib"]].copy()
    perf.columns = ["method", "DCR (equal-size)", "fit time (s)", "throughput (rows/s)", "artifact size (KiB)*"]
    display(perf.round(3))

# Confirm P0.3 distinct hashes across the 3 splits for every non-deterministic method
uniq_hashes = runs.groupby(["dataset", "method"])["sample_hash"].nunique().unstack()
display(Markdown("**Distinct canonical sample hashes across the 3 splits (P0.3 check — all should be 3):**"))
display(uniq_hashes)
'''),
md("*Artifact size note:* Caligo stores a human-readable TOML parameter file, whereas SDV artifacts are pickled Python objects containing preprocessing metadata, and Bootstrap stores the raw training CSV."),
code(r'''
# Raw fidelity error bars across all 4 datasets (mean ± SD over 3 paired splits, dotted = PDF thresholds)
fid = ["ks", "tvd", "corr_error", "cond_error"]
thr = {"ks": 0.10, "tvd": 0.10, "corr_error": 0.10, "cond_error": 0.15}
agg = runs.groupby(["dataset", "method"])[METRIC_COLS].agg(["mean", "std"])

fig, axes = plt.subplots(2, 2, figsize=(16, 8.6))
for ax, ds_name in zip(axes.flat, DATASETS):
    x = np.arange(len(fid))
    w = 0.82 / len(METHODS)
    for i, method in enumerate(METHODS):
        m = agg.loc[(ds_name, method)]
        ax.bar(x + (i - (len(METHODS) - 1) / 2) * w, [m[(c, "mean")] for c in fid], w,
               yerr=[m[(c, "std")] for c in fid], capsize=2, color=bu.color(method), label=method)
    for xi, c in enumerate(fid):
        ax.plot([xi - 0.44, xi + 0.44], [thr[c], thr[c]], color="black", ls=":", lw=1.2)
    ax.set_xticks(x, [bu.METRIC_LABELS[c] for c in fid])
    ax.set_ylabel("error (lower is better)")
    ax.set_title(f"{ds_name}: fidelity vs. unseen holdout")
axes[0, 0].legend(ncol=3, fontsize=8)
fig.suptitle("Statistical fidelity across 4 datasets (mean ± SD over 3 paired splits; dotted = PDF thresholds)", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
code(r'''
# Raw privacy & operational metrics (replacing radar & composite privacy plots per P2)
fig, axes = plt.subplots(len(DATASETS), 4, figsize=(17, 3.2 * len(DATASETS)), squeeze=False)
for row, ds_name in enumerate(DATASETS):
    sub_m = agg.loc[ds_name]
    short = [m.replace("SDV ", "SDV\n").replace(" (rows)", "\n(rows)").replace(" Sampling", "\nSampling") for m in METHODS]
    cols = [bu.color(m) for m in METHODS]
    x = np.arange(len(METHODS))

    axes[row, 0].bar(x - 0.18, [sub_m.loc[m, ("dcr_ratio", "mean")] for m in METHODS], 0.36, color=cols, alpha=0.95, label="full 70/30")
    axes[row, 0].bar(x + 0.18, [sub_m.loc[m, ("dcr_equal_size_ratio", "mean")] for m in METHODS], 0.36, color=cols, alpha=0.45, hatch="//", label="equal-size")
    axes[row, 0].axhline(0.90, color="black", ls=":", lw=1)
    axes[row, 0].set_title(f"{ds_name}: DCR (full vs. equal-size)")
    axes[row, 0].set_xticks(x, short, fontsize=7)

    axes[row, 1].bar(x, [sub_m.loc[m, ("outlier_leakage", "mean")] for m in METHODS],
                     yerr=[sub_m.loc[m, ("outlier_leakage", "std")] for m in METHODS], capsize=2, color=cols)
    axes[row, 1].set_title("outlier / rare-combo leakage (= 0)")
    axes[row, 1].set_xticks(x, short, fontsize=7)

    axes[row, 2].bar(x, [sub_m.loc[m, ("fit_time_s", "mean")] for m in METHODS], color=cols)
    axes[row, 2].set_yscale("symlog", linthresh=0.1)
    axes[row, 2].set_title("fit time (s, symlog)")
    axes[row, 2].set_xticks(x, short, fontsize=7)

    axes[row, 3].bar(x, [sub_m.loc[m, ("throughput_rows_per_s", "mean")] for m in METHODS], color=cols)
    axes[row, 3].set_yscale("log")
    axes[row, 3].set_title("generation throughput (rows/s, log)")
    axes[row, 3].set_xticks(x, short, fontsize=7)
fig.suptitle("Privacy & operational metrics across 4 datasets (mean ± SD, 3 paired splits; Bootstrap DCR = 0.0)", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md("## 5. Per-relationship conditional errors (P0.2) and domain business-rule utility (P1.3)"),
code(r'''
display(Markdown("**Missing-support flags (P0.2) — any method that dropped a reference-eligible group ($n_{\\text{ref}} \\ge 5, n_{\\text{syn}} < 5$):**"))
flagged = per_rel_df[per_rel_df["insufficient_support"]]
display(flagged if len(flagged) else pd.DataFrame([{"note": "No method dropped an eligible reference group on any split."}]))

display(Markdown("**Per-relationship conditional errors (mean across splits):**"))
piv = per_rel_df.pivot_table(index=["dataset", "relation"], columns="method", values="mean_error")[METHODS]
display(piv.round(3))

# P1.3: Business-rule agreement on Workforce and Credit (source baseline = 1.000)
rule_rows = []
for ds_name, rule_col in [("Workforce", "experience_le_age_minus_18"), ("Credit", "credit_approval_rule")]:
    src_rate = bu.check_business_rules(ds_name, DATASETS[ds_name]["rows"])[rule_col]
    sub = runs[runs.dataset == ds_name].groupby("method")[rule_col].agg(["mean", "std"]).loc[METHODS]
    for method in METHODS:
        rule_rows.append({
            "dataset": ds_name,
            "rule": rule_col,
            "source_baseline": src_rate,
            "method": method,
            "agreement_mean": sub.loc[method, "mean"],
            "agreement_std": sub.loc[method, "std"],
        })
rule_df = pd.DataFrame(rule_rows)
display(Markdown("**Domain business-rule agreement (P1.3 — without explicit hard constraints in Learn mode):**"))
display(rule_df.round(4))
rule_df.round(4).to_csv(RESULTS / "nb2_business_rules.csv", index=False)
'''),

md("## 5b. Round 2 Diagnostics: Sensitivity Bounds (P0-G), Negative Control (P1-A), Eilat & Adult Per-Column Evidence (P1-C), and Explicit Constraints (P1-D)"),
code(r'''
bounds_summary = runs.groupby(["dataset", "method"], observed=True)[["cond_error", "cond_bound_lo", "cond_bound_hi", "cond_skipped_mass"]].mean().reset_index()
display(Markdown("**P0-G Conditional error [0, 1] sensitivity bounds (mean across 3 splits; NOT confidence intervals):**"))
display(bounds_summary[bounds_summary["dataset"].isin(["Adult", "Covtype"])].round(4))

boot_fail_rows = []
for ds_name in ("Adult", "Covtype"):
    sp_seed, tr0, ho0 = DATASETS[ds_name]["splits"][0]
    fails = 0
    for d in range(20):
        bs = bu.bootstrap_rows(tr0, len(ho0), seed=sp_seed + 500 + d)
        det_b = bu.conditional_errors_detailed(ho0, bs, DATASETS[ds_name]["relations"], min_group_rows=5)
        if any(v["insufficient_support"] for v in det_b.values()):
            fails += 1
    lo_b, hi_b = bu._wilson_ci(fails, 20)
    boot_fail_rows.append({"dataset": ds_name, "draws": 20, "support_failures": fails, "failure_rate": fails / 20, "wilson_95_lo": lo_b, "wilson_95_hi": hi_b})
boot_fail_df = pd.DataFrame(boot_fail_rows)
boot_fail_df.round(4).to_csv(RESULTS / "nb2_bootstrap_support_stochasticity.csv", index=False)
display(Markdown("**P0-G Bootstrap stochastic support failure (20 draws, Split 0):**"))
display(boot_fail_df.round(4))

display(Markdown("**P1-A Workforce negative control (role -> salary, independent in population):**"))
display(neg_ctrl_df.groupby("method")["mean_error"].agg(["mean", "std"]).round(4))

eilat_rows = []
from collections import Counter
cont_wf, cat_wf = bu.infer_columns(DATASETS["Workforce"]["rows"])
for sp_idx, (sp_seed, tr_k, ho_k) in enumerate(DATASETS["Workforce"]["splits"]):
    m_k, _ = caligo_cache[("Workforce", sp_idx)]
    syn_k, _ = bu.sample_caligo(m_k, len(ho_k), sp_seed + 101 + sp_idx)
    cov_k = bu.coverage(ho_k, syn_k, cont_wf, cat_wf)
    tr_c, ho_c, sy_c = Counter(r["city"] for r in tr_k), Counter(r["city"] for r in ho_k), Counter(r["city"] for r in syn_k)
    eilat_rows.append({
        "split": sp_idx, "eilat_train": tr_c["Eilat"], "eilat_train_freq": tr_c["Eilat"] / len(tr_k),
        "eilat_holdout": ho_c["Eilat"], "eilat_syn": sy_c.get("Eilat", 0),
        "other_syn": sy_c.get("__OTHER__", 0), "city_cat_coverage": cov_k["city:cats"],
        "min_coverage_col": min(cov_k, key=cov_k.get), "min_coverage": min(cov_k.values()),
    })
eilat_df = pd.DataFrame(eilat_rows)
eilat_df.round(4).to_csv(RESULTS / "nb2_eilat_city_counts.csv", index=False)
display(Markdown("**P1-C Workforce Eilat train/holdout/synthetic counts verifying 2% suppression in Split 2:**"))
display(eilat_df.round(4))

adult_col_rows = []
cont_ad, _ = bu.infer_columns(DATASETS["Adult"]["rows"])
for sp_idx, (sp_seed, tr_k, ho_k) in enumerate(DATASETS["Adult"]["splits"]):
    m_ad, _ = caligo_cache[("Adult", sp_idx)]
    s_ad, _ = bu.sample_caligo(m_ad, len(ho_k), sp_seed + 101 + sp_idx)
    ks_cal = bu.ks_per_column(ho_k, s_ad, cont_ad)
    gc = bu.SDVBaseline("gaussian_copula", seed=sp_seed + 11)
    gc.fit(tr_k)
    s_gc, _ = gc.sample(len(ho_k), sp_seed + 101 + sp_idx)
    ks_gc = bu.ks_per_column(ho_k, s_gc, cont_ad)
    gc_dists = gc.model.get_learned_distributions()
    for col in cont_ad:
        d_info = gc_dists.get(col, {})
        lp = d_info.get("learned_parameters", {})
        adult_col_rows.append({
            "split": sp_idx, "column": col,
            "holdout_zero_freq": sum(1 for r in ho_k if float(r[col]) == 0.0) / len(ho_k),
            "caligo_ks": ks_cal[col], "sdv_gc_ks": ks_gc[col],
            "sdv_gc_dist": d_info.get("distribution"),
            "sdv_gc_a": float(lp["a"]) if "a" in lp else np.nan,
            "sdv_gc_b": float(lp["b"]) if "b" in lp else np.nan,
            "sdv_gc_loc": float(lp["loc"]) if "loc" in lp else np.nan,
        })
adult_col_df = pd.DataFrame(adult_col_rows)
adult_col_df.round(4).to_csv(RESULTS / "nb2_adult_per_column_ks.csv", index=False)
display(Markdown("**P1-C Adult per-column KS, zero frequencies, and SDV GC Beta parameters (refuting family-switch hypothesis):**"))
display(adult_col_df.round(4))

# EntitySpec.constraints is a list of expression strings (validated by the schema).
c_m, _ = caligo_cache[("Credit", 0)]
c_m_con = c_m.model_copy(deep=True)
c_m_con.entities["records"].constraints.append(
    "(approved == 'yes') == (credit_score > 640 and debt_ratio < 0.45 and income > 25000)"
)
c_m_con.model_digest = c_m_con.compute_digest()
sd, tr, ho = DATASETS["Credit"]["splits"][0]
paired = []
for arm, model in [("learned", c_m), ("constrained", c_m_con)]:
    release, elapsed = bu.sample_caligo(model, len(ho), sd + 101)
    metrics = bu.evaluate_tables(tr, ho, release, DATASETS["Credit"]["relations"])
    paired.append({"arm": arm, "split": 0, "seed": sd + 101, "n": len(ho),
                   **bu.check_business_rules("Credit", release),
                   **{key: metrics[key] for key in ("ks", "tvd", "corr_error", "cond_error",
                                                   "cond_insufficient_support", "coverage")},
                   "rows_per_s": len(ho) / elapsed})
constraint_results = pd.DataFrame(paired)
constraint_results.to_csv(RESULTS / "nb2_credit_constraint.csv", index=False)
display(constraint_results.round(4))
'''),

md(r'''
## 6. Key takeaways and revised conclusions

* Count joint utility passes on individual splits. Missing support prevents a pass. The
  Adult conditional-error bounds overlap for Caligo and GaussianCopula. Inspect per-column
  KS on capital_gain and the class support before ranking models. Distinct hashes demonstrate
  variation, and same-seed replay checks repeatability. Neither proves independence.
* The 0.90 threshold applies to full DCR only. Reference sizes affect it. Equal-size DCR
  is diagnostic and can miss partial copying. Read exact matches against natural holdout
  overlap, especially on Adult. Use NB3 for attack sensitivity.
* Generation throughput and fit cost are separate measurements. Compare the current timing
  rows, which are hardware- and load-dependent. Credit rule enforcement is compared on
  split 0 only: same fit and seed, but different model digests select different PRNG streams. The draws are unpaired,
  so the observed differences include sampling variation.
* **Deep-model scope:** CTGAN and TVAE results apply strictly to their default 300-epoch CPU settings.
'''),
]

if __name__ == "__main__":
    from build_nb3 import build_nb3
    write_notebook(HERE / "01_caligo_fidelity_privacy_benchmarks.ipynb", NB1)
    write_notebook(HERE / "02_baseline_comparison.ipynb", NB2)
    write_notebook(HERE / "03_privacy_evaluation.ipynb", build_nb3())
