"""Build the (unexecuted) benchmark notebooks from cell definitions.

Usage: .venv/bin/python benchmarks/build_notebooks.py
Then execute with nbconvert (see benchmarks/README.md). Keeping the notebook sources
as plain Python cells makes them easy to review and regenerate deterministically.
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
import sys, time, warnings, platform
from pathlib import Path

warnings.filterwarnings("ignore")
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
specification (*מסמך איפיון 10.12*), which separates three metric families:

| Family | Metrics (success threshold) |
|---|---|
| **Statistical fidelity** | KS statistic (≤ 0.10), TVD (≤ 0.10), Correlation Matrix Error (≤ 0.10), Conditional Distribution Error (≤ 0.15), Category & Range Coverage (≥ 0.95) |
| **Privacy** | Exact Match Rate (= 0), DCR median ratio (≥ 0.90), Outlier / Configuration Leakage (= 0), Singling-Out risk (≤ 0.05) |
| **Correctness & performance** | Determinism (100 %), data & constraint validity (100 %), referential integrity (100 %), fit time, generation throughput, artifact size |

It also studies the **privacy–utility trade-off** across the three built-in privacy profiles
(`fidelity`, `balanced`, `privacy`) and the **small lookup-table effect** observed during development.

The companion notebook `02_baseline_comparison.ipynb` compares Caligo with external baselines
(Independent Sampling, SDV GaussianCopula, CTGAN, TVAE).

> All data are generated inside the notebook from known ground-truth processes with fixed seeds,
> so the whole benchmark runs **offline** and is fully reproducible.
'''),
md(r'''
## 1. Research questions and hypotheses

* **RQ1 — Marginal fidelity.** Does Caligo reproduce continuous and categorical marginals of unseen data within the PDF thresholds?
* **RQ2 — Dependency fidelity.** Are the three relationship types of the specification preserved: continuous–continuous (Gaussian Copula), categorical–categorical (CPT / affinity) and continuous-on-categorical (conditional distributions)?
* **RQ3 — Privacy vs. utility.** How do the privacy profiles trade statistical fidelity for lower disclosure risk (rare categories, extreme values)?
* **RQ4 — Determinism.** Is generation bit-identical across runs, and can any record be regenerated *statelessly* by its ID?
* **RQ5 — Scalability and portability.** How do fit time, throughput and artifact size scale from $10^3$ to $10^5$ rows, and how compact is the portable TOML model compared with the raw data?

**Hypotheses.** (H1) With a few thousand training rows, the `balanced` profile meets all fidelity thresholds on held-out data.
(H2) Modelling dependencies lowers correlation and conditional errors far below those of independent marginals.
(H3) Stronger privacy profiles reduce outlier / rare-category leakage at the cost of coverage and tail fidelity.
(H4) Determinism and record-by-ID regeneration are exact.
(H5) The artifact size is roughly constant in the number of rows (it stores parameters, not records), so the compression ratio grows with dataset size.
'''),
md("## 2. Setup"),
code(SETUP_IMPORTS),
md(r'''
## 3. Reference dataset and experimental protocol

We use a **workforce** reference table generated from a known ground-truth process. It deliberately
combines the structures the specification asks the engine to model:

* **Categorical–categorical affinity (CPT):** `department → role` and `department → work_mode`.
* **Continuous-on-categorical:** `salary | seniority` is log-normal with a seniority-specific mean.
* **Continuous–continuous:** `age`, `experience_years`, `salary`, `performance_score` are coupled through a Gaussian copula.
* **Diverse marginals:** Normal (`age`), right-skewed Gamma (`experience_years`), bimodal mixture (`performance_score`), Exponential (`commute_km`).
* **Privacy stressors:** two rare `city` categories (< 2.5 %) and a few extreme `salary` outliers.
* **Direct identifiers:** `full_name` and `email` (email derived from the name), which must be replaced by semantic generators.

**Protocol (as specified: "חלוקה לנתוני למידה ונתוני ביקורת").** The table is split 70 % / 30 % into a
*training* set and an unseen *holdout* set. The model is learned **only** on the training set.
Fidelity is measured against the **holdout** set; privacy checks compare synthetic records with the
**training** records and use the holdout as the control group (DCR ratio, singling-out).
'''),
code(r'''
N_ROWS = 6000
source = bu.make_workforce_dataset(N_ROWS, seed=bu.MASTER_SEED)
train, holdout = bu.split_train_holdout(source, holdout_fraction=0.30, seed=bu.MASTER_SEED)
CONT, CAT = bu.infer_columns(train)
RELATIONS = [("department", "role", "cat"), ("department", "work_mode", "cat"), ("seniority", "salary", "cont")]

df_src = pd.DataFrame(source)
print(f"rows: {len(source)}  | train: {len(train)}  | holdout: {len(holdout)}")
print(f"continuous: {CONT}\ncategorical: {CAT}")
display(df_src.head(5))
'''),
code(r'''
# Exploratory view of the reference data: marginals and the ground-truth dependencies.
fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
for ax, col in zip(axes[0], CONT[:4]):
    ax.hist(df_src[col], bins=35, color=bu.color("source"), alpha=0.85)
    ax.set_title(col)
axes[0][0].set_ylabel("count")
for ax, col in zip(axes[1][:2], ["department", "city"]):
    vc = df_src[col].value_counts(normalize=True)
    ax.bar(vc.index, vc.values, color=bu.color("source"), alpha=0.85)
    ax.set_title(f"{col} (share)")
    ax.tick_params(axis="x", rotation=40)
cpt = pd.crosstab(df_src["department"], df_src["role"], normalize="index")
im = axes[1][2].imshow(cpt.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
axes[1][2].set_xticks(range(cpt.shape[1]), cpt.columns, rotation=40)
axes[1][2].set_yticks(range(cpt.shape[0]), cpt.index)
axes[1][2].grid(False)
for i in range(cpt.shape[0]):
    for j in range(cpt.shape[1]):
        axes[1][2].text(j, i, f"{cpt.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cpt.values[i, j] > 0.5 else "black")
axes[1][2].set_title("P(role | department)")
groups = [df_src.loc[df_src.seniority == s, "salary"] / 1000 for s in bu.SENIORITY_LEVELS]
axes[1][3].boxplot(groups, tick_labels=bu.SENIORITY_LEVELS, showfliers=True)
axes[1][3].set_title("salary (k) | seniority")
fig.suptitle("Reference workforce dataset — marginals and ground-truth relationships", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md(r'''
## 4. Metric definitions

For a continuous column $j$ with empirical CDFs $F_j$ (reference) and $G_j$ (synthetic), the
**Kolmogorov–Smirnov statistic** is averaged over continuous columns:

$$
KS_j = \sup_x \lvert F_j(x) - G_j(x) \rvert, \qquad \overline{KS} = \frac{1}{d_c}\sum_{j=1}^{d_c} KS_j \le 0.10 .
$$

For a categorical column with empirical probability mass functions $p$ and $q$, the
**Total Variation Distance** is

$$
TVD(p, q) = \tfrac12 \sum_{k} \lvert p_k - q_k \rvert \le 0.10 .
$$

The **Correlation Matrix Error** is the mean absolute difference of Pearson correlations over the
upper triangle of the continuous-column correlation matrices:

$$
E_{corr} = \frac{2}{d_c(d_c-1)} \sum_{i<j} \lvert \rho^{ref}_{ij} - \rho^{syn}_{ij} \rvert \le 0.10 .
$$

The **Conditional Distribution Error** averages, over parent categories $c$ of each declared
relationship, the TVD (categorical target) or KS statistic (continuous target) between the
conditional distributions:

$$
E_{cond} = \frac{1}{|\mathcal{C}|}\sum_{c \in \mathcal{C}} D\big(P(Y \mid X = c),\; Q(Y \mid X = c)\big) \le 0.15 .
$$

**Coverage** is the minimum, over columns, of the share of non-rare reference categories
(frequency ≥ 2 %) that appear in the synthetic data, and of the fraction of the reference
$[q_{0.02}, q_{0.98}]$ range covered by the synthetic range; the threshold is ≥ 0.95.

**Privacy.** $\text{EMR} = \frac{1}{n_s}\sum_i \mathbb{1}[s_i \in \text{train}]$ must be 0.
The **DCR ratio** $\operatorname{median}_i \min_j \lVert s_i - t_j \rVert \,/\, \operatorname{median}_i \min_j \lVert s_i - h_j \rVert$
(train $t$, holdout $h$, standardized numeric columns) must be ≥ 0.90.
**Outlier / configuration leakage** is the fraction of extreme training values (< 1 % or > 99 % tail)
and unique categorical combinations reproduced exactly, and must be 0.
**Singling-out risk** is the excess probability that a quasi-identifier combination unique in the
synthetic data singles out a unique training record rather than a holdout record (≤ 0.05).

These are exactly the definitions implemented in `caligo.evaluation` / `caligo.privacy.checks`;
`bench_utils.evaluate_tables` applies them identically to every method.
'''),
md(r'''
## 5. Learning a portable model and inspecting what was learned
'''),
code(r'''
model, fit_s = bu.fit_caligo(train, profile="balanced", model_id="workforce_bench")
syn, gen_s = bu.sample_caligo(model, n=len(holdout), seed=42)
print(f"fit time: {fit_s*1000:.0f} ms | generated {len(syn)} rows in {gen_s*1000:.0f} ms "
      f"({len(syn)/gen_s:,.0f} rows/s) | TOML artifact: {bu.artifact_bytes(model)/1024:.1f} KiB")

ent = model.entities["records"]
learned = pd.DataFrame([
    {"field": f, "type": fs.type, "distribution": fs.distribution.kind if fs.distribution else "—",
     "generator": fs.generator or "—", "pii": fs.pii}
    for f, fs in ent.fields.items()])
display(learned)
for d in ent.dependencies:
    if d.type == "gaussian_copula":
        print(f"gaussian_copula          fields={d.fields}  conditioned on={d.condition_field}")
    elif d.type == "cpt":
        print(f"cpt                      {d.parents} -> {d.target}")
    else:
        print(f"conditional_distribution {d.parent} -> {d.target}  groups={list(d.distributions)}")
'''),
code(r'''
from caligo.evaluation.evaluator import evaluate_model_and_data

# The engine's own Explainability Cards. source_data = training records (privacy checks compare
# against them), holdout_data = unseen control group; fidelity is additionally recomputed
# against the holdout below and in Section 6.
report = evaluate_model_and_data(
    model, synthetic_data={"records": syn}, source_data={"records": train},
    holdout_data={"records": holdout}, seed=42)
display(pd.DataFrame(report["cards"])[["category", "metric", "value", "threshold", "status"]])

hold_metrics = bu.evaluate_tables(train, holdout, syn, RELATIONS)
display(Markdown("**Fidelity recomputed against the unseen holdout (PDF protocol):** " + ", ".join(
    f"{bu.METRIC_LABELS[m]} = {hold_metrics[m]:.3f}" for m in ["ks", "tvd", "corr_error", "cond_error", "coverage"])))
'''),
md(r'''
## 6. Statistical fidelity (RQ1, RQ2)

### 6.1 Marginal distributions
'''),
code(r'''
df_hold, df_syn = pd.DataFrame(holdout), pd.DataFrame(syn)
ks = bu.ks_per_column(holdout, syn, CONT)
tv = bu.tvd_per_column(holdout, syn, CAT)

fig, axes = plt.subplots(2, len(CONT), figsize=(3.4 * len(CONT), 6.2))
for j, col in enumerate(CONT):
    a, b = df_hold[col].astype(float), df_syn[col].astype(float)
    bins = np.histogram_bin_edges(np.concatenate([a, b]), bins=35)
    axes[0, j].hist(a, bins=bins, density=True, alpha=0.55, color=bu.color("source"), label="holdout")
    axes[0, j].hist(b, bins=bins, density=True, alpha=0.55, color=bu.color("caligo"), label="Caligo")
    axes[0, j].set_title(f"{col}\nKS = {ks[col]:.3f}")
    xs_a, xs_b = np.sort(a), np.sort(b)
    axes[1, j].step(xs_a, np.arange(1, len(a) + 1) / len(a), color=bu.color("source"), label="holdout", lw=1.6)
    axes[1, j].step(xs_b, np.arange(1, len(b) + 1) / len(b), color=bu.color("caligo"), label="Caligo", lw=1.6, ls="--")
    axes[1, j].set_title("empirical CDF")
    if np.ptp(a) / max(np.median(a), 1e-9) > 3 and a.min() >= 0:
        axes[0, j].set_xscale("symlog"); axes[1, j].set_xscale("symlog")
axes[0, 0].legend(loc="upper right")
fig.suptitle("Continuous marginals: holdout vs. Caligo synthetic (balanced profile)", fontweight="bold")
fig.tight_layout()
plt.show()

fig, axes = plt.subplots(1, len(CAT), figsize=(3.4 * len(CAT), 3.4))
for ax, col in zip(axes, CAT):
    pa = df_hold[col].value_counts(normalize=True)
    pb = df_syn[col].value_counts(normalize=True)
    keys = sorted(set(pa.index) | set(pb.index), key=str)
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [pa.get(k, 0) for k in keys], 0.4, color=bu.color("source"), label="holdout")
    ax.bar(x + 0.2, [pb.get(k, 0) for k in keys], 0.4, color=bu.color("caligo"), label="Caligo")
    ax.set_xticks(x, keys, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"{col}\nTVD = {tv[col]:.3f}")
axes[0].legend()
fig.suptitle("Categorical marginals: holdout vs. Caligo synthetic", fontweight="bold")
fig.tight_layout()
plt.show()

display(pd.DataFrame({"KS": pd.Series(ks)}).T.round(4))
display(pd.DataFrame({"TVD": pd.Series(tv)}).T.round(4))
'''),
md("### 6.2 Continuous–continuous dependence (Gaussian Copula)"),
code(r'''
rc, sc = bu.correlation_matrices(holdout, syn, CONT)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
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
fig.suptitle(f"Gaussian Copula dependence — correlation matrix error = {np.mean(np.abs(sc[iu] - rc[iu])):.3f} (threshold ≤ 0.10)",
             fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md("### 6.3 Categorical–categorical affinity (CPT) and conditional distributions"),
code(r'''
def cpt_matrix(rows, parent, target):
    return pd.crosstab(pd.Series([r[parent] for r in rows], name=parent),
                       pd.Series([r[target] for r in rows], name=target), normalize="index")

fig, axes = plt.subplots(2, 3, figsize=(14, 7.4))
cond = bu.conditional_errors(holdout, syn, RELATIONS)
for row, (parent, target, _) in enumerate([r for r in RELATIONS if r[2] == "cat"]):
    m_ref = cpt_matrix(holdout, parent, target)
    m_syn = cpt_matrix(syn, parent, target).reindex(index=m_ref.index, columns=m_ref.columns).fillna(0)
    for k, (mat, title) in enumerate([(m_ref, "holdout"), (m_syn, "Caligo"), (m_syn - m_ref, "difference")]):
        ax = axes[row, k]
        diff = k == 2
        im = ax.imshow(mat.values, cmap="PuOr" if diff else "Blues", vmin=-0.3 if diff else 0, vmax=0.3 if diff else 1, aspect="auto")
        ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8)
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                ax.text(j, i, f"{v:+.2f}" if diff else f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if (not diff and v > 0.55) else "black")
        ax.set_title(f"P({target} | {parent}) — {title}")
    axes[row, 0].set_ylabel(f"conditional error = {cond[f'{parent}->{target}']:.3f}")
fig.suptitle("Categorical affinity (CPT) preservation", fontweight="bold")
fig.tight_layout()
plt.show()

fig, axes = plt.subplots(1, len(bu.SENIORITY_LEVELS), figsize=(14, 3.3), sharey=True)
for ax, s in zip(axes, bu.SENIORITY_LEVELS):
    a = np.log10(df_hold.loc[df_hold.seniority == s, "salary"])
    b = np.log10(df_syn.loc[df_syn.seniority == s, "salary"])
    bins = np.histogram_bin_edges(np.concatenate([a, b]), bins=25)
    ax.hist(a, bins=bins, density=True, alpha=0.55, color=bu.color("source"), label="holdout")
    ax.hist(b, bins=bins, density=True, alpha=0.55, color=bu.color("caligo"), label="Caligo")
    ax.set_title(f"salary | seniority = {s}")
    ax.set_xlabel("log10(salary)")
axes[0].legend()
fig.suptitle(f"Conditional distribution salary | seniority — conditional error = {cond['seniority->salary']:.3f} (threshold ≤ 0.15)",
             fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md("### 6.4 Fidelity summary over repeated generation seeds"),
code(r'''
SEEDS = [11, 22, 33, 44, 55]
rows = []
for sd in SEEDS:
    s_sd, _ = bu.sample_caligo(model, n=len(holdout), seed=sd)
    rows.append({"seed": sd, **bu.evaluate_tables(train, holdout, s_sd, RELATIONS)})
rep_df = pd.DataFrame(rows)
summary = rep_df.drop(columns="seed").agg(["mean", "std"]).T
summary["threshold"] = [f"{bu.THRESHOLDS[m][0]} {bu.THRESHOLDS[m][1]:g}" for m in summary.index]
summary["passes"] = [bu.passes(m, v) for m, v in summary["mean"].items()]
summary.index = [bu.METRIC_LABELS[m] for m in summary.index]
display(summary.round(4))
summary.round(4).to_csv(RESULTS / "nb1_fidelity_summary_balanced.csv")
'''),
md(r'''
**Ablation — contribution of dependency modelling (H2).** We remove all learned dependencies from the
same fitted model (Independent Marginal Sampling) and re-evaluate. Marginals should be unaffected,
while correlation and conditional errors should rise sharply.
'''),
code(r'''
indep = bu.independent_model(model)
syn_ind, _ = bu.sample_caligo(indep, n=len(holdout), seed=42)
abl = pd.DataFrame({
    "Caligo (with dependencies)": bu.evaluate_tables(train, holdout, syn, RELATIONS),
    "Independent marginals": bu.evaluate_tables(train, holdout, syn_ind, RELATIONS),
}).loc[["ks", "tvd", "corr_error", "cond_error", "coverage"]]
abl.index = [bu.METRIC_LABELS[m] for m in abl.index]
display(abl.round(4))

fig, ax = plt.subplots(figsize=(7.5, 3.6))
x = np.arange(len(abl))
ax.bar(x - 0.2, abl.iloc[:, 0], 0.4, color=bu.color("caligo"), label=abl.columns[0])
ax.bar(x + 0.2, abl.iloc[:, 1], 0.4, color=bu.color("Independent Sampling"), label=abl.columns[1])
for xi, thr in zip([2, 3], [0.10, 0.15]):
    ax.plot([xi - 0.45, xi + 0.45], [thr, thr], color="black", ls=":", lw=1.2)
ax.set_xticks(x, abl.index, rotation=15)
ax.set_ylabel("metric value")
ax.set_title("Dependency ablation: modelling relationships matters for joint structure\n(dotted lines: thresholds for correlation / conditional error)")
ax.legend()
fig.tight_layout()
plt.show()
'''),
md(r'''
## 7. Privacy–utility trade-off across profiles (RQ3)

The three privacy profiles of the specification change how aggressively the learner protects the
source: rare-category suppression (`min_category_freq`), tail clipping of numeric ranges, boundary
shifts and Laplace perturbation of fitted parameters.

| Profile | rare-category threshold | numeric clipping | boundary shift | parameter noise ε |
|---|---|---|---|---|
| `fidelity` | 0.5 % | none | 0 | none |
| `balanced` | 2 % | [1 %, 99 %] | 2 % | 2.0 |
| `privacy` | 5 % | [5 %, 95 %] | 5 % | 0.8 |
'''),
code(r'''
prof_rows, prof_models, prof_syn = [], {}, {}
for prof in bu.PROFILES:
    mp, _ = bu.fit_caligo(train, profile=prof, model_id=f"workforce_{prof}")
    prof_models[prof] = mp
    per_seed = []
    for sd in SEEDS:
        sp, _ = bu.sample_caligo(mp, n=len(holdout), seed=sd)
        per_seed.append(bu.evaluate_tables(train, holdout, sp, RELATIONS))
        if sd == SEEDS[0]:
            prof_syn[prof] = sp
    mean = pd.DataFrame(per_seed).mean().to_dict()
    std = pd.DataFrame(per_seed).std().to_dict()
    prof_rows.append({"profile": prof, **mean, **{f"{k}_std": v for k, v in std.items()}})
prof_df = pd.DataFrame(prof_rows)
display(bu.threshold_table(prof_df, "profile"))
prof_df.round(4).to_csv(RESULTS / "nb1_privacy_profiles.csv", index=False)

params = pd.DataFrame([{"profile": p, **{k: getattr(PrivacyPolicy.from_profile(p), k) for k in
                       ["min_category_freq", "clip_lower_quantile", "clip_upper_quantile", "boundary_shift_ratio", "noise_epsilon"]}}
                      for p in bu.PROFILES])
display(params)
'''),
code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
# (a) grouped bars of fidelity metrics
fid = ["ks", "tvd", "corr_error", "cond_error"]
x = np.arange(len(fid))
for i, prof in enumerate(bu.PROFILES):
    r = prof_df.set_index("profile").loc[prof]
    axes[0].bar(x + (i - 1) * 0.27, [r[m] for m in fid], 0.27, yerr=[r[f"{m}_std"] for m in fid],
                color=bu.color(prof), label=prof, capsize=2)
axes[0].plot([x[0] - 0.45, x[-1] + 0.45], [0.10, 0.10], "k:", lw=1)
axes[0].set_xticks(x, [bu.METRIC_LABELS[m] for m in fid], rotation=15)
axes[0].set_title("(a) Fidelity error (lower is better)")
axes[0].legend()
# (b) coverage & leakage
pm = ["coverage", "outlier_leakage"]
x = np.arange(len(pm))
for i, prof in enumerate(bu.PROFILES):
    r = prof_df.set_index("profile").loc[prof]
    axes[1].bar(x + (i - 1) * 0.27, [r[m] for m in pm], 0.27, color=bu.color(prof), label=prof)
axes[1].axhline(0.95, color="black", ls=":", lw=1)
axes[1].set_xticks(x, ["Coverage (≥ 0.95)", "Outlier/config leakage (= 0)"])
axes[1].set_title("(b) Coverage vs. leakage")
# (c) trade-off scatter: utility vs privacy leakage
for prof in bu.PROFILES:
    r = prof_df.set_index("profile").loc[prof]
    util = 1 - np.mean([r["ks"], r["tvd"], r["corr_error"], r["cond_error"]])
    axes[2].scatter(r["outlier_leakage"], util, s=140, color=bu.color(prof), label=prof, zorder=3)
    axes[2].annotate(prof, (r["outlier_leakage"], util), xytext=(6, 6), textcoords="offset points")
axes[2].set_xlabel("Outlier / configuration leakage (lower = more private)")
axes[2].set_ylabel("Utility = 1 − mean fidelity error")
axes[2].set_title("(c) Privacy–utility trade-off")
fig.suptitle("Privacy profiles: fidelity vs. disclosure risk (mean ± std over 5 seeds)", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
code(r'''
# Where the trade-off happens: tails of salary and rare city categories.
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
bins = np.histogram_bin_edges(df_src["salary"], bins=50)
axes[0].hist(df_src["salary"] / 1000, bins=bins / 1000, density=True, histtype="step", lw=2, color=bu.color("source"), label="source")
for prof in bu.PROFILES:
    axes[0].hist(pd.DataFrame(prof_syn[prof])["salary"] / 1000, bins=bins / 1000, density=True, histtype="step", lw=1.6,
                 color=bu.color(prof), label=prof)
axes[0].set_yscale("log")
axes[0].set_title("salary distribution (log density): tail clipping")
axes[0].set_xlabel("salary (k)")
axes[0].legend()
q99 = df_src["salary"].quantile(0.99)
tail = {"source": (df_src["salary"] > q99).mean()}
tail.update({p: (pd.DataFrame(prof_syn[p])["salary"] > q99).mean() for p in bu.PROFILES})
axes[1].bar(list(tail), list(tail.values()), color=[bu.color(k) for k in tail])
axes[1].set_title("share of salaries above the source 99% quantile")
city_src = df_src["city"].value_counts(normalize=True)
keys = list(city_src.index)
x = np.arange(len(keys))
axes[2].bar(x - 0.3, city_src.values, 0.2, color=bu.color("source"), label="source")
for i, prof in enumerate(bu.PROFILES):
    vc = pd.DataFrame(prof_syn[prof])["city"].value_counts(normalize=True)
    axes[2].bar(x - 0.1 + 0.2 * i, [vc.get(k, 0) for k in keys], 0.2, color=bu.color(prof), label=prof)
axes[2].set_xticks(x, keys, rotation=40, ha="right", fontsize=8)
axes[2].set_title("city distribution: rare-category suppression")
axes[2].legend(fontsize=8)
fig.tight_layout()
plt.show()

rare = pd.DataFrame({p: pd.Series(pd.DataFrame(prof_syn[p])["city"].value_counts(normalize=True)) for p in bu.PROFILES}).fillna(0)
rare.insert(0, "source", city_src)
display(rare.round(4))
'''),
md(r'''
## 8. Determinism and stateless record-by-ID generation (RQ4)
'''),
code(r'''
from caligo.core.serialization import dumps_model, loads_model
from caligo.core.semantic import email_from_full_name

run_a = generate_dataset(model, GenerationPolicy(seed=7, counts={"records": 2000}))["data"]["records"]
run_b = generate_dataset(model, GenerationPolicy(seed=7, counts={"records": 2000}))["data"]["records"]
run_c = generate_dataset(model, GenerationPolicy(seed=8, counts={"records": 2000}))["data"]["records"]
# Reload the model from its TOML artifact: the artifact alone must reproduce the same data.
reloaded = loads_model(dumps_model(model, "toml"))
run_d = generate_dataset(reloaded, GenerationPolicy(seed=7, counts={"records": 2000}))["data"]["records"]
# Stateless: record i generated on its own equals record i of the batch (any order, any subset).
ids = [1, 2, 17, 500, 1999, 2000]
by_id = [generate_record(model, "records", i, seed=7, parent_counts={"records": 2000}) for i in ids]

det = pd.DataFrame([
    {"check": "same model, seed, config → identical output", "result": run_a == run_b},
    {"check": "different seed → different output", "result": run_a != run_c},
    {"check": "model reloaded from .caligo.toml → identical output",
     "result": run_a == run_d and reloaded.model_digest == model.model_digest},
    {"check": "record-by-ID (stateless) == same record in batch",
     "result": all(by_id[k] == run_a[i - 1] for k, i in enumerate(ids))},
    {"check": "PII protected: portable artifact stores no source full_name / email value",
     "result": not any(n in dumps_model(model, "toml") for n in {r["full_name"] for r in train})
     and all(r["email"].endswith("@synthetic.caligo.local") for r in run_a)},
    {"check": "email consistent with generated full_name",
     "result": all(r["email"] == email_from_full_name(r["full_name"], r["id"]) for r in run_a)},
])
det["status"] = np.where(det["result"], "PASS", "FAIL")
display(det)
assert det["result"].all()
'''),
md(r'''
## 9. Scalability: fit time, generation throughput and artifact size (RQ5)

The specification requires measuring fit time for datasets of different sizes and the number of
records generated per second, and it motivates portable configuration files that separate learning
from generation. Because a portable model stores *parameters* (marginals, CPTs, a correlation
matrix) rather than records, its size should be essentially independent of the number of rows.
'''),
code(r'''
sizes = [1_000, 5_000, 10_000, 50_000, 100_000]
scale_rows = []
for n in sizes:
    data_n = bu.make_workforce_dataset(n, seed=bu.MASTER_SEED + n)
    m_n, t_fit = bu.fit_caligo(data_n, "balanced", model_id=f"scale_{n}")
    _, t_gen = bu.sample_caligo(m_n, n, seed=1)
    scale_rows.append({"rows": n, "fit_time_s": t_fit, "generation_time_s": t_gen,
                       "throughput_rows_per_s": n / t_gen,
                       "artifact_kib": bu.artifact_bytes(m_n) / 1024, "raw_csv_kib": bu.csv_bytes(data_n) / 1024})
scale = pd.DataFrame(scale_rows)
scale["compression_ratio_raw_over_artifact"] = scale["raw_csv_kib"] / scale["artifact_kib"]
display(scale.round(3))
scale.round(4).to_csv(RESULTS / "nb1_scalability.csv", index=False)
'''),
code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(scale["rows"], scale["fit_time_s"], "o-", color=bu.color("caligo"))
axes[0].set_xscale("log"); axes[0].set_xlabel("training rows"); axes[0].set_ylabel("fit time (s)")
axes[0].set_title("(a) Fit time vs. dataset size")
axes[1].plot(scale["rows"], scale["throughput_rows_per_s"], "s-", color=bu.color("balanced"))
axes[1].set_xscale("log"); axes[1].set_xlabel("generated rows"); axes[1].set_ylabel("rows / second")
axes[1].set_ylim(bottom=0)
axes[1].set_title("(b) Generation throughput")
axes[2].plot(scale["rows"], scale["raw_csv_kib"], "o-", color=bu.color("source"), label="raw CSV")
axes[2].plot(scale["rows"], scale["artifact_kib"], "o-", color=bu.color("caligo"), label="portable model (.caligo.toml)")
axes[2].set_xscale("log"); axes[2].set_yscale("log")
axes[2].set_xlabel("rows"); axes[2].set_ylabel("size (KiB, log)")
axes[2].set_title("(c) Artifact size vs. raw data size")
axes[2].legend()
fig.suptitle("Scalability and portability of Caligo", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md(r'''
## 10. Relational integrity and the small lookup-table effect

The built-in demo is a relational dataset: a small `departments` lookup table (6 rows, unique names)
and an `employees` table referencing it. Small tables expose a statistical limitation: when almost
every row is unique, sampling from the learned marginal can repeat or drop lookup values, and
distributional distances on 6 rows have very high sampling variance.
'''),
code(r'''
from caligo.examples.demo_data import build_demo_source_dataset
from caligo.analyzer.learner import learn_portable_model

demo_src = build_demo_source_dataset(2000, seed=9)
demo_model = learn_portable_model(demo_src, model_id="demo_relational")
demo_out = generate_dataset(demo_model, GenerationPolicy(seed=42))["data"]
demo_rep = evaluate_model_and_data(demo_model, synthetic_data=demo_out, source_data=demo_src, seed=42)
per_field = []
for c in demo_rep["cards"]:
    for key in ("per_field", "per_field_tvd"):
        if key == "per_field" and not c["metric"].startswith(("Kolmogorov", "Category")):
            continue
        for f, v in c["details"].get(key, {}).items():
            per_field.append({"metric": c["metric"], "field": f, "value": v})
pf = pd.DataFrame(per_field)
pf["table"] = pf["field"].str.split(".").str[0]
display(pf.pivot_table(index=["table", "field"], columns="metric", values="value").round(3))
display(pd.DataFrame(demo_rep["cards"]).query("category == 'correctness'")[["metric", "value", "threshold", "status"]])

names = pd.DataFrame({"source": pd.Series([r["name"] for r in demo_src["departments"]]).value_counts(),
                      "synthetic": pd.Series([r["name"] for r in demo_out["departments"]]).value_counts()}).fillna(0)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
names.plot.bar(ax=axes[0], color=[bu.color("source"), bu.color("caligo")], rot=30)
axes[0].set_title("departments.name — 6-row lookup table\n(sampled from its marginal → duplicates / omissions)")
emp = pd.DataFrame(demo_src["employees"]); emp_s = pd.DataFrame(demo_out["employees"])
bins = np.histogram_bin_edges(emp["salary"], bins=30)
axes[1].hist(emp["salary"], bins=bins, density=True, alpha=0.55, color=bu.color("source"), label="source")
axes[1].hist(emp_s["salary"], bins=bins, density=True, alpha=0.55, color=bu.color("caligo"), label="synthetic")
axes[1].set_title("employees.salary — 2,000-row fact table")
axes[1].legend()
fig.tight_layout()
plt.show()
'''),
md(r'''
**Interpretation.** Referential integrity and primary-key uniqueness pass, so the relational
*structure* is generated correctly. The failing distributional cards are driven by the 6-row
`departments` lookup table: its `name` column is a set of unique labels rather than a random sample
from a population, so treating it as a categorical distribution is statistically inappropriate.
A practical remedy (future work) is a *lookup-table mode* that copies or enumerates reference rows
instead of resampling them, and reporting distributional metrics only for tables above a minimum size.
'''),
md("## 11. Findings"),
code(r'''
b = prof_df.set_index("profile")
lines = [
    f"- **Fidelity (balanced):** mean KS = {b.loc['balanced','ks']:.3f}, TVD = {b.loc['balanced','tvd']:.3f}, "
    f"correlation error = {b.loc['balanced','corr_error']:.3f}, conditional error = {b.loc['balanced','cond_error']:.3f}, "
    f"coverage = {b.loc['balanced','coverage']:.3f} (holdout, mean over {len(SEEDS)} seeds).",
    f"- **Dependency ablation:** correlation error {abl.iloc[2,0]:.3f} → {abl.iloc[2,1]:.3f} and conditional error "
    f"{abl.iloc[3,0]:.3f} → {abl.iloc[3,1]:.3f} when dependencies are removed.",
    f"- **Privacy:** exact match rate = {b['exact_match'].max():.3f} for all profiles; outlier/config leakage "
    f"{b.loc['fidelity','outlier_leakage']:.3f} (fidelity) → {b.loc['balanced','outlier_leakage']:.3f} (balanced) → "
    f"{b.loc['privacy','outlier_leakage']:.3f} (privacy); coverage {b.loc['fidelity','coverage']:.3f} → "
    f"{b.loc['balanced','coverage']:.3f} → {b.loc['privacy','coverage']:.3f}.",
    "- **Determinism:** all determinism and record-by-ID checks passed.",
    f"- **Scalability:** throughput ≈ {scale['throughput_rows_per_s'].mean():,.0f} rows/s; fit time "
    f"{scale['fit_time_s'].iloc[0]:.2f} s at 1k rows → {scale['fit_time_s'].iloc[-1]:.2f} s at 100k rows; artifact "
    f"≈ {scale['artifact_kib'].mean():.1f} KiB, i.e. {scale['compression_ratio_raw_over_artifact'].iloc[-1]:,.0f}× smaller than the 100k-row CSV.",
]
display(Markdown("\n".join(lines)))
'''),
md(r'''
## 12. Limitations

* The reference data are generated from known processes. This gives full control and offline
  reproducibility, but real organizational data may contain heavier tails, missing values and
  higher-order interactions than simulated here. Notebook 2 adds a second, structurally different table.
* The privacy checks are *empirical* disclosure indicators; they are not a formal differential-privacy guarantee.
* Singling-out is a lightweight, Anonymeter-inspired estimate over up to three categorical quasi-identifiers.
* Timings are wall-clock measurements on a shared CPU machine and vary between runs; throughput is
  measured for the pure-Python record loop of the current engine.
* Small lookup tables (Section 10) are not well described by distributional metrics.
'''),
]

NB2 = [
md(r'''
# Caligo Benchmark 2 — Controlled Comparison with Baseline Synthetic-Data Models

**Caligo — offline-first, deterministic, privacy-aware synthetic data generation**
*Information Systems Engineering final project, Ben-Gurion University of the Negev*

The detailed specification (*מסמך איפיון 10.12*) asks for a direct comparison of Caligo with existing
models, including both **statistical** and **deep-learning** approaches, under identical conditions:

| Model | Role in the comparison (as stated in the specification) |
|---|---|
| **Independent Sampling** | Baseline that samples each variable independently from its marginal; measures the contribution of dependency modelling |
| **Gaussian Copula (SDV)** | Comparison with an existing implementation of a method similar to the one chosen for Caligo |
| **CTGAN** | Neural-network model for complex relationships and distributions in tabular data |
| **TVAE** | Variational autoencoder approach; compared on quality and computational cost |

We additionally include a **row bootstrap** (resampling training records with replacement). It is the
"perfect memorizer": statistically almost ideal, but it republishes real records, which makes the
privacy metrics interpretable.

> The SDV baselines (`sdv`, which includes CTGAN and TVAE through PyTorch) are an **optional**
> benchmark dependency. They are not required by the Caligo package itself, which stays lightweight
> and offline. If `sdv` is not installed, the notebook still runs and compares the remaining methods.
'''),
md(r'''
## 1. Experimental design

* **Datasets.** Two reference tables generated offline from known ground-truth processes:
  *Workforce* (6,000 rows; CPT affinities, conditional salary, copula dependence, rare categories,
  outliers, PII columns) and *Credit applications* (5,000 rows; `education → employment` affinity,
  `employment → income` conditional log-normal, heavy-tailed `debt_ratio`, a rare region, and a
  derived approval flag).
* **Split.** 70 % training / 30 % unseen holdout, identical for all methods.
* **Equal conditions.** Every method is fitted on the same training rows and generates
  `|holdout|` rows. Deep models use the SDV defaults (300 epochs) on CPU.
* **Repetition.** Each stochastic method is run with 3 seeds; we report mean ± standard deviation.
* **Columns.** Identifier and PII columns (`id`, `full_name`, `email`) are excluded from fitting and
  evaluation for all methods, so the comparison concerns the analytical columns.
* **Metrics.** The full PDF metric suite from notebook 1: fidelity against the holdout
  (KS, TVD, correlation error, conditional error, coverage) and privacy against the training set
  (exact match rate, DCR ratio, outlier/configuration leakage, singling-out risk), plus fit time,
  generation throughput and model artifact size.

**Hypotheses.** (H1) Caligo matches or exceeds SDV GaussianCopula on fidelity at lower artifact size.
(H2) Caligo preserves conditional structure (CPT / conditional distributions) better than methods that
model dependence only through a global copula. (H3) Deep models are substantially more expensive to
fit on CPU and do not necessarily improve fidelity at this data scale. (H4) Caligo's privacy profile
reduces leakage relative to unconstrained baselines.
'''),
md("## 2. Setup"),
code(SETUP_IMPORTS + r'''
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
SDV_OK = bu.sdv_available()
if SDV_OK:
    import sdv, torch
    print(f"SDV {sdv.__version__} | torch {torch.__version__} | CUDA available: {torch.cuda.is_available()} (CPU benchmark)")
else:
    print("SDV not installed: SDV baselines will be skipped (optional dependency).")
'''),
code(r'''
DATASETS = {
    "Workforce": {
        "rows": bu.make_workforce_dataset(6000, seed=bu.MASTER_SEED),
        "relations": [("department", "role", "cat"), ("department", "work_mode", "cat"), ("seniority", "salary", "cont")],
    },
    "Credit": {
        "rows": bu.make_credit_dataset(5000, seed=bu.MASTER_SEED + 1),
        "relations": [("education", "employment", "cat"), ("employment", "income", "cont")],
    },
}
for name, ds in DATASETS.items():
    ds["train"], ds["holdout"] = bu.split_train_holdout(ds["rows"], 0.30, seed=bu.MASTER_SEED)
    print(f"{name}: {len(ds['rows'])} rows | train {len(ds['train'])} | holdout {len(ds['holdout'])} | columns {list(ds['rows'][0])}")

SEEDS = [101, 202, 303]
METHODS = ["Independent Sampling", "Bootstrap (rows)", "Caligo"] + (
    ["SDV GaussianCopula", "SDV CTGAN", "SDV TVAE"] if SDV_OK else [])
METHODS
'''),
md(r'''
## 3. Running the benchmark

* **Caligo** — learn with the default `balanced` privacy profile; portable `.caligo.toml` artifact.
* **Independent Sampling** — the same Caligo model with all dependencies removed, so the marginals
  (including privacy handling) are identical and only the dependency structure differs.
* **Bootstrap (rows)** — resample training rows; its "artifact" is the training data itself.
* **SDV GaussianCopula / CTGAN / TVAE** — fitted through a thin wrapper that fixes seeds and forces
  non-numeric columns to be categorical (automatic detection misclassified a column named `city`
  as an address and replaced it with fake values).
'''),
code(r'''
def run_method(method, ds, seed):
    """Fit one method on ds['train'] and sample len(holdout) rows. Returns a result dict."""
    train, n_syn = ds["train"], len(ds["holdout"])
    if method in ("Caligo", "Independent Sampling"):
        model, fit_s = bu.fit_caligo(train, "balanced", model_id="bench_compare")
        if method == "Independent Sampling":
            model = bu.independent_model(model)
        syn, gen_s = bu.sample_caligo(model, n_syn, seed)
        size = bu.artifact_bytes(model)
    elif method == "Bootstrap (rows)":
        fit_s = 0.0
        syn, gen_s = bu.timed(lambda: bu.bootstrap_rows(train, n_syn, seed))
        size = bu.csv_bytes(train)
    else:
        kind = {"SDV GaussianCopula": "gaussian_copula", "SDV CTGAN": "ctgan", "SDV TVAE": "tvae"}[method]
        base = bu.SDVBaseline(kind, seed=seed)
        fit_s = base.fit(train)
        syn, gen_s = base.sample(n_syn, seed)
        size = base.artifact_bytes()
    metrics = bu.evaluate_tables(train, ds["holdout"], syn, ds["relations"])
    return {"fit_time_s": fit_s, "generation_time_s": gen_s, "throughput_rows_per_s": n_syn / max(gen_s, 1e-9),
            "artifact_kib": size / 1024, **metrics}, syn

records, samples = [], {}
for ds_name, ds in DATASETS.items():
    for method in METHODS:
        for seed in SEEDS:
            res, syn = run_method(method, ds, seed)
            records.append({"dataset": ds_name, "method": method, "seed": seed, **res})
            samples.setdefault((ds_name, method), syn)
        print(f"done: {ds_name:10s} {method}")
runs = pd.DataFrame(records)
runs.round(4).to_csv(RESULTS / "nb2_baseline_runs.csv", index=False)
runs.head(6).round(4)
'''),
md("## 4. Results"),
code(r'''
METRIC_COLS = ["ks", "tvd", "corr_error", "cond_error", "coverage", "exact_match", "dcr_ratio",
               "outlier_leakage", "singling_out", "fit_time_s", "throughput_rows_per_s", "artifact_kib"]
agg = runs.groupby(["dataset", "method"])[METRIC_COLS].agg(["mean", "std"])
mean_tbl = runs.groupby(["dataset", "method"])[METRIC_COLS].mean().reset_index()
mean_tbl["method"] = pd.Categorical(mean_tbl["method"], METHODS, ordered=True)
mean_tbl = mean_tbl.sort_values(["dataset", "method"]).reset_index(drop=True)

for ds_name in DATASETS:
    sub = mean_tbl[mean_tbl.dataset == ds_name]
    display(Markdown(f"### {ds_name}: mean over {len(SEEDS)} seeds, ✓/✗ against the PDF thresholds"))
    display(bu.threshold_table(sub, "method"))
    perf = sub[["method", "fit_time_s", "throughput_rows_per_s", "artifact_kib"]].copy()
    perf.columns = ["method", "fit time (s)", "generation throughput (rows/s)", "artifact size (KiB)"]
    display(perf.round(3))
mean_tbl.round(4).to_csv(RESULTS / "nb2_baseline_summary.csv", index=False)
'''),
code(r'''
# Grouped bar charts of fidelity metrics per dataset, with PDF thresholds.
fid = ["ks", "tvd", "corr_error", "cond_error"]
thr = {"ks": 0.10, "tvd": 0.10, "corr_error": 0.10, "cond_error": 0.15}
fig, axes = plt.subplots(len(DATASETS), 1, figsize=(13, 4.2 * len(DATASETS)), squeeze=False)
for ax, ds_name in zip(axes[:, 0], DATASETS):
    x = np.arange(len(fid))
    width = 0.8 / len(METHODS)
    for i, method in enumerate(METHODS):
        m = agg.loc[(ds_name, method)]
        ax.bar(x + (i - (len(METHODS) - 1) / 2) * width, [m[(c, "mean")] for c in fid], width,
               yerr=[m[(c, "std")] for c in fid], capsize=2, color=bu.color(method), label=method)
    for xi, c in enumerate(fid):
        ax.plot([xi - 0.45, xi + 0.45], [thr[c], thr[c]], color="black", ls=":", lw=1.2)
    ax.set_xticks(x, [bu.METRIC_LABELS[c] for c in fid])
    ax.set_ylabel("error (lower is better)")
    ax.set_title(f"{ds_name}: statistical fidelity vs. holdout (dotted = PDF threshold)")
axes[0, 0].legend(ncol=3, fontsize=8)
fig.tight_layout()
plt.show()
'''),
code(r'''
# Radar chart: normalize each metric to a 0..1 score where 1 = best.
def score_frame(ds_name):
    sub = mean_tbl[mean_tbl.dataset == ds_name].set_index("method").loc[METHODS]
    s = pd.DataFrame(index=sub.index)
    for c in ["ks", "tvd", "corr_error", "cond_error"]:
        s[bu.METRIC_LABELS[c]] = (1 - sub[c]).clip(0, 1)
    s["Coverage"] = sub["coverage"].clip(0, 1)
    s["No exact matches"] = 1 - sub["exact_match"]
    s["DCR ratio"] = sub["dcr_ratio"].clip(0, 1)
    s["No leakage"] = 1 - sub["outlier_leakage"]
    lt = np.log10(sub["fit_time_s"].clip(lower=1e-3))
    s["Fit speed"] = 1 - (lt - lt.min()) / max(lt.max() - lt.min(), 1e-9)
    la = np.log10(sub["artifact_kib"])
    s["Compact artifact"] = 1 - (la - la.min()) / max(la.max() - la.min(), 1e-9)
    return s

fig, axes = plt.subplots(1, len(DATASETS), figsize=(7 * len(DATASETS), 6.2), subplot_kw={"projection": "polar"}, squeeze=False)
for ax, ds_name in zip(axes[0], DATASETS):
    s = score_frame(ds_name)
    labels = list(s.columns)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    for method in METHODS:
        vals = s.loc[method].tolist(); vals += vals[:1]
        lw = 2.6 if method == "Caligo" else 1.4
        ax.plot(angles, vals, color=bu.color(method), lw=lw, label=method)
        ax.fill(angles, vals, color=bu.color(method), alpha=0.06)
    ax.set_xticks(angles[:-1], labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(f"{ds_name}: normalized scores (1 = best)", pad=18)
axes[0, -1].legend(loc="upper right", bbox_to_anchor=(1.45, 1.1), fontsize=8)
fig.tight_layout()
plt.show()
'''),
md("### 4.1 Dependence structure: correlations and categorical affinity"),
code(r'''
ds = DATASETS["Workforce"]
cont, _ = bu.infer_columns(ds["train"])
show = [m for m in METHODS if m != "Bootstrap (rows)"]
fig, axes = plt.subplots(2, len(show) + 1, figsize=(3.1 * (len(show) + 1), 6.4))
ref_corr, _ = bu.correlation_matrices(ds["holdout"], ds["holdout"], cont)
panels = [("Holdout", ds["holdout"])] + [(m, samples[("Workforce", m)]) for m in show]
for k, (name, rows) in enumerate(panels):
    _, c = bu.correlation_matrices(rows, rows, cont)
    axes[0, k].imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0, k].set_title(name, fontsize=9)
    d = c - ref_corr
    im = axes[1, k].imshow(d, cmap="PuOr", vmin=-0.4, vmax=0.4)
    err = np.mean(np.abs(d[np.triu_indices(len(cont), 1)]))
    axes[1, k].set_title(f"Δ vs holdout\nmean |Δ| = {err:.3f}", fontsize=9)
    for r_ in range(2):
        axes[r_, k].set_xticks(range(len(cont)), cont, rotation=60, ha="right", fontsize=7)
        axes[r_, k].set_yticks(range(len(cont)), cont if k == 0 else [], fontsize=7)
        axes[r_, k].grid(False)
axes[0, 0].set_ylabel("correlation")
axes[1, 0].set_ylabel("difference")
fig.suptitle("Workforce: Pearson correlation matrices (top) and differences to the holdout (bottom)", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
code(r'''
parent, target = "department", "role"
ref = pd.crosstab(pd.Series([r[parent] for r in ds["holdout"]]), pd.Series([r[target] for r in ds["holdout"]]), normalize="index")
fig, axes = plt.subplots(1, len(show) + 1, figsize=(3.2 * (len(show) + 1), 3.6))
for k, (name, rows) in enumerate(panels):
    mat = pd.crosstab(pd.Series([r.get(parent) for r in rows]), pd.Series([r.get(target) for r in rows]), normalize="index")
    mat = mat.reindex(index=ref.index, columns=ref.columns).fillna(0)
    axes[k].imshow(mat.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    err = bu.conditional_errors(ds["holdout"], rows, [(parent, target, "cat")]).get(f"{parent}->{target}", np.nan)
    axes[k].set_title(f"{name}\ncond. TVD = {err:.3f}", fontsize=9)
    axes[k].set_xticks(range(mat.shape[1]), mat.columns, rotation=45, ha="right", fontsize=7)
    axes[k].set_yticks(range(mat.shape[0]), mat.index if k == 0 else [], fontsize=7)
    axes[k].grid(False)
fig.suptitle(f"Workforce: categorical affinity P({target} | {parent})", fontweight="bold")
fig.tight_layout()
plt.show()
'''),
md("### 4.2 Privacy, computational cost and artifact size"),
code(r'''
fig, axes = plt.subplots(len(DATASETS), 4, figsize=(17, 3.8 * len(DATASETS)), squeeze=False)
for row, ds_name in enumerate(DATASETS):
    sub = mean_tbl[mean_tbl.dataset == ds_name].set_index("method").loc[METHODS]
    cols = [bu.color(m) for m in METHODS]
    short = [m.replace("SDV ", "SDV\n").replace(" (rows)", "\n(rows)").replace(" Sampling", "\nSampling") for m in METHODS]
    axes[row, 0].bar(short, sub["exact_match"], color=cols)
    axes[row, 0].set_title(f"{ds_name}: exact match rate (= 0)")
    axes[row, 1].bar(short, sub["outlier_leakage"], color=cols)
    axes[row, 1].set_title("outlier / configuration leakage (= 0)")
    axes[row, 2].bar(short, sub["fit_time_s"], color=cols)
    axes[row, 2].set_yscale("symlog", linthresh=0.1)
    axes[row, 2].set_title("fit time (s, symlog)")
    axes[row, 3].bar(short, sub["artifact_kib"], color=cols)
    axes[row, 3].set_yscale("log")
    axes[row, 3].set_title("model artifact size (KiB, log)")
    for ax in axes[row]:
        ax.tick_params(axis="x", labelsize=7)
fig.tight_layout()
plt.show()
'''),
code(r'''
# Privacy-utility plane: utility = 1 - mean fidelity error; privacy loss = exact matches + leakage.
fig, axes = plt.subplots(1, len(DATASETS), figsize=(7 * len(DATASETS), 4.6), squeeze=False)
for ax, ds_name in zip(axes[0], DATASETS):
    sub = mean_tbl[mean_tbl.dataset == ds_name].set_index("method").loc[METHODS]
    for method in METHODS:
        r = sub.loc[method]
        util = 1 - np.mean([r["ks"], r["tvd"], r["corr_error"], r["cond_error"]])
        loss = r["exact_match"] + r["outlier_leakage"]
        ax.scatter(loss, util, s=150 if method == "Caligo" else 90, color=bu.color(method), zorder=3,
                   marker="*" if method == "Caligo" else "o")
        ax.annotate(method, (loss, util), xytext=(6, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("privacy loss = exact match rate + outlier/config leakage  (← more private)")
    ax.set_ylabel("utility = 1 − mean fidelity error  (better ↑)")
    ax.set_title(f"{ds_name}: privacy–utility plane")
fig.tight_layout()
plt.show()
'''),
md("## 5. Findings"),
code(r'''
lines = []
for ds_name in DATASETS:
    sub = mean_tbl[mean_tbl.dataset == ds_name].set_index("method")
    c = sub.loc["Caligo"]
    lines.append(f"**{ds_name}** — Caligo: KS {c['ks']:.3f}, TVD {c['tvd']:.3f}, corr. error {c['corr_error']:.3f}, "
                 f"cond. error {c['cond_error']:.3f}, coverage {c['coverage']:.3f}, exact matches {c['exact_match']:.3f}, "
                 f"leakage {c['outlier_leakage']:.3f}, fit {c['fit_time_s']:.2f} s, artifact {c['artifact_kib']:.1f} KiB.")
    for m in METHODS:
        if m == "Caligo":
            continue
        r = sub.loc[m]
        lines.append(f"- {m}: KS {r['ks']:.3f}, TVD {r['tvd']:.3f}, corr. error {r['corr_error']:.3f}, "
                     f"cond. error {r['cond_error']:.3f}, coverage {r['coverage']:.3f}, exact matches {r['exact_match']:.3f}, "
                     f"leakage {r['outlier_leakage']:.3f}, fit {r['fit_time_s']:.2f} s, artifact {r['artifact_kib']:.1f} KiB.")
    lines.append("")
display(Markdown("\n".join(lines)))
'''),
md(r'''
## 6. Discussion and limitations

* **Independent Sampling** reproduces marginals but not joint structure, which confirms that
  dependency modelling is necessary for correlation and conditional fidelity.
* **Bootstrap** reproduces the training distribution closely but republishes real records
  (exact match rate ≈ 1) and needs the full training data as its "model"; it is not a privacy-preserving
  or portable solution.
* **SDV GaussianCopula** is the closest methodological relative of Caligo. Differences come mainly
  from Caligo's explicit CPT and conditional-distribution components for categorical and mixed
  relationships, and from Caligo's privacy profile.
* **Deep models (CTGAN, TVAE)** are trained with default settings on CPU. Their quality can improve
  with longer training or tuning, so their results should be read as *default-configuration* baselines.
* Artifact sizes are not perfectly comparable: Caligo stores a human-readable TOML parameter file,
  while SDV artifacts are pickled Python objects that also contain preprocessing metadata.
* Timings are wall-clock measurements on a shared CPU machine.
* Both datasets are simulated from known processes to keep the benchmark offline and reproducible;
  public SDGym datasets (Adult, Insurance, Covtype) are a natural extension when network access and
  data licensing are acceptable.
'''),
]

if __name__ == "__main__":
    write_notebook(HERE / "01_caligo_fidelity_privacy_benchmarks.ipynb", NB1)
    write_notebook(HERE / "02_baseline_comparison.ipynb", NB2)
