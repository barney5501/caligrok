# Caligo Benchmarks

Academic benchmark notebooks for the Caligo synthetic-data engine, following the evaluation
section of the detailed specification (*מסמך איפיון 10.12*) and revised after peer review.

## Contents

| File | Purpose |
|---|---|
| `01_caligo_fidelity_privacy_benchmarks.ipynb` | Core statistical fidelity, paired 5-split dependency ablation (with per-group counts), full-reference + equal-size DCR calibration, privacy–utility trade-off (`fidelity` / `balanced` / `privacy`), separate output-attack vs. TOML-artifact disclosure audits, cross-process random-order 2,000-ID determinism, scalability & peak memory (1k → 100k rows), and the 6-row lookup-table effect. |
| `02_baseline_comparison.ipynb` | Controlled 3-split paired comparison across **four** datasets (Workforce, Credit, frozen public UCI **Adult** and **Covtype**) against Independent Sampling, row bootstrap, SDV GaussianCopula, SDV CTGAN (300 epochs, CPU), and SDV TVAE (300 epochs, CPU), including P0.3 hash verification, P0.2 missing-support flags, and P1.3 business-rule utility. |
| `bench_utils.py` | Shared dataset generators/loaders, PDF metric implementations, pairwise missing-value correlations, reference-fixed conditional errors, full + equal-size DCR, and Anonymeter-style attack evaluators. |
| `data/` | Frozen 5,000-row public UCI `adult_5000.csv` and `covtype_5000.csv` with `MANIFEST.json` (SHA-256 checksums and exact preprocessing rules). |
| `build_notebooks.py` | Regenerates both notebooks from readable Python cell definitions. |
| `requirements-benchmarks.txt` | Optional dependencies for running the notebooks. |
| `results/` | CSV tables written by the executed notebooks. |

## Running

```bash
cd /workspace/Caligo
uv pip install --python .venv/bin/python -r benchmarks/requirements-benchmarks.txt
cd benchmarks
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_caligo_fidelity_privacy_benchmarks.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_baseline_comparison.ipynb
```

Everything runs **100% offline** (public datasets are frozen in `benchmarks/data/` with SHA-256 verification).

## Headline findings (revised after peer review)

* **Dependency ablation (Workforce, 5 paired splits):** removing dependencies raises correlation error and conditional error sharply while marginal KS/TVD stay nearly unchanged.
* **DCR calibration (P0.1):** with full-reference `cdist`, Bootstrap yields exact `DCR = 0.0`. On 70/30 splits, reference-size asymmetry depresses full-reference DCR to ≈ 0.80–0.85 even for independent ground-truth draws; equal-size calibration ($n = n_{\text{holdout}}$) centers non-memorizing models at ≈ 1.00 and exposes TVAE memorization on Adult (`equal_size_ratio = 0.597`, `exact_match = 0.066`).
* **Public datasets (P0.4) — nuanced picture:**
  * On **Covtype**, Caligo achieves KS 0.043, TVD 0.039, correlation error 0.073, conditional error 0.146 (vs. SDV GaussianCopula 0.445), and 0.0 outlier leakage (vs. SDV 0.46–0.61), while suppressing rare `cover_type` classes (< 2%).
  * On **Adult**, zero-inflated `capital_gain` hurts both Caligo (KS 0.294) and SDV GaussianCopula (KS 0.296); CTGAN (KS 0.176, conditional error 0.099) and TVAE (KS 0.191) handle the point-mass continuous column better at 300 CPU epochs, though CTGAN takes ~49 s to fit and leaks 0.356 outliers.
* **Business rules (P1.3):** without explicit constraints in Learn mode, Caligo matches Workforce `experience <= age - 18` at 99.8% but Credit's conjunctive approval rule at only 70.3% (TVAE 85.4%, SDV GaussianCopula 64.4%), underscoring the need for declarative constraints when deterministic rules matter.
* **Operational trade-off:** Caligo fits in 0.17–0.27 s (vs. 0.60–0.84 s SDV GaussianCopula, 13–17 s TVAE, 43–54 s CTGAN) with 12–25 KiB TOML parameter files, but its per-record Python generator (~4.4k–5.5k rows/s) is slower than SDV's vectorized samplers (~20k–40k rows/s).
