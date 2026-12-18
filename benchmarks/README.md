# Caligo Benchmarks

Academic benchmark notebooks for the Caligo synthetic-data engine, following the evaluation
section of the detailed specification (*מסמך איפיון 10.12*): statistical fidelity, privacy,
correctness/performance, the privacy–utility trade-off, and comparison with existing models.

## Contents

| File | Purpose |
|---|---|
| `01_caligo_fidelity_privacy_benchmarks.ipynb` | Fidelity of marginals and of the three relationship types (Gaussian Copula, CPT affinity, conditional distributions), dependency ablation, privacy–utility trade-off across `fidelity` / `balanced` / `privacy`, determinism and stateless record-by-ID generation, scalability (1k → 100k rows), artifact size vs. raw data, and the small lookup-table effect. |
| `02_baseline_comparison.ipynb` | Controlled comparison on two datasets (Workforce, Credit) against Independent Sampling, row bootstrap, SDV GaussianCopula, SDV CTGAN and SDV TVAE, using the same splits, metrics and seeds. |
| `bench_utils.py` | Shared deterministic dataset generators, metric implementations (PDF definitions and thresholds) and plotting style. |
| `build_notebooks.py` | Regenerates the unexecuted notebooks from readable Python cell definitions. |
| `requirements-benchmarks.txt` | Optional dependencies for running the notebooks. |
| `results/` | CSV tables written by the executed notebooks. |

## Running

```bash
cd /workspace/Caligo
uv pip install --python .venv/bin/python -r benchmarks/requirements-benchmarks.txt   # or: pip install -r ...
cd benchmarks
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_caligo_fidelity_privacy_benchmarks.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_baseline_comparison.ipynb
```

Everything runs **offline**: reference datasets are generated inside the notebooks from known
ground-truth processes with fixed seeds. `sdv` is optional; without it, notebook 02 still compares
Caligo with Independent Sampling and bootstrap. On this CPU machine notebook 01 takes about
30 s and notebook 02 about 5–8 min (CTGAN/TVAE, 300 default epochs, 3 seeds, 2 datasets).

## Protocol

* 70 % training / 30 % unseen holdout split. Models are learned on the training set only.
* Fidelity is measured against the **holdout** set; privacy checks compare synthetic records with the
  **training** records and use the holdout as the control group (DCR ratio, singling-out).
* Identifier / PII columns are excluded from the comparison metrics for all methods.
* Notebook 01 averages over 5 generation seeds; notebook 02 over 3 seeds per method.

## Key findings (from the executed notebooks)

* **Fidelity (balanced profile, Workforce, holdout):** KS ≈ 0.053, TVD ≈ 0.025, correlation error ≈ 0.029,
  conditional error ≈ 0.061, coverage ≈ 0.971 — all within the PDF thresholds.
* **Dependencies matter:** removing dependencies raises correlation error from ≈ 0.04 to ≈ 0.16 and
  conditional error from ≈ 0.06 to ≈ 0.33.
* **Privacy–utility trade-off:** exact match rate is 0 for all profiles. Outlier/configuration leakage
  drops from ≈ 0.31 (`fidelity`) to 0 (`balanced`, `privacy`); the `privacy` profile pays with lower
  coverage (≈ 0.65) and KS slightly above 0.10 because of aggressive tail clipping and rare-category suppression.
  `balanced` is the best compromise.
* **Determinism:** repeated runs, reload from `.caligo.toml`, and stateless record-by-ID generation are identical.
* **Scalability:** fit ≈ 0.09 s (1k rows) → ≈ 2.8 s (100k rows); throughput ≈ 4,500 rows/s; the TOML
  artifact stays ≈ 13.6 KiB, about 850× smaller than the 100k-row CSV.
* **Baselines:** Caligo is the only non-memorizing method that meets all fidelity thresholds on both datasets.
  SDV GaussianCopula matches marginal fidelity and correlations but misses conditional structure
  (conditional error ≈ 0.33 vs ≈ 0.065 on Workforce). CTGAN and TVAE (default settings, CPU) exceed several
  thresholds. All SDV baselines reproduce some extreme values / rare combinations (leakage 0.20–0.67).
  Caligo fits in ≈ 0.2–0.3 s versus ≈ 0.6–0.7 s (SDV GaussianCopula), ≈ 14–17 s (TVAE) and ≈ 44–55 s (CTGAN),
  and its artifact (≈ 12–14 KiB) is ≈ 10× smaller than SDV GaussianCopula's.
* **Where Caligo is weaker:** generation throughput (≈ 4.7k–5.4k rows/s) is below SDV's vectorized samplers
  (≈ 32k–45k rows/s), so the PDF target "not slower than SDV Gaussian Copula" is not met for generation.
  On the Credit dataset Caligo (balanced) shows residual rare-combination leakage (≈ 0.12) and a borderline
  singling-out estimate (≈ 0.056).
* **Small lookup tables:** the 6-row `departments` demo table is resampled from its marginal, producing
  duplicate/missing labels and failing distributional cards, while relational integrity still passes.
