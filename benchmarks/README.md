# Caligo Benchmarks

Academic benchmark notebooks for the Caligo synthetic-data engine, following the evaluation
section of the detailed specification (*מסמך איפיון 10.12*) and revised after peer review.

## Contents

| File | Purpose |
|---|---|
| `01_caligo_fidelity_privacy_benchmarks.ipynb` | Core statistical fidelity, paired 5-split dependency ablation (with per-group counts), full-reference + equal-size DCR calibration, privacy–utility trade-off (`fidelity` / `balanced` / `privacy`), separate output-attack vs. TOML-artifact disclosure audits, cross-process random-order 2,000-ID determinism, scalability & peak memory (1k → 100k rows), and the 6-row lookup-table effect. |
| `02_baseline_comparison.ipynb` | Controlled 3-split paired comparison across **four** datasets (Workforce, Credit, frozen public UCI **Adult** and **Covtype**) against Independent Sampling, row bootstrap, SDV GaussianCopula, SDV CTGAN (300 epochs, CPU), and SDV TVAE (300 epochs, CPU), including P0.3 hash verification, P0.2 missing-support flags, and P1.3 business-rule utility. |
| `03_privacy_evaluation.ipynb` | Table and portable-model attacks, matched controls, Adult income repeats and exploratory CPT proxy. |
| `anonymeter_bridge.py`, `_anonymeter_worker.py` | Isolated, version-specific adapter for Anonymeter 1.1.0. |
| `check_privacy.py`, `verify_results.py` | Regression probes and release consistency checks. |
| `bench_utils.py` | Shared dataset generators/loaders, PDF metric implementations, pairwise missing-value correlations, reference-fixed conditional errors, full + equal-size DCR, and legacy singling-out diagnostics. |
| `data/` | Frozen 5,000-row public UCI `adult_5000.csv` and `covtype_5000.csv` with `MANIFEST.json` (SHA-256 checksums and exact preprocessing rules). |
| `build_notebooks.py` | Regenerates all three notebooks with `build_nb3.py` from readable Python cell definitions. |
| `requirements-benchmarks.txt` | Optional dependencies for running the notebooks. |
| `results/` | CSV tables written by the executed notebooks. |

## Reading the results

Read [the Round 3 response](PEER_REVIEW_R3_RESPONSE.md) for findings and limitations.
The fidelity TOML exposes a planted salary bound. Reserve it for trusted recipients.
No profile has a formal privacy guarantee. Tables and exported models have different risks.

- NB1 and NB2 report a legacy singling-out diagnostic. See NB3 for attack sensitivity.
- NB2 counts joint utility passes per split. Compare conditional error with support bounds.
  Exact overlap on Adult needs the natural holdout baseline. Exact matches alone cannot
  establish or exclude memorization by TVAE or any other model.
- Only full DCR carries the 0.90 rule. A matched median may miss partial copying.
- NB3 records raw rates, per-run intervals, weak baselines and matched controls. Use split
  zero for comparisons with neural attacks. The 1,000-target income repeats reuse each fit.
- The timing comparison in `opt_regression_comparison.csv` is historical. CPU, thread count
  and concurrent load affect timings. The saved replay used cached 300-epoch CPU draws
  shared by NB2 and NB3. The notebooks also run independently without a cache.

## Replay from the repository root

Use Python 3.12. The second environment keeps the NumPy 1.x dependency isolated.
The public snapshots are local. After installation all analyses run offline.
To verify the downloaded files without running models, run `python verify_results.py`
from inside the extracted benchmarks directory before rebuilding anything.

```bash
python3.12 -m venv .venv
python3.12 -m venv .venv-anonymeter
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ./backend -r backend/requirements.txt -r benchmarks/requirements-benchmarks.txt
.venv-anonymeter/bin/python -m pip install -r benchmarks/requirements-anonymeter.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2
.venv-anonymeter/bin/python benchmarks/check_privacy.py
python benchmarks/build_notebooks.py
for nb in benchmarks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 "$nb" || exit 1
done
python benchmarks/verify_results.py --refresh "$(git rev-parse HEAD)"
python benchmarks/verify_results.py
```

The bridge recognizes Windows and POSIX virtual environments. Set
`CALIGO_ANONYMETER_PYTHON` to an absolute interpreter path for a different location.
Use LF endings. The verifier checks raw bytes and matches the generated cells to their
builders on refresh. Wall times, notebook metadata and platform-dependent numeric output
can change on replay. Retain the original manifest when comparing two runs.
