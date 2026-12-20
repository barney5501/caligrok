# Future Improvements

Internal note summarizing practical, non-deep-learning improvements to Caligo's current statistical architecture (Gaussian copula + single-parent CPT + conditional numeric subgroups + privacy transforms) under the project's core constraints: offline-first, compact portable TOML model specification, stateless per-record generation, and built-in privacy protections.

## Assessment of Current Position

These are untested hypotheses motivated by Round 2. The benchmarks do not measure an architecture ceiling. Re-evaluate utility and disclosure together before adopting any change.

---

## Targeted Improvements (No Deep Learning)

### 1. Empirical-Bayes Shrinkage in `sanitize_cpt_row`
- **Problem:** In the R2 comparison against reconstructed CPTs, the fitted models contained fewer rare cells on Adult (`12/23/6 → 0`), and had higher Adult `balanced` split-1 conditional error, moving from `0.1483` to `0.1766` (crossing the `0.15` threshold).
- **Change:** Replace hard zeroing with Dirichlet / Empirical-Bayes shrinkage of sparse CPT rows toward the child column's global marginal distribution.
- **Impact & Cost:** Test whether shrinkage improves conditional error without increasing disclosure. Very small code change in `caligo/privacy/engine.py`; no new dependencies; no TOML schema bloat.

### 2. Explicit Point-Mass Handling for Zero-Inflated Numeric Columns
- **Problem:** Heavily point-massed numeric columns such as Adult's `capital_gain` (predominantly exact `0` plus a heavy positive tail) degrade both histogram binning and Gaussian copula rank transforms.
- **Change:** Detect dominant exact point-mass values (e.g., `0`), store their marginal mass probability in the TOML column spec, and fit the histogram and copula exclusively on the continuous non-mass tail.
- **Impact & Cost:** Improves univariate KS / Wasserstein distance and tail calibration with negligible TOML overhead and no new dependencies.

### 3. Student-t Copula (or Vine Copulas via `pyvinecopulib`)
- **Problem:** A Gaussian copula assumes zero tail dependence and symmetric correlation structure, under-capturing extreme co-movements on skewed datasets (Covtype, Credit).
- **Change:**
  - *Lightweight option:* Estimate a single degrees-of-freedom parameter (`df`) to generalize the Gaussian copula to a Student-t copula.
  - *Full option:* Adopt vine copulas via `pyvinecopulib` for asymmetric and non-monotonic multivariate numeric joints.
- **Impact & Cost:** Student-t gives most of the tail-dependence gain with minimal code and a single extra scalar in TOML. Full vine copulas offer higher joint fidelity at the cost of a heavier C++ dependency and a less human-readable TOML artifact.

### 4. Bounded Depth-2 Bayesian Network (Max 2 Parents)
- **Problem:** Single-parent CPTs and single-parent conditional numeric subgroups cannot represent three-way interactions (including interactions conditioned on binned numeric parents).
- **Change:** Extend structure learning to a bounded depth-2 DAG (maximum 2 parents per node, selected via mutual information / PrivBayes-style scoring), either hand-rolled (~150 lines) or backed by `pgmpy`.
- **Impact & Cost:** Largest remaining lever for joint fidelity and downstream ML utility. **Trade-off:** CPT tables grow multiplicatively with parent cardinality, increasing TOML size and producing more sparse cells that require stronger privacy smoothing.

---

## Open questions

- **Adult income.** Compare the original and repeated target samples in
  `nb3_adult_income.csv`. A train–control gap can coexist with weak prediction
  relative to the majority class. Its cause remains open. Test on fresh fits and
  untouched data before attributing it to model structure or target selection.
- **Credit approval.** Split 0 reaches complete compliance with a constraint.
  Measure the utility and throughput cost across more releases before generalizing.
- **Artifact privacy.** Test mitigation of verbatim numeric bounds before sharing
  fidelity artifacts outside a trusted environment.
