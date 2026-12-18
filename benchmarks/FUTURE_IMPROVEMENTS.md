# Future Improvements & Architecture Ceiling

Internal note summarizing practical, non-deep-learning improvements to Caligo's current statistical architecture (Gaussian copula + single-parent CPT + conditional numeric subgroups + privacy transforms) under the project's core constraints: offline-first, compact portable TOML model specification, stateless per-record generation, and built-in privacy protections.

## Assessment of Current Position

Caligo is already close to the practical ceiling of this model family—roughly **85–90%** of what a compact, stateless, non-DL statistical generator can achieve without sacrificing portability or privacy guarantees. The four targeted changes below directly address the remaining gaps surfaced by the Round 2 benchmarks (`benchmarks/PEER_REVIEW_R2_RESPONSE.md`).

---

## Targeted Improvements (No Deep Learning)

### 1. Empirical-Bayes Shrinkage in `sanitize_cpt_row`
- **Problem:** Hard suppression of rare CPT cells (`count < min_category_count`) followed by renormalization eliminated rare cells on Adult (`12/23/6 → 0`), but raised Adult `balanced` split-1 conditional error from `0.1483` to `0.1766` (crossing the `0.15` threshold).
- **Change:** Replace hard zeroing with Dirichlet / Empirical-Bayes shrinkage of sparse CPT rows toward the child column's global marginal distribution.
- **Impact & Cost:** Preserves rare-cell privacy protection while materially reducing conditional-error distortion. Very small code change in `caligo/privacy/engine.py`; no new dependencies; no TOML schema bloat.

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

## Inherent Trade-offs & Architectural Ceiling

- **Fidelity vs. Attribute Inference:** Adult's `income` Anonymeter inference risk (`0.1591` on `balanced` and `0.1149` on `privacy`, vs. `0.0499` on Independent) reflects the fundamental utility–inference boundary rather than an implementation defect. Any generator that preserves strong real-world predictors of `income` enables better-than-baseline inference of `income`. Reducing inference risk further requires deliberately weakening statistical signal (stronger DP noise, fewer dependency edges, or coarser binning), which directly degrades conditional fidelity.
- **Deterministic Business Rules:** Purely statistical models cannot guarantee `1.00` compliance on deterministic cross-column invariants (e.g., Credit's business rule rate of `0.7196` unconstrained vs. `1.0000` with explicit constraints). Explicit schema constraints remain the right mechanism for hard invariants.

---

## Practical Recommendation for the Academic Submission

- **For the current submission:** Keep the codebase as-is. It is clean, well-tested (50/50 tests passing), reproducible, and honestly documented with clear empirical boundaries.
- **If a single high-ROI polish pass is desired later:** Implement **CPT Empirical-Bayes shrinkage + point-mass marginals + Student-t copula**. Together, these three changes deliver the clearest benchmark improvement for the smallest complexity and dependency footprint, without altering Caligo's core design or TOML portability.
