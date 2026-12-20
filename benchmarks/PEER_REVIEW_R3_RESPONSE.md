# Caligo benchmark review · Round 3

Scope is limited to the benchmark suite. The engine at `3559a0e` is unchanged. All data
are simulated or frozen public snapshots. The R2 response and the optimization comparison
remain historical records. This replay uses Python 3.12, CPU PyTorch, and the isolated
Anonymeter versions recorded in the manifest.

## P0 · Measurement and disclosure

**A — Threat models.** A table recipient sees one release. An artifact recipient can
inspect the serialized parameters and sample repeatedly. These experiments provide
empirical evidence under those conditions. No differential privacy guarantee follows.

**B1 — Query budget.** Count predicates before filtering for hits. Adult bootstrap produced
47, 45 and 54 univariate queries out of 200. Both matched arms and the random comparator
use the realized denominator. Zero predicates yield no estimate. Report query yield separately.

**B2 — Size correction.** A zero-match and an all-match predicate should yield zero
singletons. The version-specific adapter checks match counts and samples equal numbers
of unique reference rows after deduplication. This changes the estimand and can reduce
power because some training records are omitted. Full raw hits and fractional legacy
corrections with their old risk intervals are retained solely for diagnosis. The upstream
package was left unchanged.

**B3 — Inference.** Pair the two naive draws by position, preserving random draw order.
Save the old missing predictions and baseline hits for comparison. Main and control
predictions remain Anonymeter's. Changing the comparator affects attack validity flags
without directly changing residual risk. Regression uses the library's 5% tolerance.

**C — Attack sensitivity.** Keep legacy diagnostic warnings separate from primary warnings, flag
main rates at or below baseline, and abort on worker errors. Each linkability view now has both k values with seeded
random links. Under known inclusion on Adult, 0/6 comparisons separated at k=1 and
5/6 at k=5. Even copying every target can yield a weak signal. Workforce controls
are specific to split 0. Credit and Covtype lack positive controls. Intervals belong
to individual runs. Compare neural methods only on split 0.

**Adult income.** For balanced, split 2, the 200-target residual risk was 0.2261.
The mean across three paired 1,000-target runs on that release was 0.0418. Corresponding
1,000-target means for splits 0 and 1 were 0.0000 and 0.0383. Training accuracy on
split 2 averaged 72.1% against 76.5% for the majority predictor. Target selection
matters. This comparison also changes budget and cannot explain the R2 signal
causally. Per-class counts, balanced accuracy and content-sensitive target hashes are
in the income CSV. Across all datasets 232 of 640 main evaluations did no better than
random baseline in this replay. Treat those results as inconclusive. Singling-out
counts vary across processes despite fixed seeds because Anonymeter enumerates unordered
Polars unique values and groups; legacy size correction uses unseeded subsamples.
The inference and linkability counts and all control sensitivity flags were unchanged.

**D — DCR.** Keep 0.90 on full DCR only. NB3 reports five matched subsamples and
a 50/50 check. The 70/30 split-0 diagnostics use the identical releases as NB2 and NB3,
with sample hashes recorded. NB2 reports exact overlap alongside natural duplicates
on each split.
At 30% copying, matched DCR averaged 0.9422. At zero copying the independent
control failed the full criterion (0.8487). Neither a low ratio nor exact matches alone identify memorization.

**E — Portable artifacts.** The parsed fidelity TOML disclosed both planted
upper bounds verbatim (salary 9,876,543.21 and age 99). Neither exact value occurred
in either 100,000-row draw. Absence from those samples cannot protect an artifact
recipient. Restrict fidelity exports to trusted recipients until this is mitigated.
The other two profiles did not expose these exact bounds in this experiment.

Replace the confounded Operations–Developer and Finance probes with QA–Analyst.
Both marginal labels survived and the expected dependency was learned in all 17 arms.
The cell was absent below each profile threshold and present at k = 2, 5 and 10,
respectively. Each 50-row positive control retained the cell. The CSV includes recovery
in 10,000 generated records per arm.

**F — Exploratory proxy.** On reused Adult split 1 the reconstructed raw CPTs
contained 12, 23 and 6 rare cells across fidelity, balanced and privacy. All three
fitted counterparts contained zero. Balanced conditional error rose from 0.1483 to
0.1766, with missing groups in both arms. Compare classification attacks separately
in `nb3_cpt_inference.csv`. The proxy changes suppression and perturbation together
and cannot identify either the historical engine or a causal privacy improvement. The arms
use the same fit and seed but different model digests, and hence unpaired generation
streams; differences in utility include sampling variation.

**G — Support.** Eligible groups come from the reference. Report bounds for missing
groups and require full support for a joint utility pass. Bounds are sensitivity analyses,
not confidence intervals. Three overlapping splits do not quantify population uncertainty.
Balanced Caligo passes all five utility criteria on 2/3 Workforce splits and
3/3 Credit splits. On Adult and Covtype it passes 0/3. On Workforce split 2,
Eilat has 83 training rows and no generated rows.

**H — Replay.** The manifest hashes the exact builders, adapter, input files, notebooks
and tables. The verifier checks LF-sensitive hashes, exact evaluation identities, and
shared release IDs, including Adult repeats and DCR diagnostics. Run it against an
extracted archive before regenerating files. Automated checks are local
to benchmarks. No repository-wide CI changes were made.

## P1–P2 · Utility and reproducibility

**A–C.** Retain the Workforce negative control and indirect relationship. Report Eilat
counts and Adult per-column fits. Distinct hashes only demonstrate different draws.
The balanced model is fitted separately with the same seeds in NB2 and NB3, and
Independent uses that fit in each notebook. For this run the notebooks used in-process
IPython. Deep release samples and original timings were cached by ordered training data,
method and seeds. The six Workforce fits ran concurrently in the first session.
The other 18 ran serially. Compare timing descriptively. The historical optimization
experiment crossed the Covtype conditional-error threshold while support already failed.

**D — Credit.** On split 0, same-fit, same-seed draws of 1,500 records differ in model digest and
hence PRNG stream. They are unpaired, so the comparison is descriptive and includes
sampling variation. Observed compliance rose from 71% to 100%. KS rose from 0.0431 to 0.0567, TVD fell from 0.0223 to 0.0135,
correlation error rose from 0.0724 to 0.0831 and conditional error from 0.0885
to 0.1192. Coverage stayed at 0.9834 with complete support. Observed throughput
fell from 224,113 to 53,372 rows/s in this single comparison.

**P2.** Retain the separate traced peak and post-generation RSS labels. The
`FUTURE_IMPROVEMENTS.md` proposals remain hypotheses. The experiments do not measure
a performance ceiling.
