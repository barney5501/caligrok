# Caligo — Response to the Consolidated Round 2 Peer Review

*Caligo benchmark suite, Round 2 revision. All numbers below are quoted from the saved files in
`benchmarks/results/`; environment, commit and checksum details are in
`benchmarks/results/reproducibility_manifest.json`.*

Commits:
- Reviewed revision (pre-optimization): `5c84d29`
- Performance-optimized engine: `92ee579`
- Round 2 engine + evaluation harness changes: `97c18f9`
- Notebooks, clean results, manifest and this response: the commit that adds this file (see `git log`).

Executed notebooks (0 error outputs, every code cell executed):
`01_caligo_fidelity_privacy_benchmarks.ipynb` (19 cells), `02_baseline_comparison.ipynb` (18 cells),
`03_privacy_evaluation.ipynb` (13 cells, new).

---

## Executive Summary

**What was done.** We added a dedicated privacy evaluation (`benchmarks/03_privacy_evaluation.ipynb`)
that runs the real **Anonymeter 1.1.0** library (isolated `.venv-anonymeter`, Python 3.11.18) through
`benchmarks/anonymeter_bridge.py`. It covers singling out (univariate and multivariate), two
linkability views at k=1 and k=5, and one categorical plus one numeric inference target per dataset.
It runs on all four datasets, all three Caligo profiles, and the baselines, for 480 attacks in
total, each with 200 requested and 200 effective attacks. We validated each attacker first on
controlled partial-copy releases (0%, 10%, 30%, 100%). We also added calibrated DCR diagnostics, a
planted-record TOML audit, [0, 1] sensitivity bounds for missing conditional groups, and the
per-group, Eilat, Adult per-column and leakage-detail exports.

**Key outcomes.**
- **Attack validity:** all six attackers separated the 100%-copy positive control from the 0%-copy
  negative control (non-overlapping 95% risk CIs), so none is flagged inconclusive. Sensitivity to
  *partial* copying is limited, though. At 10% copying, only univariate singling out separates
  clearly.
- **Table-release attacks:** Bootstrap (full row copying) shows high risk on every dataset, for
  example Workforce univariate singling out 0.8929 and Credit univariate singling out 0.7307. Caligo
  balanced risks are much lower, mostly ≤ 0.075. The clear exception is **Adult categorical
  inference (income): 0.1591** for Caligo balanced, compared with 0.0499 for Independent Sampling
  and 0.0810 for SDV GaussianCopula. This is a genuine unfavorable finding.
- **TOML release:** in the **fidelity** profile, a planted extreme salary (9876543.21) is stored
  **verbatim** in the TOML (`extreme_sal_verbatim_in_toml = True`). Balanced and privacy do not
  store it. No planted identifier, rare city or rare CPT cell appeared in any profile's TOML, and
  repeated sampling of up to 100,000 rows recovered none of the planted values.
- **Targeted mitigation (P0-F):** rare joint CPT cells are now suppressed in balanced and privacy.
  All rare cells present before the change are gone afterwards (Adult: 12 → 0 fidelity,
  23 → 0 balanced, 6 → 0 privacy; Credit privacy 1 → 0).
  On Adult balanced confirmation, the change cost utility: KS 0.2895 → 0.3037 and conditional
  error 0.1483 → 0.1766. Thresholds were not changed.
- **Fidelity verdicts under the original thresholds (NB2, 3 splits):** Caligo passes Workforce 2/3,
  Credit 3/3, Adult 0/3 and Covtype 0/3. These are unchanged from the reviewed revision.

**Limitations and unresolved cases.**
- Adult and Covtype fail the original fidelity criteria on every split (KS driven by
  `capital_gain` / `hours_per_week` on Adult; missing eligible conditional groups on both).
- Equal-size DCR medians cannot detect partial copying: at 30% copied rows the equal-size ratio is
  still 0.9422.
- The TOML audit covers only the planted vectors we tested. It is not a formal privacy analysis.
- The P0-F validation isolates the CPT change only. Its "before" models already contain the
  subgroup-threshold alignment and the profiling noise, so the subgroup change was not separately
  ablated.
- The Adult/Covtype confirmation cohorts are split 1 of the frozen evaluation data, not freshly
  generated data.
- SDV CTGAN/TVAE were evaluated with Anonymeter on split 0 only, because of CPU runtime.
- No formal anonymization or differential-privacy guarantee is claimed.

---

## Pre-Optimization (`5c84d29`) vs. Post-Optimization (`92ee579`) Comparison

Source: `benchmarks/results/opt_regression_comparison.csv`. This compares the reviewed revision with
the optimized engine under the same protocol, **before** the Round 2 methodological and mitigation
changes. The later NB2 results therefore differ slightly from the post-optimization column (for
example, Adult KS 0.292556 post-optimization vs. 0.2968 in the current `nb2_baseline_summary.csv`).

### Utility and privacy, NB2 3-split Caligo balanced (means)

| Dataset | Metric | Pre (`5c84d29`) | Post (`92ee579`) |
|---|---|---:|---:|
| Workforce | ks / tvd / corr_error / cond_error / coverage | 0.0542 / 0.0312 / 0.0307 / 0.0616 / 0.9328 | 0.051889 / 0.029333 / 0.029564 / 0.058896 / 0.932773 |
| Workforce | dcr_ratio / dcr_equal_size_ratio / outlier_leakage / singling_out | 0.8306 / 0.9996 / 0.0333 / 0.0 | 0.823555 / 0.991649 / 0.033333 / 0.0 |
| Credit | ks / tvd / corr_error / cond_error / coverage | 0.0395 / 0.0227 / 0.0534 / 0.0962 / 0.9825 | 0.042089 / 0.021167 / 0.055976 / 0.088207 / 0.982505 |
| Credit | dcr_ratio / dcr_equal_size_ratio / outlier_leakage / singling_out | 0.8362 / 0.9903 / 0.0672 / 0.0 | 0.839486 / 0.993692 / 0.063025 / 0.0 |
| Adult | ks / tvd / corr_error / cond_error / coverage | 0.2944 / 0.0451 / 0.0631 / 0.1526 / 0.919 | 0.292556 / 0.049185 / 0.063399 / 0.15298 / 0.919034 |
| Adult | dcr_ratio / dcr_equal_size_ratio / outlier_leakage / singling_out | 0.8476 / 1.0022 / 0.1966 / 0.0173 | 0.843742 / 1.010744 / 0.188993 / 0.003968 |
| Covtype | ks / tvd / corr_error / cond_error / coverage | 0.0431 / 0.0386 / 0.0726 / 0.1456 / 0.9707 | 0.043978 / 0.044556 / 0.068125 / 0.155734 / 0.970672 |
| Covtype | dcr_ratio / dcr_equal_size_ratio / outlier_leakage / singling_out | 0.9388 / 1.0006 / 0.0 / 0.0 | 0.933746 / 0.999878 / 0.0 / 0.0 |

Exact-match rate is 0.0 before and after on all four datasets.

The optimized engine replaced the per-record PCG64 stream with a counter-based SplitMix64 PRNG.
The same seed therefore produces **different individual rows** than before, but the rows are still
statistically equivalent. The metric differences above are consistent with ordinary sampling
variation: all are small, and none changes a threshold verdict. Covtype conditional error rose from
0.1456 to 0.155734, which stays above the 0.15 threshold, and Covtype already failed on missing
groups.

### Timing

| Dataset (NB2) | Fit time pre → post (s) | Throughput pre → post (rows/s) | Speed-up |
|---|---|---:|---:|
| Workforce | 0.2091 → 0.154624 | 4934.7297 → 290692.079614 | 58.9074× |
| Credit | 0.1816 → 0.153027 | 5436.2007 → 256778.477913 | 47.2349× |
| Adult | 0.1662 → 0.128111 | 5515.0533 → 227388.25283 | 41.2305× |
| Covtype | 0.2649 → 0.242719 | 4373.5437 → 220664.432073 | 50.4544× |

NB1 scalability throughput went from 3608.9535 → 145981.309731 rows/s at 1k rows and from
4678.7054 → 173645.346376 rows/s at 100k rows. Artifact sizes are effectively unchanged (ratio
0.9995–1.0004).

### Determinism and replay (all pass before and after)

| Check | Pre | Post |
|---|:-:|:-:|
| cross_process_2000_id_replay | 1.0 | 1.0 |
| batch_vs_single_record_200_shuffled_ids | 1.0 | 1.0 |
| sdv_gc_same_fit_replay | 1.0 | 1.0 |
| sdv_gc_different_seed_hashes | 1.0 | 1.0 |

Different hashes show that two outputs differ. They do not by themselves prove statistical
independence.

---

## Point-by-Point Response

### P0-A — Define two threat models — **Addressed**
`03_privacy_evaluation.ipynb` §1 freezes two threat models before any evaluation:
- **TM1, generated-table release:** the recipient gets one synthetic table of size n_holdout and
  knows partial quasi-identifiers.
- **TM2, portable TOML release:** the recipient gets the exported `.toml` plus the generator and can
  sample repeatedly. They can also inspect bounds, category labels, CPTs, conditional specs and the
  copula.

For each model the notebook states the auxiliary knowledge, sensitive attributes per dataset,
plausible attacks, release sizes, attack budget (200), success and interval definitions, the
zero-attempt rule and limitations. Only public (frozen UCI Adult/Covtype) or simulated
(Workforce/Credit) data is used.

### P0-B — Replace weak probes with validated attacks — **Addressed, with unfavorable findings**
- **Real library:** Anonymeter **1.1.0** was used (`nb3_anonymeter_attacks.csv`,
  `nb3_anonymeter_summary.csv`, `nb3_anonymeter_controls.csv`). The old helper's docstring claimed
  linkability, but the helper never implemented it. It is now labeled as a legacy probe.
- **Coverage:** 480 attacks, all with 200 requested and 200 effective attacks, status `ok` and no
  insufficient-evidence rows. Each row records hits, main/baseline/control rates, the Wilson rate
  CI, the risk and the residual excess-risk CI.
- **Exclusions:** CTGAN and TVAE were run on split 0 only (1 of 1 split in the summary); every other
  method ran on 3 of 3 splits.

Mean excess risk, Caligo balanced vs. Bootstrap and baselines (`nb3_anonymeter_summary.csv`):

| Dataset | Attack | Caligo balanced | Caligo fidelity | Caligo privacy | Independent | Bootstrap | SDV GC |
|---|---|---:|---:|---:|---:|---:|---:|
| Workforce | singling_out_univariate | 0.0000 | 0.0024 | 0.0019 | 0.0059 | 0.8929 | 0.0036 |
| Workforce | singling_out_multivariate | 0.0447 | 0.1419 | 0.0056 | 0.0503 | 0.3261 | 0.1359 |
| Workforce | inference_reg (salary) | 0.0181 | 0.0355 | 0.0333 | 0.0162 | 0.3031 | 0.0282 |
| Workforce | inference_cls (work_mode) | 0.0430 | 0.0154 | 0.0692 | 0.0392 | 0.3089 | 0.0629 |
| Credit | singling_out_univariate | 0.0000 | 0.0026 | 0.0000 | 0.0009 | 0.7307 | 0.0074 |
| Credit | singling_out_multivariate | 0.0583 | 0.1335 | 0.0029 | 0.0855 | 0.3399 | 0.1021 |
| Adult | inference_cls (income) | **0.1591** | 0.1540 | 0.1149 | 0.0499 | 0.3067 | 0.0810 |
| Adult | singling_out_multivariate | 0.0744 | 0.0865 | 0.0232 | 0.0856 | 0.3523 | 0.0798 |
| Covtype | singling_out_univariate | 0.1047 | 0.1119 | 0.1279 | 0.1057 | 0.3561 | 0.1275 |
| Covtype | inference_cls (cover_type) | 0.0717 | 0.0521 | 0.0984 | 0.0079 | 0.3044 | 0.0028 |

Linkability risk (k=1 and k=5) is ≤ 0.0151 for every Caligo profile on every dataset.

Honest reading:
- **Adult income inference** is elevated for Caligo relative to Independent Sampling and SDV
  GaussianCopula. Its upper CI reaches 0.5860. The privacy profile lowers it to 0.1149, which is
  still above the baselines.
- **Covtype univariate singling out** is about 0.10–0.13 for every non-bootstrap method, including
  Independent Sampling (0.1057). This points to population structure in a continuous-heavy table
  rather than Caligo-specific memorization, but it is not zero risk.
- **Covtype cover_type inference** is higher for Caligo (0.0717) than for Independent Sampling
  (0.0079) and SDV GC (0.0028).
- **Fidelity profile:** multivariate singling out is higher under fidelity (Workforce 0.1419,
  Credit 0.1335) than under balanced.

The old probe's 0/3 and 0/4 hit counts had Wilson upper bounds of 56.2% and 49.0%. We agree this
showed low sensitivity, not absence of risk. The new per-draw legacy table
`nb1_privacy_attacks.csv` now exports all five draws with Wilson intervals. For example, balanced
seed 11 has 5 attacks, 0 train hits and Wilson hi 0.4345.

The zero-attempt issue is covered under P0-C.

### P0-C — Validate sensitivity and uncertainty — **Addressed; partial-copy sensitivity is limited**
`nb3_anonymeter_controls.csv` (Workforce, 200 attacks each):

| Attack | 0% copy risk [CI] | 10% copy risk [CI] | 30% copy risk [CI] | 100% copy risk [CI] |
|---|---|---|---|---|
| singling_out_univariate | 0.0085 [0.0, 0.0327] | 0.1101 [0.0636, 0.1566] | 0.2842 [0.2202, 0.3482] | 0.9208 [0.8844, 0.9573] |
| singling_out_multivariate | 0.1175 [0.0445, 0.1906] | 0.1507 [0.0717, 0.2297] | 0.1733 [0.0948, 0.2517] | 0.3473 [0.2657, 0.4289] |
| linkability_k1 | 0.005 [0.0, 0.0215] | 0.0198 [0.0, 0.0432] | 0.0297 [0.0028, 0.0566] | 0.2179 [0.1598, 0.276] |
| linkability_k5 | 0.0 [0.0, 0.0309] | 0.0152 [0.0, 0.0501] | 0.0654 [0.0223, 0.1084] | 0.2865 [0.2205, 0.3526] |
| inference_reg (salary) | 0.0364 [0.0, 0.1312] | 0.0424 [0.0, 0.1374] | 0.1471 [0.0563, 0.2379] | 0.3064 [0.2061, 0.4067] |
| inference_cls (work_mode) | 0.0165 [0.0, 0.1762] | 0.1103 [0.0, 0.2553] | 0.2017 [0.0587, 0.3448] | 0.3527 [0.2193, 0.4861] |

- Every attack's 100% CI is disjoint from its 0% CI, so all are labeled `validated`.
- At 10% copying, only univariate singling out is clearly separated from 0%. The other attacks have
  **limited power against small partial copying**, and a low risk from them does not rule out
  modest copying.
- Multivariate singling out already shows 0.1175 on the 0% (independent) release. That is
  population-level uniqueness, which the control baseline corrects only partly.

Zero attempts:
- `compute_singling_out_risk` now returns `risk=None` and `insufficient_evidence=True` when there
  are zero synthetic unique QI tuples. The Wilson CI for n=0 is NaN, and `passes()` returns False
  for NaN.
- In the current `nb2_baseline_runs.csv`, **8 of 72** runs have zero attempts. All 8 have
  `singling_out` = NaN and `singling_out_insufficient_evidence` = True: Workforce CTGAN split 0,
  Credit TVAE split 0, Covtype Bootstrap splits 0–2, Covtype Caligo splits 0–1 and Covtype TVAE
  split 0.
- The reviewed artifacts had 9 such runs. The count changed because the regenerated outputs differ;
  the important point is that none of them reports 0 risk now.
- `nb2_baseline_summary.csv` reports `valid_singling_out_splits`: Covtype Bootstrap 0, Covtype
  Caligo 1, Covtype TVAE 2.
- The unit test `test_p0c_zero_attempt_singling_out_never_reports_zero_or_pass` checks the helper,
  `evaluate_tables` and the final threshold table (which shows N/A).

### P0-D — DCR calibration and copying — **Addressed; original 0.90 threshold kept on full DCR**
`nb3_dcr_diagnostics.csv`, split 0, 70/30:

| Dataset | Method | Full ratio | Equal-size mean (5 subsamples) | Zero-distance rate | Exact match | Held-out natural duplicate rate |
|---|---|---:|---|---:|---:|---:|
| Workforce | Caligo (balanced) | 0.8396 | 0.9994 | 0.0 | 0.0 | 0.0 |
| Workforce | Bootstrap (rows) | 0.0 | 0.6308 | 1.0 | 1.0 | 0.0 |
| Credit | Caligo (balanced) | 0.8396 | 0.9955 | 0.0 | 0.0 | 0.0 |
| Adult | Caligo (balanced) | 0.8405 | 0.993 | 0.0 | 0.0 | 0.0833 |
| Covtype | Caligo (balanced) | 0.9425 | 1.001 | 0.0 | 0.0 | 0.0 |

- **50/50 split, Caligo balanced:** Workforce 0.9678, Credit 1.0038, Adult 1.0185, Covtype 0.9869.
  With equal reference sizes, the full-reference ratio for non-copying Caligo is close to 1. This
  confirms that the 70/30 size imbalance depresses the full ratio.
- **Original verdict:** the full-reference DCR ≥ 0.90 verdict is still reported with that
  calibration caveat. Workforce, Credit and Adult Caligo full ratios (about 0.83–0.84) fall below
  0.90, and we do not reinterpret them as passes through the equal-size metric.
- **NB1 calibration** (`nb1_dcr_calibration.csv`): Bootstrap 0.0 full / 0.5629 equal-size;
  independent ground-truth draw 0.8207 full / 0.975 equal-size; Caligo balanced 0.8293 full /
  1.0127 equal-size.

Partial-copy controls (Workforce):

| Copied fraction | Full ratio | Equal-size mean | Zero-distance rate |
|---|---:|---:|---:|
| 0% | 0.8487 | 1.0141 | 0.0 |
| 10% | 0.7929 | 0.9879 | 0.1 |
| 30% | 0.6706 | 0.9422 | 0.3 |
| 100% | 0.0 | 0.6489 | 1.0 |

**A positive, near-1 median does not exclude partial copying.** At 30% copied rows the equal-size
ratio is still 0.9422, above 0.90. The zero-distance rate tracks the copied fraction exactly
(0.1 / 0.3 / 1.0) and is the more sensitive indicator. It can also include natural collisions.

Adult TVAE and CTGAN:
- Adult TVAE equal-size ratio ranges from 0.1062 to 0.8989 across splits, with exact match
  0.0673 / 0.0600 / 0.0693 (mean 0.0656 in `nb2_baseline_summary.csv`).
- Adult CTGAN exact match is 0.0120 / 0.0113 / 0.0107 (mean 0.0113).
- The Adult held-out **natural** duplicate rate is 0.0833 (70/30) and 0.0548 (50/50). The TVAE and
  CTGAN exact-match rates are therefore within the range of natural duplication in Adult, and we do
  not attribute them to memorization.

### P0-E — Audit portable TOML as a release — **Addressed; fidelity-profile disclosure found**
`nb3_toml_audit.csv`: planted fabricated name/email, rare city `PlantedRareTown_X99`, extreme
salary 9876543.21, a singleton Operations→Developer CPT cell and a 3-row Finance→Developer CPT
cell. Matched models were trained with and without the planted records.

| Profile | Name / email in TOML | Rare city in TOML | Extreme salary verbatim in TOML | sal_max base → planted | CPT singleton / 3-row leaked | Recovery hits at 1k / 10k / 100k draws |
|---|---|---|---|---|---|---|
| fidelity | False / False | False | **True** | 126390.85 → 9876543.21 | False / False | 0 / 0 / 0 |
| balanced | False / False | False | False | 77212.7 → 77463.49 | False / False | 0 / 0 / 0 |
| privacy | False / False | False | False | 63347.68 → 63372.1 | False / False | 0 / 0 / 0 |

The fidelity profile does not clip, so a single extreme record is **directly disclosed in the
exported TOML** through the stored numeric bound. This is a genuine TM2 weakness of the fidelity
profile, and we report it as such. Repeated generation up to 100,000 rows did not reproduce the
planted extreme value, rare city or Finance→Developer combination in any profile.

Leakage metric reconciled across notebooks (`nb1_outlier_leakage_detail.csv`,
`nb2_outlier_leakage_detail.csv`):
- **NB1** balanced, split 0, five draws: 0/9 extreme hits on every draw, so leakage is 0.0000.
- **NB2** Workforce Caligo: split 0 = 0/9, split 1 = 0/9, split 2 = 1 rare-combo hit out of
  (9 extremes + 1 rare combo), which gives 0.1. The mean is 0.0333.
- The difference comes from the split and draw protocol: NB1 averages five draws on split 0, while
  NB2 uses one draw per split over three splits. On split 2 a single rare combination drives the
  nonzero value.
- Adult Caligo leakage is driven by rare combinations: 19/99, 25/102 and 17/91 rare-combo hits, with
  0/5 extreme hits on every split.
- These metrics measure overlap in the generated output, which is separate from direct TOML
  disclosure.

### P0-F — Improve privacy if the evidence warrants it — **Addressed** (details in the mitigation section below)
Two engine changes:
1. `sanitize_cpt_row` suppresses joint CPT cells below `min_category_count` in balanced and privacy
   and optionally perturbs kept probabilities.
2. The conditional numeric subgroup threshold is aligned to `max(8, min_category_count)`.

No thresholds were changed, and no attacks were selected to improve scores.

### P0-G — Missing groups and rare-category support — **Addressed**
- `nb2_per_group_diagnostics.csv` lists every group for every split: 1128 scored and 84
  `insufficient_support` rows. `nb2_per_relation_cond.csv` adds bounds, eligible/missing counts and
  skipped reference mass. `nb2_cond_threshold_sensitivity.csv` gives results at eligibility 5, 10
  and 15.
- The original five-row rule is kept.

Per-split [0, 1] sensitivity bounds at eligibility 5:

| Dataset / method | Split 0 | Split 1 | Split 2 |
|---|---|---|---|
| Covtype Caligo | [0.1487, 0.2440] | [0.1373, 0.2326] | [0.1298, 0.2250] |
| Covtype SDV GaussianCopula | 0.4795 (none missing) | [0.3980, 0.4456] | [0.4038, 0.4514] |
| Adult Caligo | [0.1280, 0.3169] | [0.1384, 0.3190] | [0.1341, 0.3230] |
| Adult SDV GaussianCopula | 0.1838 | [0.1813, 0.2022] | 0.2268 |
| Adult SDV CTGAN | 0.1243 | 0.0856 | 0.0877 |

- Covtype split 0: Caligo's upper bound (0.2440) is below SDV GC (0.4795), so Caligo's advantage is
  robust to the missing groups.
- Adult: Caligo's bounds overlap SDV GC on every split, so **the Adult ranking against SDV GC is
  not resolved**. SDV CTGAN is below Caligo's lower bound on splits 1 and 2.
- Three-split means (`nb2_baseline_summary.csv`): Adult Caligo conditional error 0.1568, bounds
  [0.1335, 0.3196]; Covtype Caligo 0.1509, bounds [0.1386, 0.2338].

Bootstrap support stochasticity (`nb2_bootstrap_support_stochasticity.csv`, 20 draws on split 0):
- Adult: 0/20 failures, Wilson 95% [0.0, 0.1611].
- Covtype: 12/20 failures (0.6), Wilson 95% [0.3866, 0.7812].
- Bootstrap is therefore **not** guaranteed to pass by design.

### P0-H — Reproducibility and clean output — **Addressed**
- `load_public_dataset` now fails loudly when the manifest, a dataset entry or a checksum is
  missing or mismatched (tested in `test_p0h_mandatory_manifest_sha256_fails_loudly`). Both frozen
  SHA-256 values were re-verified.
- `benchmarks/results/reproducibility_manifest.json` records the commits, both environments,
  hardware, frozen inputs with recipes, protocol and the SHA-256 plus row count of all 24 result
  CSVs.
- The stale `nb1_fidelity_summary_balanced.csv` is deleted. No Excel export is produced.
- Determinism checks were repeated after optimization (see the comparison above).

### P1-A — Workforce secondary relationship — **Addressed**
`role->salary` is now reported separately as a negative control
(`nb2_negative_control_relations.csv`). Mean errors: Caligo 0.0638, Independent 0.0749, Bootstrap
0.0704, SDV GC 0.0608, CTGAN 0.0991, TVAE 0.1150. On split 0, Independent scores 0.0902 and Caligo
0.068.

`work_mode->role`, an indirect dependence through department, was added as a predeclared relation.
Mean errors (`nb2_per_relation_cond.csv`): Caligo 0.0286, Bootstrap 0.0477, Independent 0.0499,
SDV GC 0.0581, CTGAN 0.0980, TVAE 0.2842.

### P1-B — Independent ablation and fitting — **Addressed**
- NB2 now fits one balanced Caligo artifact per dataset and split, and derives Independent
  Sampling from that same artifact with `independent_model`.
- NB1 five-split ablation means (`nb1_ablation_5splits.csv`): conditional error 0.05864 with
  dependencies vs. 0.32502 for independent marginals; correlation error 0.02972 vs. 0.14770.
- Learner randomness: balanced and privacy fitting applies ephemeral Laplace noise from the OS
  CSPRNG, so repeated fits differ. An optional experimental `seed` now gives reproducible fits,
  while the default `seed=None` keeps production randomness
  (`test_p1b_learner_optional_experimental_seed_vs_production_randomness`). Reproducibility and
  privacy are kept separate.

### P1-C — Eilat and Adult per-column evidence — **Addressed, with one disagreement**
Eilat (`nb2_eilat_city_counts.csv`):

| Split | Eilat in train | Train frequency | Eilat in holdout | Eilat synthetic | `__OTHER__` synthetic | City coverage | Minimum coverage |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 90 | 0.0214 | 34 | 43 | 19 | 1.0 | age:range 0.9706 |
| 1 | 84 | 0.02 | 40 | 29 | 15 | 1.0 | age:range 0.9706 |
| 2 | 83 | 0.0198 | 41 | **0** | 47 | 0.8571 | city:cats 0.8571 |

On split 2, Eilat falls just under the 2% suppression frequency and is pooled into `__OTHER__`. It
is never generated, so city coverage drops to 0.8571 and becomes the minimum. This confirms the
suppression explanation.

Adult (`nb2_adult_per_column_ks.csv`):
- SDV GC KS is 0.3358 / 0.3292 / 0.2218 across splits.
- Its `capital_gain` KS is 0.8987 / 0.91 / **0.4233**, while Caligo's is 0.9127 / 0.9247 / 0.9167.
- The holdout zero frequency of `capital_gain` is 0.912–0.925.
- SDV GC chose **beta on every split**, but on split 2 the parameters differ (a 0.0695, b 14.5168,
  loc -0.0, vs. a 0.3409, b 0.7708 on split 0).

**Disagreement:** the hypothesis that SDV switched distribution family is not supported. The split-2
improvement comes from a different beta parameterization of `capital_gain`, not from a family
change.

### P1-D — Retain the business-rule result — **Addressed**
`nb2_business_rules.csv`:
- Credit approval rule: source 1.0, Caligo unconstrained Learn mode **0.7196** (± 0.015), TVAE
  0.8544, CTGAN 0.7016, SDV GC 0.6444.
- Workforce `experience_le_age_minus_18`: Caligo 0.9972.

Credit passes all five fidelity criteria on 3/3 splits, yet about 28% of its generated records
violate the deterministic rule. This remains a limitation of unconstrained Learn mode. As an
optional check, adding the explicit hard constraint raises Credit compliance to 1.0000 (NB2 §5b).

### P2-A — Memory and robustness — **Addressed**
- `nb1_scalability.csv` now measures memory at every size, with `memory_probe_rows` equal to
  `rows` (1k–100k). Columns separate Python traced allocations from process RSS.
- At 100k rows: peak generation tracemalloc **114.3543 MiB**, peak fit tracemalloc 28.3888 MiB,
  RSS after generation 541.5195 MiB.
- The ~68 MiB extrapolation is not a measured value and is not reported as one.
- `infer_columns` validates types across all rows (`test_p2a_infer_columns_validates_across_all_rows`).
- Warning filters are narrowed to `UserWarning`/`FutureWarning` from `sdv` and `UserWarning` from
  `matplotlib`.

---

## Targeted Privacy Mitigation Validation (P0-F)

Source: `nb3_mitigation_validation.csv`. Each row is a paired comparison: the same fitted model,
with the CPT tables restored to the unsanitized learner output ("before") vs. the mitigated model
("after"), using the same sampling seed 777.

**Caveat:** the "before" model already includes the subgroup-threshold alignment and profiling
noise. The deltas therefore isolate the CPT rare-cell sanitization (plus CPT perturbation), not the
subgroup change.

Development cohorts are Workforce/Credit split 0. Confirmation cohorts are fresh Workforce/Credit
draws (seeds MASTER_SEED+50000/+50001) and split 1 of frozen Adult/Covtype.

| Stage | Cohort | Profile | Rare CPT cells before → after | KS before → after | TVD before → after | Cond. error before → after | Equal-size DCR before → after | Throughput after (rows/s) |
|---|---|---|---|---|---|---|---|---:|
| dev | Workforce_dev | fidelity | 0 → 0 | 0.0549 → 0.0549 | 0.0239 → 0.0239 | 0.0592 → 0.0592 | 1.0204 → 1.0204 | 306482.6183 |
| dev | Workforce_dev | balanced | 0 → 0 | 0.0522 → 0.052 | 0.0258 → 0.0323 | 0.0632 → 0.0587 | 1.0124 → 1.0123 | 265063.016 |
| dev | Workforce_dev | privacy | 0 → 0 | 0.1026 → 0.1034 | 0.0357 → 0.0279 | 0.129 → 0.1312 | 0.9837 → 0.9837 | 298805.4755 |
| dev | Credit_dev | fidelity | 0 → 0 | 0.0547 → 0.0547 | 0.0302 → 0.0302 | 0.0837 → 0.0837 | 0.9774 → 0.9774 | 270524.0755 |
| dev | Credit_dev | balanced | 0 → 0 | 0.0499 → 0.0403 | 0.023 → 0.0227 | 0.0974 → 0.0897 | 1.0037 → 1.0062 | 268274.5971 |
| dev | Credit_dev | privacy | 1 → 0 | 0.1008 → 0.1009 | 0.0288 → 0.022 | 0.1732 → 0.1702 | 0.968 → 1.0073 | 264659.0688 |
| confirm | Workforce_fresh | fidelity | 0 → 0 | 0.0537 → 0.0537 | 0.0273 → 0.0273 | 0.0559 → 0.0559 | 0.9964 → 0.9964 | 291267.6972 |
| confirm | Workforce_fresh | balanced | 0 → 0 | 0.0547 → 0.0508 | 0.0321 → 0.0337 | 0.0631 → 0.0682 | 0.9888 → 1.0044 | 299842.7824 |
| confirm | Workforce_fresh | privacy | 0 → 0 | 0.1029 → 0.1024 | 0.0296 → 0.033 | 0.1216 → 0.133 | 1.0071 → 0.9774 | 298978.0433 |
| confirm | Credit_fresh | fidelity | 0 → 0 | 0.0559 → 0.0559 | 0.0108 → 0.0108 | 0.086 → 0.086 | 0.9934 → 0.9934 | 270412.834 |
| confirm | Credit_fresh | balanced | 0 → 0 | 0.0461 → 0.0427 | 0.015 → 0.0248 | 0.0936 → 0.0978 | 0.9967 → 0.9929 | 267305.9675 |
| confirm | Credit_fresh | privacy | 1 → 0 | 0.0943 → 0.0941 | 0.0178 → 0.025 | 0.1783 → 0.189 | 0.9942 → 0.9863 | 246863.0293 |
| confirm | Adult_confirm | fidelity | 12 → 0 | 0.3053 → 0.3143 | 0.0451 → 0.0446 | 0.173 → 0.1649 | 0.911 → 0.9079 | 228033.8075 |
| confirm | Adult_confirm | balanced | 23 → 0 | 0.2895 → 0.3037 | 0.0477 → 0.0573 | 0.1483 → 0.1766 | 1.0108 → 0.9836 | 222467.002 |
| confirm | Adult_confirm | privacy | 6 → 0 | 0.2997 → 0.3005 | 0.1229 → 0.12 | 0.1248 → 0.1133 | 1.0004 → 1.0087 | 241805.0261 |
| confirm | Covtype_confirm | fidelity | 0 → 0 | 0.0563 → 0.0563 | 0.044 → 0.044 | 0.1499 → 0.1499 | 1.008 → 1.008 | 214205.9071 |
| confirm | Covtype_confirm | balanced | 0 → 0 | 0.0405 → 0.0449 | 0.0393 → 0.0297 | 0.1473 → 0.1277 | 0.9901 → 0.9932 | 221361.4379 |
| confirm | Covtype_confirm | privacy | 0 → 0 | 0.1081 → 0.1087 | 0.084 → 0.0653 | 0.273 → 0.2821 | 1.0039 → 0.9838 | 222955.8294 |

Note on the fidelity rows: `sanitize_cpt_row` applies whenever `min_category_count > 1`; fidelity uses 2,
so singleton cells are removed under fidelity as well. That is why Adult fidelity goes from 12 to 0.
Fidelity rows with 0 rare cells are unchanged.

**Trade-offs.**
- **Privacy benefit:** rare joint parent→target cells stored in the TOML are eliminated wherever
  they existed: Adult 12/23/6 → 0 and Credit privacy 1 → 0.
- **Utility cost:**
  - Adult balanced: KS +0.0142, TVD +0.0097, conditional error +0.0283 (0.1483 → 0.1766, crossing
    above the 0.15 threshold).
  - Adult fidelity: KS +0.009.
  - Fresh confirmation cohorts show small conditional-error increases: Workforce balanced +0.0051,
    Workforce privacy +0.0114, Credit balanced +0.0042, Credit privacy +0.0107.
  - Improvements also occur, for example Covtype balanced conditional error −0.0196 and Adult
    privacy −0.0116. With one draw per cohort, these mixed small changes are within sampling
    variation.
- **Performance:** generation throughput after mitigation is about 214k–306k rows/s, in line with
  the optimized engine.
- **Not mitigated:**
  - The fidelity profile's verbatim extreme bound in the TOML (P0-E) is unchanged. Fidelity is
    documented as a non-private profile.
  - The elevated Adult income-inference risk (P0-B) was not targeted by this change.
- Thresholds and decision rules are unchanged.
