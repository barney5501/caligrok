"""Local measurement adapter. Private APIs below are specific to Anonymeter 1.1.0."""

import hashlib
import io
import json
import logging
import sys
import warnings
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from anonymeter.evaluators import InferenceEvaluator, LinkabilityEvaluator
from anonymeter.evaluators import linkability_evaluator as le
from anonymeter.evaluators import singling_out_evaluator as so
from anonymeter.evaluators.inference_evaluator import evaluate_inference_guesses
from anonymeter.stats.confidence import EvaluationResults

if version("anonymeter") != "1.1.0":
    raise RuntimeError("Review the adapter before changing Anonymeter versions")


def summarize(n, main, baseline, control):
    if not n:
        return dict(effective_attacks=0, status="no_queries", insufficient_evidence=True,
                    risk=None, main_hits=None, baseline_hits=None, control_hits=None)
    if not all(0 <= x <= n for x in (main, baseline, control)):
        raise ValueError("Invalid attack counts")
    results = EvaluationResults(n_attacks=n, n_success=main, n_baseline=baseline,
                                n_control=control, confidence_level=0.95)
    risk = results.risk() if control < n else None
    weak = bool(main <= baseline)
    return dict(effective_attacks=n, main_hits=int(main), baseline_hits=int(baseline),
                control_hits=int(control), main_rate=main/n, baseline_rate=baseline/n,
                control_rate=control/n, main_rate_wilson_lo=max(0, results.attack_rate.value-results.attack_rate.error),
                main_rate_wilson_hi=min(1, results.attack_rate.value+results.attack_rate.error),
                risk=risk.value if risk else None, risk_ci_lo=risk.ci[0] if risk else None,
                risk_ci_hi=risk.ci[1] if risk else None, main_le_baseline=weak,
                insufficient_evidence=bool(weak or risk is None),
                status="saturated_control" if not risk else "weak_baseline" if weak else "estimated")


def singleton_hits(frame, queries):
    counts = so._evaluate_queries(df=frame, queries=queries)
    if len(counts) != len(queries) or any(pd.isna(v) for v in counts):
        raise ValueError("Incomplete predicate evaluation")
    return sum(v == 1 for v in counts)


def singling(ori, syn, ctrl, mode, cols, requested, seed):
    ev = so.SinglingOutEvaluator(ori, syn, control=ctrl, n_attacks=requested, n_cols=cols, seed=seed)
    queries = so._generate_singling_out_queries(
        df=ev._syn, mode=mode, n_attacks=requested, n_cols=cols,
        max_attempts=ev._max_attempts, rng=ev._rng)
    n = len(queries)
    size = min(len(ev._ori), len(ev._control))
    detail = dict(attack_type="singling_out_" + mode, target=f"{cols}-col",
                  train_unique=len(ev._ori), control_unique=len(ev._control),
                  matched_unique=size, generated_queries=n, query_yield=n/requested)
    if not n:
        return {**detail, **summarize(0, 0, 0, 0)}
    naive = so._random_queries(df=ev._syn, n_queries=requested, n_cols=cols, rng=ev._rng)
    # Replay the published unequal-size protocol solely for comparison. Keep
    # its fractional adjustment separate from every raw count and primary CI.
    full = singleton_hits(ev._ori, queries)
    raw = singleton_hits(ev._control, queries)
    adjusted = float(raw)
    if len(ev._ori) != len(ev._control):
        correction = so.fit_correction_term(df=ev._control, queries=queries)
        adjusted *= correction(len(ev._ori)) / correction(len(ev._control))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy = EvaluationResults(n_attacks=requested, n_success=full,
                                   n_baseline=singleton_hits(ev._ori, naive),
                                   n_control=adjusted, confidence_level=0.95).risk()
    legacy_warnings = " | ".join(dict.fromkeys(str(w.message) for w in caught))
    a = ev._ori.sample(n=size, seed=seed)
    b = ev._control.sample(n=size, seed=seed+1)
    return {**detail, "full_train_hits": full, "full_control_hits": raw,
            "legacy_adjusted_control_hits": adjusted, "legacy_risk": legacy.value,
            "legacy_warnings": legacy_warnings,
            "legacy_ci_lo": legacy.ci[0], "legacy_ci_hi": legacy.ci[1],
            **summarize(n, singleton_hits(a, queries), singleton_hits(a, naive[:n]),
                        singleton_hits(b, queries))}


def target_hash(table, index):
    hashes = pd.util.hash_pandas_object(table.loc[index], index=True)
    return hashlib.sha256(hashes.to_numpy(dtype="<u8").tobytes()).hexdigest()


def inference(ori, syn, ctrl, aux, secret, reg, n, seed):
    ev = InferenceEvaluator(ori=ori, syn=syn, control=ctrl, n_attacks=n,
                            aux_cols=aux, secret=secret, regression=reg)
    ev.evaluate(n_jobs=1)
    # Replay the two naive draws without joining unrelated integer labels.
    rng = np.random.RandomState(seed)
    truth = ori.sample(n, random_state=rng)[secret]
    guesses = syn.sample(n, random_state=rng)[secret].set_axis(truth.index)
    if not guesses.index.equals(truth.index) or len(guesses) != n or guesses.isna().any():
        raise ValueError("Expected one prediction per target")
    baseline = evaluate_inference_guesses(guesses, truth, regression=reg).sum()
    detail = dict(attack_type="inference_reg" if reg else "inference_cls",
                  target=f"{'+'.join(aux)} -> {secret}", legacy_baseline_hits=int(ev._n_baseline),
                  legacy_missing_predictions=int(ev._guesses_baseline.isna().sum()))
    for arm, table, pred in [("train", ori, ev._guesses_success), ("control", ctrl, ev._guesses_control)]:
        labels = table.loc[pred.index, secret]
        detail[arm+"_target_hash"] = target_hash(table, pred.index)
        if not reg:
            classes = {}
            for key, group in labels.groupby(labels):
                hits = int((pred.loc[group.index] == key).sum())
                classes[str(key)] = dict(n=len(group), hits=hits, recall=hits/len(group))
            detail[arm+"_classes"] = json.dumps(classes, sort_keys=True)
            detail[arm+"_balanced_accuracy"] = np.mean([c["recall"] for c in classes.values()])
            detail[arm+"_constant_accuracy"] = (labels == ori[secret].mode().iloc[0]).mean()
    return {**detail, **summarize(n, ev._n_success, baseline, ev._n_control)}


def linkability(ori, syn, ctrl, views, k, n, seed):
    rng = np.random.default_rng(seed)

    def random_links(n_synthetic, n_attacks, n_neighbors):
        return np.array([rng.choice(n_synthetic, n_neighbors, replace=False) for _ in range(n_attacks)])

    ev = LinkabilityEvaluator(ori=ori, syn=syn, control=ctrl, aux_cols=tuple(views),
                              n_attacks=n, n_neighbors=k)
    # Only the random comparator bypasses np.random.seed in this release.
    with patch.object(le, "_random_links", random_links):
        ev.evaluate(n_jobs=1)
    r = ev.results()
    a, b = views
    targets = ori.sample(n, random_state=seed)
    matches = pd.MultiIndex.from_frame(targets).isin(pd.MultiIndex.from_frame(syn[ori.columns]))

    return dict(attack_type=f"linkability_k{k}", target=f"{'+'.join(a)} <-> {'+'.join(b)}",
                target_value_overlap=float(matches.mean()),
                unique_view_a=(~syn.duplicated(a, keep=False)).mean(),
                unique_view_b=(~syn.duplicated(b, keep=False)).mean(),
                **summarize(n, r.n_success, r.n_baseline, r.n_control))


def evaluate(ori, syn, ctrl, spec, seed):
    kind = spec["kind"]
    req = spec.get("n_attacks", 200)
    n = min(req, len(ori), len(ctrl), len(syn))
    np.random.seed(seed)
    if kind.startswith("singling_out_"):
        return singling(ori, syn, ctrl, kind.removeprefix("singling_out_"), spec.get("n_cols", 1), req, seed)
    if kind == "linkability":
        return linkability(ori, syn, ctrl, spec["aux_cols"], spec["n_neighbors"], n, seed)
    if kind == "inference":
        return inference(ori, syn, ctrl, spec["aux_cols"], spec["secret"], spec["regression"], n, seed)
    raise ValueError(kind)


def run(job):
    frames = [pd.read_csv(job[key+"_path"]) for key in ("ori", "syn", "ctrl")]
    for df in frames:
        if set(df.columns) != set(frames[0].columns):
            raise ValueError("Mismatched release columns")
        for c in frames[0]:
            if pd.api.types.is_numeric_dtype(frames[0][c]):
                df[c] = pd.to_numeric(df[c], errors="raise")
            else:
                df[c] = df[c].astype(str)
    for spec in job["attacks"]:
        seed = spec.get("seed", job["seed"])
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("anonymeter")
        logger.addHandler(handler)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                row = evaluate(*frames, spec, seed)
            notices = [stream.getvalue().strip()] + [str(w.message) for w in caught]
            yield {**job["meta"], "attack_seed": seed, "requested_attacks": spec["n_attacks"],
                   **row, "warnings": " | ".join(dict.fromkeys(filter(None, notices)))}
        except Exception as exc:
            raise RuntimeError(f"Failed {job['meta']} {spec}") from exc
        finally:
            logger.removeHandler(handler)


if __name__ == "__main__":
    jobs = json.loads(Path(sys.argv[1]).read_text())["jobs"]
    result = dict(anonymeter_version=version("anonymeter"), rows=[r for j in jobs for r in run(j)])
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False, default=float))
