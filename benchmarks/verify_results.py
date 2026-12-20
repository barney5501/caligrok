"""Verify a complete benchmark checkout or refresh its manifest after a full replay."""

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "reproducibility_manifest.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files():
    paths = [*ROOT.glob("*.py"), *ROOT.glob("requirements*.txt"), *ROOT.glob("0*.ipynb"),
             *ROOT.glob("data/*.csv"), ROOT / "data/MANIFEST.json", *RESULTS.glob("*.csv")]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


# Frozen attack targets, independently checked against the notebook's protocol.
TARGETS = {
    "Workforce": (
        "department+role+city+commute_km -> work_mode",
        "seniority+age+experience_years+department -> salary",
        "department+age+city <-> role+salary+work_mode",
        "seniority+experience_years+city <-> department+performance_score+commute_km",
    ),
    "Credit": (
        "credit_score+debt_ratio+income+employment -> approved",
        "education+employment+age+loan_amount -> income",
        "age+education+region <-> employment+income+approved",
        "education+credit_score+region <-> loan_amount+debt_ratio+approved",
    ),
    "Adult": (
        "age+education+marital_status+occupation+hours_per_week+sex -> income",
        "age+sex+occupation+workclass+marital_status -> hours_per_week",
        "age+sex+education <-> occupation+marital_status+income",
        "workclass+education_num+sex <-> hours_per_week+capital_gain+income",
    ),
    "Covtype": (
        "Elevation+Aspect+Slope+wilderness_area+Horizontal_Distance_To_Roadways -> cover_type",
        "wilderness_area+Horizontal_Distance_To_Roadways+cover_type+Slope -> Elevation",
        "Elevation+Aspect+Slope <-> wilderness_area+Horizontal_Distance_To_Roadways+cover_type",
        "Horizontal_Distance_To_Hydrology+Vertical_Distance_To_Hydrology+Horizontal_Distance_To_Roadways <-> Hillshade_9am+Hillshade_Noon+cover_type",
    ),
}
RELEASE_FIELDS = ("dataset", "split", "method")
IDENTITY_FIELDS = RELEASE_FIELDS + ("attack_type", "target", "requested_attacks", "attack_seed")


def key(row, fields):
    return tuple(row[k] for k in fields)


def unique_rows(records, fields, expected, label):
    indexed = {key(r, fields): r for r in records}
    require(len(indexed) == len(records), f"Duplicate {label} identity")
    require(indexed.keys() == expected, f"Missing or unexpected {label} identities")
    return indexed


def attack_targets(dataset):
    cls, reg, *views = TARGETS[dataset]
    return [("inference_cls", cls), ("inference_reg", reg),
            ("singling_out_univariate", "1-col"), ("singling_out_multivariate", "3-col"),
            *((f"linkability_k{k}", view) for view in views for k in (1, 5))]


def validate():
    data = json.loads((ROOT / "data/MANIFEST.json").read_text())
    for name, spec in data["datasets"].items():
        require(digest(ROOT / "data" / name) == spec["sha256"], name)
    notebooks = sorted(ROOT.glob("0*.ipynb"))
    require(len(notebooks) == 3, "Expected all three notebooks")
    for path in notebooks:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = [c for c in cells if c["cell_type"] == "code"]
        require(code and all(c["execution_count"] is not None for c in code), path.name)
        require(not any(o["output_type"] == "error" for c in code for o in c["outputs"]), path.name)

    methods = ("Caligo", "Independent Sampling", "Bootstrap (rows)",
               "SDV GaussianCopula", "SDV CTGAN", "SDV TVAE")
    deep = {"SDV CTGAN", "SDV TVAE"}
    expected_utility = {(d, str(s), m) for d in TARGETS for s in range(3) for m in methods}
    runs = unique_rows(rows("nb2_baseline_runs"), RELEASE_FIELDS, expected_utility, "utility run")
    hashes = {k: r["sample_hash"] for k, r in runs.items()}
    shared = {(d, s, "Caligo (balanced)" if m == "Caligo" else m): h
              for (d, s, m), h in hashes.items() if s == "0" or m not in deep}
    releases = shared.keys() | {(d, str(s), f"Caligo ({p})") for d in TARGETS
                                for s in range(3) for p in ("fidelity", "privacy")}
    expected_attacks = {k + (kind, target, "200", str(42 + int(k[1])))
                        for k in releases for kind, target in attack_targets(k[0])}
    attacks = unique_rows(rows("nb3_anonymeter_attacks"), IDENTITY_FIELDS, expected_attacks, "main attack")
    release_hashes = dict(shared)
    weak_counts = Counter()
    summary_keys = ("dataset", "method", "attack_type", "target")
    for identity, r in attacks.items():
        release = identity[:3]
        h = r["sample_hash"]
        require(bool(h) and release_hashes.setdefault(release, h) == h, f"Release mismatch {release}")
        n = int(r["effective_attacks"])
        require(0 <= n <= int(r["requested_attacks"]), "Budget exceeded")
        require(r["insufficient_evidence"] in ("True", "False"), "Invalid evidence flag")
        weak_counts[key(r, summary_keys)] += int(r["insufficient_evidence"] == "True")
        if n == 0:
            require(not r["risk"] and r["insufficient_evidence"] == "True", "Zero attempts")
        else:
            require(all(0 <= float(r[k]) <= n for k in ("main_hits", "control_hits", "baseline_hits")), release)
            weak = float(r["main_hits"]) <= float(r["baseline_hits"])
            require(r["main_le_baseline"] == str(weak), "Invalid baseline flag")
            require(r["insufficient_evidence"] == str(weak or not r["risk"]), "Invalid evidence flag")
            if r["generated_queries"]:
                require(float(r["generated_queries"]) == n, "Wrong denominator")
    summary = unique_rows(rows("nb3_anonymeter_summary"), summary_keys, weak_counts.keys(), "summary")
    for k, r in summary.items():
        require(r["weak_or_missing"] == str(weak_counts[k]), "Invalid weak count")

    expected_income = {k + ("inference_cls", TARGETS["Adult"][0], budget, str(42 + int(k[1]) + offset))
                       for k in releases if k[0] == "Adult"
                       for budget, offset in (("200", 0), ("1000", 0), ("1000", 100), ("1000", 200))}
    income = unique_rows(rows("nb3_adult_income"), IDENTITY_FIELDS, expected_income, "income attack")
    paired = {}
    for identity, r in income.items():
        require(r["sample_hash"] == release_hashes[identity[:3]], "Income release mismatch")
        if r["requested_attacks"] == "200":
            require(r == attacks[identity], "Original income evaluation mismatch")
        setting = key(r, ("split", "requested_attacks", "attack_seed"))
        targets = r["train_target_hash"], r["control_target_hash"]
        require(all(targets) and paired.setdefault(setting, targets) == targets, "Unpaired income attacks")
    expected_dcr = {(d, m) for d in TARGETS for m in ("Caligo (balanced)", "Independent Sampling", "Bootstrap (rows)")}
    dcr = unique_rows([r for r in rows("nb3_dcr_diagnostics") if r["experiment"] == "70_30_split0"],
                      ("dataset", "method"), expected_dcr, "shared DCR")
    for (d, m), r in dcr.items():
        require(r["sample_hash"] == release_hashes[d, "0", m], "DCR release mismatch")
    require(len(rows("nb3_anonymeter_controls")) == 80, "Incomplete controls")
    require(len(rows("nb3_toml_audit")) == 36, "Incomplete artifact audit")
    require(len(rows("nb3_cpt_inference")) == 36, "Incomplete proxy attacks")
    print(f"{len(shared)} paired releases, {len(attacks)} evaluations, {len(paired)} paired income settings")


def refresh(engine_ref):
    import anonymeter_bridge as ab
    from build_nb3 import build_nb3
    from build_notebooks import NB1, NB2
    for path, cells in zip(sorted(ROOT.glob("0*.ipynb")), (NB1, NB2, build_nb3()), strict=True):
        saved = json.loads(path.read_text(encoding="utf-8"))["cells"]
        require([(c["cell_type"], "".join(c["source"])) for c in saved] ==
                [(c.cell_type, c.source) for c in cells], f"Rebuild {path.name}")
    packages = ("numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "torch", "sdv",
                "ctgan", "copulas", "rdt", "nbconvert", "nbformat", "ipython", "psutil", "pydantic")
    record = {
        "round": 3, "engine_base": engine_ref, "sha256": files(),
        "main": {"python": platform.python_version(), **{k: version(k) for k in packages}},
        "anonymeter": ab.anonymeter_env_info(),
        "platform": platform.platform(), "machine": platform.machine(),
        "protocol": {"master_seed": 20261218, "paired_splits": 3, "holdout": 0.30,
                     "epochs_cpu": 300, "privacy_deep_splits": [0], "attack_budget": 200,
                     "income_repeat_budget": 1000, "income_seed_offsets": [0, 100, 200],
                     "historical_only": ["opt_regression_comparison.csv"]}}
    MANIFEST.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", metavar="ENGINE_COMMIT")
    args = parser.parse_args()
    validate()
    if args.refresh:
        refresh(args.refresh)
    expected = json.loads(MANIFEST.read_text())["sha256"]
    actual = files()
    changed = [k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)]
    require(not changed, f"Checksum mismatch {sorted(changed)}")
    print(f"Verified {len(actual)} files")
