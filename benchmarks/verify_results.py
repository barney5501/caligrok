"""Verify a complete benchmark checkout or refresh its manifest after a full replay."""

import argparse
import csv
import hashlib
import json
import platform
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

    runs = rows("nb2_baseline_runs")
    hashes = {(r["dataset"], r["split"], r["method"]): r["sample_hash"] for r in runs}
    require(len(hashes) == len(runs) == 72, "Expected 72 unique utility runs")
    attacks = rows("nb3_anonymeter_attacks")
    seen = set()
    for r in attacks:
        method = r["method"].replace("Caligo (balanced)", "Caligo")
        key = (r["dataset"], r["split"], method)
        if method not in ("Caligo (privacy)", "Caligo (fidelity)"):
            require(hashes[key] == r["sample_hash"], f"Release mismatch {key}")
            seen.add(key)
        n = int(r["effective_attacks"])
        require(n <= int(r["requested_attacks"]), "Budget exceeded")
        if n == 0:
            require(not r["risk"] and r["insufficient_evidence"] == "True", "Zero attempts")
        else:
            require(all(0 <= float(r[k]) <= n for k in ("main_hits", "control_hits", "baseline_hits")), key)
            if r["generated_queries"]:
                require(float(r["generated_queries"]) == n, "Wrong denominator")
    expected = {k for k in hashes if k[1] == "0" or k[2] not in ("SDV CTGAN", "SDV TVAE")}
    require(seen == expected and len(attacks) == 640, "Incomplete shared release set")
    income = rows("nb3_adult_income")
    require(len(income) == 80, "Expected 20 income releases at four settings")
    paired = {}
    for r in income:
        key = r["split"], r["requested_attacks"], r["attack_seed"]
        targets = r["train_target_hash"], r["control_target_hash"]
        require(all(targets) and paired.setdefault(key, targets) == targets, "Unpaired income attacks")
    require(len(paired) == 12, "Missing target settings")
    require(len(rows("nb3_anonymeter_controls")) == 80, "Incomplete controls")
    require(len(rows("nb3_toml_audit")) == 36, "Incomplete artifact audit")
    require(len(rows("nb3_cpt_inference")) == 36, "Incomplete proxy attacks")
    print(f"{len(seen)} paired releases, {len(attacks)} evaluations, {len(paired)} paired income settings")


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
