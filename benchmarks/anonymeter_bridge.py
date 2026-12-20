"""Run the version-specific benchmark adapter in an isolated environment."""

import os
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
ANONYMETER_PYTHON = Path(os.environ.get(
    "CALIGO_ANONYMETER_PYTHON",
    REPO_ROOT / ".venv-anonymeter" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
))


def anonymeter_env_info() -> dict[str, str]:
    """Return exact package versions installed in .venv-anonymeter."""
    if not ANONYMETER_PYTHON.exists():
        raise FileNotFoundError(f"Isolated anonymeter venv not found at {ANONYMETER_PYTHON}")
    code = (
        "import importlib.metadata, json, platform; "
        "print(json.dumps({"
        "'python': platform.python_version(), "
        "'anonymeter': importlib.metadata.version('anonymeter'), "
        "'numpy': importlib.metadata.version('numpy'), "
        "'pandas': importlib.metadata.version('pandas'), "
        "'scipy': importlib.metadata.version('scipy'), "
        "'polars': importlib.metadata.version('polars'), "
        "'pyarrow': importlib.metadata.version('pyarrow'), "
        "'scikit-learn': importlib.metadata.version('scikit-learn')"
        "}))"
    )
    proc = subprocess.run([str(ANONYMETER_PYTHON), "-c", code], text=True, capture_output=True, check=True)
    return json.loads(proc.stdout.strip())


def run_anonymeter_batch(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Execute a batch of Anonymeter evaluation jobs in .venv-anonymeter.

    Each job dict has:
      - ori: list[dict] or DataFrame
      - syn: list[dict] or DataFrame
      - ctrl: list[dict] or DataFrame
      - attacks: list[dict] (kind, n_attacks, aux_cols, secret, regression, n_neighbors, n_cols)
      - seed: int
      - meta: dict (extra columns copied to each output row)
    """
    import pandas as pd

    if not ANONYMETER_PYTHON.exists():
        raise FileNotFoundError(f"Isolated anonymeter venv not found at {ANONYMETER_PYTHON}")

    with tempfile.TemporaryDirectory(prefix="caligo_anon_") as tmp:
        tmp_dir = Path(tmp)
        serialized_jobs = []
        for idx, j in enumerate(jobs):
            ori_df = j["ori"] if isinstance(j["ori"], pd.DataFrame) else pd.DataFrame(j["ori"])
            syn_df = j["syn"] if isinstance(j["syn"], pd.DataFrame) else pd.DataFrame(j["syn"])
            ctrl_df = j["ctrl"] if isinstance(j["ctrl"], pd.DataFrame) else pd.DataFrame(j["ctrl"])
            ori_p = tmp_dir / f"ori_{idx}.csv"
            syn_p = tmp_dir / f"syn_{idx}.csv"
            ctrl_p = tmp_dir / f"ctrl_{idx}.csv"
            ori_df.to_csv(ori_p, index=False)
            syn_df.to_csv(syn_p, index=False)
            ctrl_df.to_csv(ctrl_p, index=False)
            serialized_jobs.append({
                "ori_path": str(ori_p),
                "syn_path": str(syn_p),
                "ctrl_path": str(ctrl_p),
                "attacks": j["attacks"],
                "seed": int(j.get("seed", 42)),
                "meta": j.get("meta", {}),
            })
        cfg_p = tmp_dir / "cfg.json"
        out_p = tmp_dir / "out.json"
        worker_p = Path(__file__).with_name("_anonymeter_worker.py")
        cfg_p.write_text(json.dumps({"jobs": serialized_jobs}))
        proc = subprocess.run(
            [str(ANONYMETER_PYTHON), str(worker_p), str(cfg_p), str(out_p)],
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Anonymeter worker failed (exit {proc.returncode}): {proc.stderr[-1500:]}")
        return json.loads(out_p.read_text())
