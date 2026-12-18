"""Isolated subprocess bridge to the real Anonymeter library (.venv-anonymeter).

Because Anonymeter 1.1.0 requires numpy<2 while Caligo's main .venv runs numpy 2.x,
this module invokes /workspace/Caligo/.venv-anonymeter/bin/python cleanly via JSON
payloads over temporary files (no fake/proxy implementations).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ANONYMETER_PYTHON = REPO_ROOT / ".venv-anonymeter" / "bin" / "python"

_WORKER_SCRIPT = r'''
import importlib.metadata, json, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from anonymeter.evaluators import SinglingOutEvaluator, LinkabilityEvaluator, InferenceEvaluator

def _wilson(hits: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None, None
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))

def _extract(ev, req_n: int, attack_type: str, target_desc: str, meta: dict):
    res = ev.results(confidence_level=0.95)
    eff_n = int(res.n_attacks_ori)
    if eff_n <= 0:
        return {
            **meta,
            "attack_type": attack_type,
            "target": target_desc,
            "requested_attacks": int(req_n),
            "effective_attacks": 0,
            "main_hits": 0,
            "baseline_hits": 0,
            "control_hits": 0,
            "main_rate": None,
            "main_rate_wilson_lo": None,
            "main_rate_wilson_hi": None,
            "baseline_rate": None,
            "control_rate": None,
            "risk": None,
            "risk_ci_lo": None,
            "risk_ci_hi": None,
            "interval_method": "N/A (0 effective attacks)",
            "insufficient_evidence": True,
            "status": "insufficient_evidence_zero_attempts",
        }
    pr = res.risk()
    w_lo, w_hi = _wilson(int(res.n_success), eff_n)
    return {
        **meta,
        "attack_type": attack_type,
        "target": target_desc,
        "requested_attacks": int(req_n),
        "effective_attacks": eff_n,
        "main_hits": int(res.n_success),
        "baseline_hits": int(res.n_baseline),
        "control_hits": int(res.n_control),
        "main_rate": float(res.attack_rate.value),
        "main_rate_wilson_lo": w_lo,
        "main_rate_wilson_hi": w_hi,
        "baseline_rate": float(res.baseline_rate.value),
        "control_rate": float(res.control_rate.value),
        "risk": float(pr.value),
        "risk_ci_lo": float(pr.ci[0]),
        "risk_ci_hi": float(pr.ci[1]),
        "interval_method": "Anonymeter residual excess-risk 95% CI (Giomi et al. 2023) + Wilson 95% rate CI",
        "insufficient_evidence": False,
        "status": "ok",
    }

def _zero_row(req_n: int, attack_type: str, target_desc: str, meta: dict, reason: str):
    return {
        **meta,
        "attack_type": attack_type,
        "target": target_desc,
        "requested_attacks": int(req_n),
        "effective_attacks": 0,
        "main_hits": 0,
        "baseline_hits": 0,
        "control_hits": 0,
        "main_rate": None,
        "main_rate_wilson_lo": None,
        "main_rate_wilson_hi": None,
        "baseline_rate": None,
        "control_rate": None,
        "risk": None,
        "risk_ci_lo": None,
        "risk_ci_hi": None,
        "interval_method": f"N/A ({reason})",
        "insufficient_evidence": True,
        "status": "insufficient_evidence_zero_attempts",
    }

cfg = json.loads(Path(sys.argv[1]).read_text())
out_rows = []
for job in cfg["jobs"]:
    ori = pd.read_csv(job["ori_path"])
    syn = pd.read_csv(job["syn_path"])
    ctrl = pd.read_csv(job["ctrl_path"])
    # Align columns and dtypes cleanly
    cols = [c for c in ori.columns if c in syn.columns and c in ctrl.columns]
    ori, syn, ctrl = ori[cols].copy(), syn[cols].copy(), ctrl[cols].copy()
    for c in cols:
        if pd.api.types.is_numeric_dtype(ori[c]):
            ori[c] = pd.to_numeric(ori[c], errors="coerce")
            syn[c] = pd.to_numeric(syn[c], errors="coerce")
            ctrl[c] = pd.to_numeric(ctrl[c], errors="coerce")
        else:
            ori[c] = ori[c].astype(str)
            syn[c] = syn[c].astype(str)
            ctrl[c] = ctrl[c].astype(str)

    meta = job.get("meta", {})
    seed = int(job.get("seed", 42))
    for spec in job["attacks"]:
        kind = spec["kind"]
        req_n = int(spec.get("n_attacks", 200))
        try:
            if kind == "singling_out_univariate":
                ev = SinglingOutEvaluator(ori=ori, syn=syn, control=ctrl, n_attacks=req_n, n_cols=1, seed=seed)
                ev.evaluate(mode="univariate")
                out_rows.append(_extract(ev, req_n, "singling_out_univariate", "1-col", meta))
            elif kind == "singling_out_multivariate":
                n_cols = int(spec.get("n_cols", 3))
                ev = SinglingOutEvaluator(ori=ori, syn=syn, control=ctrl, n_attacks=req_n, n_cols=n_cols, seed=seed)
                ev.evaluate(mode="multivariate")
                out_rows.append(_extract(ev, req_n, "singling_out_multivariate", f"{n_cols}-col", meta))
            elif kind == "linkability":
                aux_a, aux_b = spec["aux_cols"]
                nn = int(spec.get("n_neighbors", 1))
                np.random.seed(seed)
                ev = LinkabilityEvaluator(ori=ori, syn=syn, control=ctrl, aux_cols=(aux_a, aux_b), n_attacks=min(req_n, len(ori), len(ctrl)), n_neighbors=nn)
                ev.evaluate(n_jobs=1)
                out_rows.append(_extract(ev, req_n, f"linkability_k{nn}", f"{'+'.join(aux_a)} <-> {'+'.join(aux_b)}", meta))
            elif kind == "inference":
                aux = spec["aux_cols"]
                secret = spec["secret"]
                reg = bool(spec.get("regression", False))
                np.random.seed(seed)
                ev = InferenceEvaluator(ori=ori, syn=syn, control=ctrl, aux_cols=aux, secret=secret, regression=reg, n_attacks=min(req_n, len(ori), len(ctrl)))
                ev.evaluate(n_jobs=1)
                out_rows.append(_extract(ev, req_n, "inference_reg" if reg else "inference_cls", f"{'+'.join(aux)} -> {secret}", meta))
        except Exception as exc:
            out_rows.append(_zero_row(req_n, kind, str(spec.get("secret", spec.get("aux_cols", kind))), meta, f"{type(exc).__name__}: {str(exc)[:80]}"))

result = {
    "anonymeter_version": importlib.metadata.version("anonymeter"),
    "numpy_version": importlib.metadata.version("numpy"),
    "pandas_version": importlib.metadata.version("pandas"),
    "scipy_version": importlib.metadata.version("scipy"),
    "rows": out_rows,
}
Path(sys.argv[2]).write_text(json.dumps(result))
'''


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
        worker_p = tmp_dir / "worker.py"
        cfg_p.write_text(json.dumps({"jobs": serialized_jobs}))
        worker_p.write_text(_WORKER_SCRIPT)
        proc = subprocess.run(
            [str(ANONYMETER_PYTHON), str(worker_p), str(cfg_p), str(out_p)],
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Anonymeter worker failed (exit {proc.returncode}): {proc.stderr[-1500:]}")
        return json.loads(out_p.read_text())
