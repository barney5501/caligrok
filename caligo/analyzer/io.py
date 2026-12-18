"""Offline data loaders for CSV, JSON records, and multi-table JSON payloads."""

from __future__ import annotations

import csv
import io
import json
from typing import Any


def _coerce_scalar(val: str) -> Any:
    s = val.strip()
    if s == "" or s.lower() in {"null", "none", "nan", "na"}:
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        return s


def parse_csv_text(csv_text: str) -> list[dict[str, Any]]:
    """Parse CSV text into typed Python record dicts."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    records: list[dict[str, Any]] = []
    for row in reader:
        records.append({k.strip(): _coerce_scalar(v or "") for k, v in row.items() if k is not None})
    return records


def parse_json_payload(payload: Any, default_entity: str = "records") -> dict[str, list[dict[str, Any]]]:
    """Normalize JSON input into {entity_name: [records...]}."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, list):
        return {default_entity: [dict(r) for r in payload]}
    if isinstance(payload, dict):
        # Multi-table dict: {"departments": [...], "employees": [...]}
        if all(isinstance(v, list) for v in payload.values()):
            return {str(k): [dict(r) for r in v] for k, v in payload.items()}
        raise ValueError("JSON dict payload must map entity names to lists of records")
    raise ValueError("Unsupported JSON payload format")
