"""Portable model serialization: TOML (primary format) and JSON (secondary).

TOML has no native null value, so `None` entries are omitted when writing
(`exclude_none=True` plus a recursive cleanup for free-form dictionaries such
as `metadata.fit_summary`). Every optional field in the schema defaults to
`None`, so loading restores the omitted values and the round trip
`model -> TOML -> model` preserves exact equality and `model_digest`.

Only safe parsers are used (stdlib `tomllib` and `json`); never pickle.
"""

from __future__ import annotations

import json
import tomllib
from typing import Any, Literal

import tomli_w

from caligo.core.schema import PortableModel

ModelFormat = Literal["toml", "json"]


def _toml_safe(value: Any) -> Any:
    """Recursively drop `None` values and stringify dict keys for TOML."""
    if isinstance(value, dict):
        return {str(k): _toml_safe(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        items = [_toml_safe(v) for v in value]
        # TOML arrays must be homogeneous; mixed category types are stored as strings.
        if len({type(v) for v in items}) > 1 and all(not isinstance(v, (list, dict)) for v in items):
            return [str(v) for v in items]
        return items
    return value


def dumps_model(model: PortableModel, fmt: ModelFormat = "toml") -> str:
    """Serialize a PortableModel to TOML (default) or JSON text."""
    if fmt == "json":
        return json.dumps(model.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if fmt == "toml":
        payload = _toml_safe(model.model_dump(mode="json", exclude_none=True))
        return tomli_w.dumps(payload)
    raise ValueError(f"Unsupported model format: {fmt}")


def loads_model_dict(content: str) -> dict[str, Any]:
    """Parse TOML or JSON model text into a dict (JSON is detected by a leading '{')."""
    text = content.lstrip("\ufeff").strip()
    if not text:
        raise ValueError("Empty model artifact")
    try:
        raw = json.loads(text) if text.startswith("{") else tomllib.loads(text)
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Invalid TOML/JSON model artifact: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Invalid portable model format: expected a TOML/JSON table")
    return raw


def loads_model(content: str) -> PortableModel:
    """Parse and validate TOML or JSON model text into a PortableModel."""
    return PortableModel.model_validate(loads_model_dict(content))
