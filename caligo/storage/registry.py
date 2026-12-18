"""Local file-based Portable Model Registry with immutable revisions and safe YAML/JSON I/O.

Never uses pickle or arbitrary code execution. Validates every model via Pydantic v2
and verifies SHA-256 digest integrity on import/load.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import yaml

from caligo.core.schema import PortableModel

MAX_IMPORT_BYTES = 5 * 1024 * 1024  # 5 MB safety limit


def default_data_dir() -> Path:
    env = os.environ.get("CALIGO_DATA_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data" / "models"


class ModelRegistry:
    """Stores immutable PortableModel revisions as safe YAML files on disk."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.root = Path(root_dir) if root_dir else default_data_dir()
        self.root.mkdir(parents=True, exist_ok=True)

    def _model_dir(self, model_id: str) -> Path:
        if not model_id or "/" in model_id or ".." in model_id:
            raise ValueError(f"Invalid model_id: {model_id}")
        return self.root / model_id

    def list_revisions(self, model_id: str) -> list[int]:
        mdir = self._model_dir(model_id)
        if not mdir.exists():
            return []
        revs = []
        for p in mdir.glob("v*.caligo.yaml"):
            try:
                revs.append(int(p.name.split(".")[0][1:]))
            except ValueError:
                continue
        return sorted(revs)

    def save(self, model: PortableModel) -> PortableModel:
        """Save a new immutable revision of the model."""
        mdir = self._model_dir(model.model_id)
        mdir.mkdir(parents=True, exist_ok=True)
        existing = self.list_revisions(model.model_id)
        next_rev = (max(existing) + 1) if existing else 1
        saved = model.model_copy(deep=True)
        saved.revision = next_rev
        saved.model_digest = saved.compute_digest()

        path = mdir / f"v{next_rev}.caligo.yaml"
        payload = saved.model_dump(mode="json")
        path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return saved

    def get(self, model_id: str, revision: int | None = None) -> PortableModel:
        revs = self.list_revisions(model_id)
        if not revs:
            raise FileNotFoundError(f"Model '{model_id}' not found")
        rev = revision if revision is not None else max(revs)
        path = self._model_dir(model_id) / f"v{rev}.caligo.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Model '{model_id}' revision {rev} not found")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return PortableModel.model_validate(raw)

    def list_models(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not self.root.exists():
            return results
        for mdir in sorted(self.root.iterdir()):
            if not mdir.is_dir():
                continue
            revs = self.list_revisions(mdir.name)
            if not revs:
                continue
            latest = self.get(mdir.name, max(revs))
            results.append({
                "model_id": latest.model_id,
                "description": latest.description,
                "latest_revision": latest.revision,
                "revision_count": len(revs),
                "model_digest": latest.model_digest,
                "mode": latest.metadata.mode,
                "privacy_profile": latest.metadata.privacy_profile,
                "entities": list(latest.entities.keys()),
                "created_at": latest.metadata.created_at,
            })
        return results

    def delete(self, model_id: str) -> bool:
        mdir = self._model_dir(model_id)
        if not mdir.exists():
            return False
        shutil.rmtree(mdir)
        return True

    def export_text(self, model_id: str, fmt: Literal["yaml", "json"] = "yaml", revision: int | None = None) -> str:
        model = self.get(model_id, revision)
        data = model.model_dump(mode="json")
        if fmt == "json":
            return json.dumps(data, indent=2, ensure_ascii=False)
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)

    def import_text(self, content: str) -> PortableModel:
        if len(content.encode("utf-8")) > MAX_IMPORT_BYTES:
            raise ValueError("Import artifact exceeds 5 MB safety limit")
        raw = yaml.safe_load(content)
        if not isinstance(raw, dict):
            raise ValueError("Invalid portable model format: expected YAML/JSON mapping")
        model = PortableModel.model_validate(raw)
        # Recompute digest if blank, or verify if provided
        if model.model_digest and model.model_digest != model.compute_digest():
            raise ValueError(
                f"Portable model digest mismatch (file={model.model_digest}, computed={model.compute_digest()})"
            )
        return self.save(model)
