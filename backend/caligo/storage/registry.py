"""Local file-based Portable Model Registry with immutable revisions and safe TOML/JSON I/O.

Portable artifacts are stored as `v<revision>.caligo.toml` (TOML is the primary
format; JSON is supported for import/export). Never uses pickle or arbitrary code
execution. Validates every model via Pydantic v2 and verifies SHA-256 digest
integrity on import/load. Legacy `v<revision>.caligo.yaml` files from earlier
versions are migrated to TOML once, on registry startup.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

from caligo.core.schema import PortableModel
from caligo.core.serialization import ModelFormat, dumps_model, loads_model

MAX_IMPORT_BYTES = 5 * 1024 * 1024  # 5 MB safety limit


# Same characters PortableModel.model_id allows. Anything else (separators, drive
# letters, dots) could point outside the registry folder.
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


class InvalidModelIdError(FileNotFoundError):
    """The id cannot name a model, so no model with that id exists."""


def default_data_dir() -> Path:
    env = os.environ.get("CALIGO_DATA_DIR")
    if env:
        return Path(env)
    # Source and editable installs share the repository's existing registry.
    # A regular install keeps its previous package-relative location.
    root = Path(__file__).resolve().parents[2]
    if root.name == "backend" and (root / "pyproject.toml").is_file():
        root = root.parent
    return root / "data" / "models"


def _migrate_legacy_yaml(root: Path) -> list[str]:
    """Convert legacy .caligo.yaml revisions to .caligo.toml (skipped if PyYAML is absent)."""
    legacy = sorted(root.glob("*/v*.caligo.yaml"))
    if not legacy:
        return []
    try:
        import yaml  # optional: only needed to read pre-TOML artifacts
    except ImportError:
        return []
    migrated: list[str] = []
    for path in legacy:
        target = path.with_name(path.name.replace(".caligo.yaml", ".caligo.toml"))
        if not target.exists():
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            model = PortableModel.model_validate(raw)
            target.write_text(dumps_model(model, "toml"), encoding="utf-8")
        path.unlink()
        migrated.append(str(target))
    return migrated


class ModelRegistry:
    """Stores immutable PortableModel revisions as safe TOML files on disk."""

    # A library may hold many models with the same entity name; a project may not.
    unique_entity_names = False

    def problem_summary(self) -> str:
        """Text to append to "not found" errors. Only a project has broken files to report."""
        return ""

    def load_errors(self) -> list[str]:
        """Why some models cannot be served. The library only holds models it saved itself."""
        return []

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.root = Path(root_dir) if root_dir else default_data_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        _migrate_legacy_yaml(self.root)

    def _model_dir(self, model_id: str) -> Path:
        if not _MODEL_ID_RE.fullmatch(model_id):
            raise InvalidModelIdError(f"Model '{model_id}' not found")
        return self.root / model_id

    def list_revisions(self, model_id: str) -> list[int]:
        try:
            mdir = self._model_dir(model_id)
        except InvalidModelIdError:
            return []
        if not mdir.exists():
            return []
        revs = []
        for p in mdir.glob("v*.caligo.toml"):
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

        path = mdir / f"v{next_rev}.caligo.toml"
        path.write_text(dumps_model(saved, "toml"), encoding="utf-8")
        return saved

    def get(self, model_id: str, revision: int | None = None) -> PortableModel:
        revs = self.list_revisions(model_id)
        if not revs:
            raise FileNotFoundError(f"Model '{model_id}' not found")
        rev = revision if revision is not None else max(revs)
        path = self._model_dir(model_id) / f"v{rev}.caligo.toml"
        if not path.exists():
            raise FileNotFoundError(f"Model '{model_id}' revision {rev} not found")
        return loads_model(path.read_text(encoding="utf-8"))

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
        try:
            mdir = self._model_dir(model_id)
        except InvalidModelIdError:
            return False
        if not mdir.exists():
            return False
        shutil.rmtree(mdir)
        return True

    def export_text(
        self, model_id: str, fmt: ModelFormat = "toml", revision: int | None = None
    ) -> str:
        return dumps_model(self.get(model_id, revision), fmt)

    def import_text(self, content: str) -> PortableModel:
        if len(content.encode("utf-8")) > MAX_IMPORT_BYTES:
            raise ValueError("Import artifact exceeds 5 MB safety limit")
        model = loads_model(content)
        if model.model_digest and model.model_digest != model.compute_digest():
            raise ValueError(
                f"Portable model digest mismatch (file={model.model_digest}, computed={model.compute_digest()})"
            )
        return self.save(model)
