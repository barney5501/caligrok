"""Models read straight from a project's `caligo/*.caligo.toml` files (`caligo serve`).

The files are the source of truth: nothing is imported, copied or written. Each access
reads the folder again and re-parses only the files whose content changed, so an edit
shows up on the next request.
"""

from __future__ import annotations

import ast
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from caligo.core.constraints import validate_expression
from caligo.core.schema import (
    CPTDependency,
    GaussianCopulaDependency,
    PortableModel,
)
from caligo.generator.engine import get_compiled_entity
from caligo.privacy.engine import audit_portable_model
from caligo.storage.registry import ModelRegistry

PATTERN = "*.caligo.toml"

Loc = tuple[Any, ...]


class ReadOnlyProjectError(Exception):
    """A project server never changes the project's files."""

    def __init__(self) -> None:
        super().__init__(
            "This server reads the project's .caligo.toml files and does not change them. "
            "Edit the files instead."
        )


@dataclass
class _File:
    content: bytes
    model: PortableModel | None = None
    errors: list[str] = field(default_factory=list)  # keep the model from being served
    warnings: list[str] = field(default_factory=list)


class ProjectRegistry(ModelRegistry):
    """Read-only registry over one folder of model files."""

    unique_entity_names = True

    def __init__(self, folder: Path | str) -> None:
        # Deliberately not calling super().__init__: it creates and migrates folders.
        self.root = Path(folder)
        self._files: dict[Path, _File] = {}
        self._reported: set[str] = set()

    # --- reading ------------------------------------------------------------

    def _scan(self) -> tuple[dict[str, PortableModel], list[str]]:
        """Return the servable models by id, and the errors of everything else."""
        files: dict[Path, _File] = {}
        for path in sorted(self.root.glob(PATTERN)):
            try:
                content = path.read_bytes()
            except OSError as exc:
                files[path] = _File(b"", errors=[f"{_shown(path)}: cannot read ({exc.strerror})"])
                continue
            previous = self._files.get(path)
            files[path] = previous if previous and previous.content == content else _load(path, content)
        self._files = files

        by_id: dict[str, list[tuple[Path, PortableModel]]] = {}
        for path, loaded in files.items():
            if loaded.model:
                by_id.setdefault(loaded.model.model_id, []).append((path, loaded.model))

        errors = [e for loaded in files.values() for e in loaded.errors]
        warnings = [w for loaded in files.values() for w in loaded.warnings]
        models: dict[str, PortableModel] = {}
        entity_files: dict[str, list[str]] = {}
        for model_id, found in by_id.items():
            if len(found) > 1:
                names = " and ".join(_shown(path) for path, _ in found)
                errors.append(f"model_id '{model_id}' is used by {names}; give each file its own")
                continue
            path, models[model_id] = found[0]
            for entity in models[model_id].entities:
                entity_files.setdefault(entity, []).append(_shown(path))
        for entity, names in entity_files.items():
            if len(names) > 1:
                warnings.append(
                    f"entity '{entity}' is in {' and '.join(names)}; request it as <model_id>:{entity}"
                )

        # Print each message once, and again if it comes back after being fixed.
        messages = errors + warnings
        for message in messages:
            if message not in self._reported:
                print(f"caligo: {message}", file=sys.stderr, flush=True)
        self._reported = set(messages)
        return models, errors

    def load_errors(self) -> list[str]:
        return self._scan()[1]

    def problem_summary(self) -> str:
        errors = self.load_errors()
        return f". Files that could not be loaded: {' | '.join(errors)}" if errors else ""

    def get(self, model_id: str, revision: int | None = None) -> PortableModel:
        model = self._scan()[0].get(model_id)
        if model is None:
            raise FileNotFoundError(f"Model '{model_id}' not found{self.problem_summary()}")
        if revision is not None and revision != model.revision:
            raise FileNotFoundError(f"Model '{model_id}' revision {revision} not found")
        return model

    def list_revisions(self, model_id: str) -> list[int]:
        model = self._scan()[0].get(model_id)
        return [model.revision] if model else []

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": model.model_id,
                "description": model.description,
                "latest_revision": model.revision,
                "revision_count": 1,
                "model_digest": model.model_digest,
                "mode": model.metadata.mode,
                "privacy_profile": model.metadata.privacy_profile,
                "entities": list(model.entities),
                "created_at": model.metadata.created_at,
            }
            for _, model in sorted(self._scan()[0].items())
        ]

    # --- writing is refused -------------------------------------------------

    def save(self, model: PortableModel) -> PortableModel:
        raise ReadOnlyProjectError

    def import_text(self, content: str) -> PortableModel:
        raise ReadOnlyProjectError

    def delete(self, model_id: str) -> bool:
        raise ReadOnlyProjectError


# --- loading one file ---------------------------------------------------------

def _shown(path: Path) -> str:
    """The path as the user would type it."""
    try:
        return Path(os.path.relpath(path)).as_posix()
    except ValueError:  # another drive on Windows
        return path.as_posix()


def _load(path: Path, content: bytes) -> _File:
    name = _shown(path)

    def broken(message: str, line: int | None = None) -> _File:
        where = f"{name}:{line}" if line else name
        return _File(content, errors=[f"{where}: {message}"])

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return broken("the file is not UTF-8 text")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        position = re.search(r" \(at line (\d+), column (\d+)\)", str(exc))
        if not position:
            return broken(str(exc))
        return broken(f"{str(exc)[: position.start()]} (column {position[2]})", int(position[1]))
    try:
        model = PortableModel.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = _without_union_tag(first["loc"])
        more = f" (and {exc.error_count() - 1} more)" if exc.error_count() > 1 else ""
        return broken(f"{_dotted(loc)}: {first['msg']}{more}", _line_of(text, loc))

    # A stored digest goes stale when the file is edited by hand. It seeds the
    # generator, so always derive it from what the file says now.
    model.model_digest = model.compute_digest()

    problems = _reference_errors(model)
    if problems:
        loc, message = problems[0]
        more = f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""
        return broken(f"{_dotted(loc)}: {message}{more}", _line_of(text, loc))
    try:
        for entity in model.entities:
            get_compiled_entity(model, entity)
    except Exception as exc:
        return broken(f"cannot prepare the generator: {exc!r}")

    warnings = [
        f"{name}: sanitizer: {finding['message']}"
        for finding in audit_portable_model(model)["findings"]
        if finding["severity"] == "error"
    ]
    return _File(content, model=model, warnings=warnings)


def _reference_errors(model: PortableModel) -> list[tuple[Loc, str]]:
    """Names that point nowhere. The generator would crash on them or silently ignore them."""
    errors: list[tuple[Loc, str]] = []
    for entity_name, entity in model.entities.items():
        base: Loc = ("entities", entity_name)
        for field_name, spec in entity.fields.items():
            if not spec.reference:
                continue
            parent, _, parent_field = spec.reference.partition(".")
            if parent not in model.entities or parent_field not in model.entities[parent].fields:
                errors.append((
                    (*base, "fields", field_name, "reference"),
                    f"'{spec.reference}' is not a field in this file",
                ))
        for index, dependency in enumerate(entity.dependencies):
            if isinstance(dependency, GaussianCopulaDependency):
                used = [*dependency.fields]
                if dependency.condition_field:
                    used.append(dependency.condition_field)
            elif isinstance(dependency, CPTDependency):
                used = [*dependency.parents, dependency.target]
            else:
                used = [dependency.parent, dependency.target]
            unknown = [name for name in used if name not in entity.fields]
            if unknown:
                errors.append(((*base, "dependencies", index), f"unknown field(s) {', '.join(unknown)}"))
        for expression in entity.constraints:
            names = {n.id for n in ast.walk(validate_expression(expression)) if isinstance(n, ast.Name)}
            unknown = sorted(names - set(entity.fields))
            if unknown:
                errors.append((
                    (*base, "constraints"),
                    f"'{expression}' uses unknown field(s) {', '.join(unknown)}",
                ))
    return errors


# --- finding the line an error is about ----------------------------------------

def _dotted(loc: Loc) -> str:
    return ".".join(str(part) for part in loc)


def _without_union_tag(loc: Loc) -> Loc:
    """Pydantic puts the dependency's type after its index; the file has no such key."""
    parts = list(loc)
    for i in range(len(parts) - 2):
        if parts[i] == "dependencies" and isinstance(parts[i + 1], int):
            del parts[i + 2]
            break
    return tuple(parts)


def _header_keys(node: Any) -> list[str]:
    keys: list[str] = []
    while True:
        if isinstance(node, list):
            node = node[0]
        if not node:
            return keys
        ((key, node),) = node.items()
        keys.append(key)


def _line_of(text: str, loc: Loc) -> int | None:
    """Line of the table header or key that best matches `loc` (the longest prefix)."""
    best_length, best_line = 0, None
    section: Loc = ()
    latest: dict[Loc, int] = {}  # array of tables -> index of its latest element
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if line.startswith("["):
            try:
                keys = _header_keys(tomllib.loads(line))
            except (tomllib.TOMLDecodeError, ValueError, KeyError):
                continue  # part of a multi-line array, not a header
            section = ()
            for i, key in enumerate(keys):
                section += (key,)
                if line.startswith("[[") and i == len(keys) - 1:
                    latest[section] = latest.get(section, -1) + 1
                if section in latest:
                    section += (latest[section],)
            candidate = section
        else:
            key_match = re.match(r"""([A-Za-z0-9_-]+|"[^"]*"|'[^']*')\s*=""", line)
            if not key_match:
                continue
            candidate = (*section, key_match[1].strip("\"'"))
        if len(candidate) > best_length and loc[: len(candidate)] == candidate:
            best_length, best_line = len(candidate), number
    return best_line
