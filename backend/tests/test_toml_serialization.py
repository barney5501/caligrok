"""Tests for TOML portable-model serialization (primary format) and JSON (secondary)."""

import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from caligo.analyzer.learner import learn_portable_model
from caligo.api.app import create_app
from caligo.core.schema import PortableModel
from caligo.core.serialization import dumps_model, loads_model
from caligo.examples.demo_data import build_demo_model, build_demo_source_dataset
from caligo.storage.registry import ModelRegistry, default_data_dir


def _learned_model() -> PortableModel:
    return learn_portable_model(build_demo_source_dataset(120, seed=5), model_id="learned_roundtrip")


@pytest.mark.parametrize("factory", [build_demo_model, _learned_model])
def test_toml_round_trip_preserves_model_and_digest(factory):
    model = factory()
    text = dumps_model(model, "toml")
    # TOML has no null: None fields are omitted
    assert not any(line.split("=")[-1].strip() == "null" for line in text.splitlines() if "=" in line)
    raw = tomllib.loads(text)
    assert raw["model_id"] == model.model_id

    restored = loads_model(text)
    assert restored == model
    assert restored.model_digest == model.model_digest
    assert restored.compute_digest() == model.compute_digest()
    # Serializing again is stable
    assert dumps_model(restored, "toml") == text


def test_json_round_trip_still_supported():
    model = build_demo_model()
    restored = loads_model(dumps_model(model, "json"))
    assert restored == model


def test_invalid_artifact_is_rejected():
    with pytest.raises(ValueError):
        loads_model("this is = not valid = = toml")


def test_registry_location_is_independent_of_working_directory(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CALIGO_DATA_DIR", raising=False)
    assert default_data_dir() == Path(__file__).resolve().parents[2] / "data" / "models"

    monkeypatch.setenv("CALIGO_DATA_DIR", str(tmp_path))
    assert default_data_dir() == tmp_path


def test_registry_stores_caligo_toml(tmp_path: Path):
    reg = ModelRegistry(tmp_path)
    saved = reg.save(build_demo_model())
    files = list((tmp_path / "employee_management").iterdir())
    assert [p.name for p in files] == ["v1.caligo.toml"]
    loaded = reg.get("employee_management")
    assert loaded == saved
    assert loaded.model_digest == saved.model_digest


def test_registry_migrates_legacy_yaml(tmp_path: Path):
    pytest.importorskip("yaml", reason="legacy migration only runs when PyYAML is installed")
    import json

    legacy_dir = tmp_path / "employee_management"
    legacy_dir.mkdir()
    original = build_demo_model()
    import yaml

    (legacy_dir / "v1.caligo.yaml").write_text(yaml.safe_dump(json.loads(original.model_dump_json())))
    reg = ModelRegistry(tmp_path)
    assert reg.list_revisions("employee_management") == [1]
    assert reg.get("employee_management").model_digest == original.model_digest
    assert not (legacy_dir / "v1.caligo.yaml").exists()


def test_design_preview_export_import_toml_via_api(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path))
    model = build_demo_model("api_toml_model")

    preview = client.post("/api/v1/models/preview", json={"model": model.model_dump(mode="json")})
    assert preview.status_code == 200
    assert preview.headers["content-type"].startswith("application/toml")
    assert client.get("/api/v1/models").json()["models"] == []  # preview does not save

    designed = client.post("/api/v1/models/design", json={"toml_text": preview.text})
    assert designed.status_code == 201
    digest = designed.json()["model"]["model_digest"]
    assert digest == model.compute_digest()

    exported = client.get("/api/v1/models/api_toml_model/export")  # default format = toml
    assert exported.status_code == 200
    assert tomllib.loads(exported.text)["model_digest"] == digest
    assert loads_model(exported.text).model_digest == digest

    exported_json = client.get("/api/v1/models/api_toml_model/export?format=json")
    assert exported_json.status_code == 200
    assert exported_json.json()["model_digest"] == digest

    imported = client.post("/api/v1/models/import", json={"content": exported.text})
    assert imported.status_code == 201
    assert imported.json()["model"]["revision"] == 2
    # Import stores a new revision; the digest covers the revision number, so compare
    # the artifact content by re-loading and checking full model equality.
    reloaded = loads_model(client.get("/api/v1/models/api_toml_model/export?revision=2").text)
    designed_model = loads_model(exported.text)
    assert reloaded.revision == 2
    assert reloaded.entities == designed_model.entities
    assert reloaded.model_digest == reloaded.compute_digest()

    assert client.get("/api/v1/models/api_toml_model/export?format=yaml").status_code == 422


def test_web_ui_is_served_with_builder(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path))
    index = client.get("/")
    assert index.status_code == 200
    assert "Schema Builder" in index.text
    assert 'src="/static/builder.js"' in index.text
    assert "yaml" not in index.text.lower()
    builder = client.get("/static/builder.js")
    assert builder.status_code == 200
    assert "buildModelFromBuilder" in builder.text
    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200
    assert "yaml" not in app_js.text.lower()
