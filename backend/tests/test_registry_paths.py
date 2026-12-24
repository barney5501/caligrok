"""A model id must never reach a path outside the registry folder."""

from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from caligo.api.app import create_app


@pytest.mark.parametrize("make_id", [str, lambda p: "..\\" + p.name, lambda p: "."])
def test_delete_cannot_reach_outside_the_registry(tmp_path: Path, make_id):
    outside = tmp_path / "outside"
    outside.mkdir()
    registry = tmp_path / "registry"
    client = TestClient(create_app(data_dir=registry))

    response = client.delete("/api/v1/models/" + quote(make_id(outside), safe="").replace(".", "%2E"))

    assert response.status_code == 404
    assert outside.is_dir()
    assert registry.is_dir()
