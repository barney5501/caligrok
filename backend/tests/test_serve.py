"""`caligo serve`: the API over a project's caligo/*.caligo.toml files."""

import json

import pytest
from fastapi.testclient import TestClient

from caligo.api.app import create_app
from caligo.cli import main
from caligo.storage.project import ProjectRegistry

SHOP = """\
model_id = "shop"

[entities.customers]
count = 5

[entities.customers.fields.id]
type = "integer"
primary_key = true

[entities.customers.fields.age]
type = "integer"
min = 18
max = 90

[entities.orders]
count = 20
constraints = ["total >= 1"]

[entities.orders.fields.id]
type = "integer"
primary_key = true

[entities.orders.fields.customer_id]
type = "integer"
reference = "customers.id"

[entities.orders.fields.total]
type = "float"
min = 1
max = 500
"""


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "caligo"
    path.mkdir()
    (path / "shop.caligo.toml").write_text(SHOP, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def ui_dir(tmp_path_factory, monkeypatch):
    """An empty stand-in for the built UI, so no test depends on a real build."""
    path = tmp_path_factory.mktemp("ui")
    monkeypatch.setattr("caligo.api.app.UI_DIR", path)
    return path


def build_ui(ui_dir):
    (ui_dir / "assets").mkdir()
    (ui_dir / "index.html").write_text("<title>built UI</title>", encoding="utf-8")
    (ui_dir / "assets" / "index-abc123.js").write_text("export {}", encoding="utf-8")


@pytest.fixture
def client(folder):
    return TestClient(create_app(registry=ProjectRegistry(folder)))


def records(client, ref="orders", query="size=10&seed=3"):
    response = client.get(f"/entities/{ref}/generate?{query}")
    assert response.status_code == 200, response.text
    return response.json()["records"]


def snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.parent.rglob("*") if p.is_file()}


def test_serves_the_files_without_writing_anything(folder, client):
    before = snapshot(folder)

    listed = client.get("/entities").json()["entities"]
    assert [item["id"] for item in listed] == ["shop:customers", "shop:orders"]
    assert len(records(client)) == 10
    assert all(row["age"] > 40 for row in records(client, "customers", "size=10&age_gt=40"))
    assert snapshot(folder) == before
    assert [p.name for p in folder.parent.iterdir()] == ["caligo"]


def test_without_a_built_ui_the_root_redirects_to_the_entities(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/entities"


def test_a_built_ui_is_served_at_the_root(folder, ui_dir):
    build_ui(ui_dir)
    client = TestClient(create_app(registry=ProjectRegistry(folder)))

    page = client.get("/", follow_redirects=False)
    script = client.get("/assets/index-abc123.js")

    assert page.status_code == 200
    assert "built UI" in page.text
    assert script.headers["content-type"].startswith("text/javascript")
    # The mount at "/" must not hide the API.
    assert client.get("/entities").json()["entities"]
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_an_edit_is_picked_up_by_the_next_request(folder, client):
    path = folder / "shop.caligo.toml"
    digest = client.get("/entities/orders/config").json()["model_digest"]

    path.write_text(SHOP.replace("max = 500", "max = 5"), encoding="utf-8")

    assert all(row["total"] <= 5 for row in records(client))
    assert client.get("/entities/orders/config").json()["model_digest"] != digest

    path.unlink()
    assert client.get("/entities/orders/generate").status_code == 404


def test_a_stored_digest_is_ignored(folder, client):
    """A digest left over from before a hand edit must not decide the data."""
    fresh = records(client)
    stale = SHOP.replace('model_id = "shop"\n', 'model_id = "shop"\nmodel_digest = "0123456789abcdef"\n')
    (folder / "shop.caligo.toml").write_text(stale, encoding="utf-8")

    assert records(client) == fresh


@pytest.mark.parametrize(
    ("old", "new", "line", "message"),
    [
        ("count = 20", "count = = 20", 16, "Invalid value"),
        ('type = "float"', 'type = "money"', 28, "entities.orders.fields.total.type"),
        ('"customers.id"', '"clients.id"', 25, "'clients.id' is not a field in this file"),
        ('["total >= 1"]', '["totl >= 1"]', 17, "uses unknown field(s) totl"),
    ],
)
def test_a_broken_file_is_reported_with_its_line(folder, client, capsys, old, new, line, message):
    (folder / "bad.caligo.toml").write_text(
        SHOP.replace('"shop"', '"bad"').replace(old, new), encoding="utf-8"
    )

    assert len(records(client)) == 10  # the good file keeps working
    missing = client.get("/entities/bad:orders/generate")

    assert missing.status_code == 404
    for text in (missing.json()["detail"], capsys.readouterr().err):
        assert f"bad.caligo.toml:{line}:" in text
        assert message in text


def test_the_model_list_carries_the_load_errors(folder, client):
    assert client.get("/api/v1/models").json()["errors"] == []
    broken = folder / "bad.caligo.toml"
    broken.write_text(SHOP.replace('"shop"', '"bad"').replace("count = 20", "count = = 20"), encoding="utf-8")

    listed = client.get("/api/v1/models").json()

    assert [m["model_id"] for m in listed["models"]] == ["shop"]
    (error,) = listed["errors"]
    assert "bad.caligo.toml:16:" in error

    broken.unlink()
    assert client.get("/api/v1/models").json()["errors"] == []


def test_an_unknown_dependency_field_is_reported(folder, client):
    dependency = """
[[entities.orders.dependencies]]
type = "cpt"
target = "nope"
parents = ["total"]
table = {}
"""
    (folder / "shop.caligo.toml").write_text(SHOP + dependency, encoding="utf-8")

    detail = client.get("/entities/orders/generate").json()["detail"]

    assert f"shop.caligo.toml:{SHOP.count(chr(10)) + 2}:" in detail
    assert "unknown field(s) nope" in detail


def test_one_entity_name_in_two_files_must_be_qualified(folder, client):
    (folder / "other.caligo.toml").write_text(SHOP.replace('"shop"', '"other"'), encoding="utf-8")

    response = client.get("/entities/orders/generate")

    assert response.status_code == 422
    assert "'other:orders', 'shop:orders'" in response.json()["detail"]
    assert len(records(client, "shop:orders")) == 10


def test_one_model_id_in_two_files_is_refused(folder, client):
    (folder / "copy.caligo.toml").write_text(SHOP, encoding="utf-8")

    response = client.get("/entities/orders/generate")

    assert response.status_code == 404
    assert "model_id 'shop' is used by" in response.json()["detail"]


def test_models_are_not_added_imported_or_deleted(folder, client):
    before = snapshot(folder)
    exported = client.get("/api/v1/models/shop/export").text

    refused = [
        client.delete("/api/v1/models/shop"),
        client.post("/api/v1/models/design", json={"toml_text": exported}),
        client.post("/api/v1/models/import", json={"content": exported}),
        client.post("/api/v1/models/learn", json={"model_id": "x", "data": [{"a": 1}, {"a": 2}]}),
        client.post("/api/v1/demo/bootstrap"),
    ]

    assert [r.status_code for r in refused] == [403] * 5
    assert snapshot(folder) == before


def test_serve_listens_locally_only(folder, monkeypatch, capsys):
    started = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **options: started.update(options))
    monkeypatch.chdir(folder.parent)

    assert main(["serve", "--port", "8123"]) == 0
    assert started == {"host": "127.0.0.1", "port": 8123}
    assert "shop: customers, orders" in capsys.readouterr().out


@pytest.mark.parametrize("built", [False, True])
def test_serve_says_how_to_build_a_missing_ui(folder, ui_dir, monkeypatch, capsys, built):
    if built:
        build_ui(ui_dir)
    monkeypatch.setattr("uvicorn.run", lambda app, **options: None)
    monkeypatch.chdir(folder.parent)

    assert main(["serve"]) == 0
    assert ("pnpm build:package" in capsys.readouterr().out) is not built


def test_serve_needs_model_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["serve"]) == 1
    assert "no *.caligo.toml files" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_generate_command_gives_the_same_data_as_serve(folder, client, capsys):
    path = folder / "shop.caligo.toml"
    path.write_text(SHOP.replace('model_id = "shop"\n', 'model_id = "shop"\nmodel_digest = "stale"\n'), encoding="utf-8")

    assert main(["generate", "--model", str(path), "--seed", "3", "--rows", "10"]) == 0
    printed = json.loads(capsys.readouterr().out)

    assert printed["data"]["customers"] == records(client, "customers")
