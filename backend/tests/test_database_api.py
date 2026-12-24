"""The database screen's endpoints. The database tests need CALIGO_TEST_DATABASE_URL and are
skipped without it. They work in a schema of their own, which they drop and recreate.
"""

import logging
import os
import sys
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from caligo.api.app import create_app
from caligo.cli import main
from caligo.storage.project import ProjectRegistry
from caligo.storage.registry import ModelRegistry

psycopg = pytest.importorskip("psycopg")

ROOT = Path(__file__).resolve().parents[2]
TEST_URL = os.environ.get("CALIGO_TEST_DATABASE_URL")
SCHEMA = "caligo_database_api_test"
SECRET = "hunter2-SECRET"
ENDPOINTS = ["tables", "model", "preview", "fill"]
SHOP = """\
model_id = "shop"
[entities.customers]
count = 5
[entities.customers.fields.id]
type = "integer"
primary_key = true
"""


@pytest.fixture(autouse=True)
def no_real_database(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture
def url():
    if not TEST_URL:
        pytest.skip("CALIGO_TEST_DATABASE_URL is not set")
    with psycopg.connect(TEST_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
    yield psycopg.conninfo.make_conninfo(TEST_URL, options=f"-c search_path={SCHEMA}")
    with psycopg.connect(TEST_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


@pytest.fixture
def db(url):
    with psycopg.connect(url, autocommit=True) as conn:
        yield conn


@pytest.fixture
def example(db):
    """The example's tables, and one that nothing references."""
    db.execute((ROOT / "examples" / "schema.sql").read_text(encoding="utf-8"))
    db.execute("CREATE TABLE notes (id serial PRIMARY KEY, body text)")


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "caligo"
    path.mkdir()
    return path


def client_for(registry):
    return TestClient(create_app(registry=registry), base_url="http://127.0.0.1:8000")


@pytest.fixture
def client(folder):
    return client_for(ProjectRegistry(folder))


def post(client, path, **body):
    return client.post(f"/api/v1/database/{path}", json=body)


def ok(response):
    assert response.status_code in (200, 201), response.text
    return response.json()


def files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def entities(folder, name):
    return tomllib.loads((folder / name).read_text(encoding="utf-8"))["entities"]


# --- listing and creating --------------------------------------------------------

def test_lists_the_tables_with_their_columns(client, url, example, folder):
    listed = ok(post(client, "tables", url=url))

    tables = {t["name"]: t for t in listed["tables"]}
    assert list(tables) == ["departments", "employees", "notes"]
    assert tables["employees"]["references"] == ["departments"]
    assert tables["departments"]["references"] == []
    columns = {c["name"]: c for c in tables["employees"]["columns"]}
    assert columns["skills"]["type"] == "text[]"
    assert columns["email"]["required"] and not columns["id"]["required"]
    assert listed["file"] == f"{listed['database']}.caligo.toml"
    assert listed["file_exists"] is False
    assert listed["db_schema"] == SCHEMA
    assert files(folder) == {}


def test_a_chosen_table_brings_in_the_one_it_references(client, url, example, folder):
    created = ok(post(client, "model", url=url, tables=["employees"]))

    assert created["added"] == ["departments"]
    assert list(created["tables"]) == ["departments", "employees"]
    assert any("employees.email" in line for line in created["guessed"])
    assert list(entities(folder, created["file"])) == ["departments", "employees"]
    served = client.get("/api/v1/models").json()
    assert served["errors"] == []
    assert served["models"][0]["entities"] == ["departments", "employees"]


def test_references_are_followed_through_another_table(client, url, db, folder):
    db.execute("CREATE TABLE a (id serial PRIMARY KEY)")
    db.execute("CREATE TABLE b (id serial PRIMARY KEY, a_id integer REFERENCES a)")
    db.execute("CREATE TABLE c (id serial PRIMARY KEY, b_id integer REFERENCES b)")

    created = ok(post(client, "model", url=url, tables=["c"]))

    assert created["added"] == ["a", "b"]


def test_a_table_that_is_gone_is_refused(client, url, example, folder):
    response = post(client, "model", url=url, tables=["ghosts"])

    assert response.status_code == 422
    assert "no such table in the database: ghosts" in response.json()["detail"]
    assert files(folder) == {}


def test_an_existing_file_is_kept_unless_asked(client, url, example, folder):
    first = ok(post(client, "model", url=url, tables=["notes"]))
    path = folder / first["file"]
    path.write_text(path.read_text(encoding="utf-8") + "# mine\n", encoding="utf-8")
    before = files(folder)

    assert ok(post(client, "tables", url=url))["file_exists"] is True
    refused = post(client, "model", url=url, tables=["departments"])
    assert refused.status_code == 409
    assert files(folder) == before

    ok(post(client, "model", url=url, tables=["departments"], overwrite=True))
    assert list(entities(folder, first["file"])) == ["departments"]


def test_a_table_another_file_defines_is_refused(client, url, example, folder):
    (folder / "old.caligo.toml").write_text(
        'model_id = "old"\n[entities.departments]\ncount = 1\n', encoding="utf-8"
    )
    before = files(folder)

    listed = ok(post(client, "tables", url=url))
    refused = post(client, "model", url=url, tables=["employees"])  # brings in departments

    assert {t["name"]: t["defined_in"] for t in listed["tables"]}["departments"] == "old.caligo.toml"
    assert refused.status_code == 422
    assert "'departments' is already defined in old.caligo.toml" in refused.json()["detail"]
    assert files(folder) == before
    ok(post(client, "model", url=url, tables=["notes"]))


def test_a_model_id_another_file_uses_is_refused(client, url, example, folder):
    model_id = ok(post(client, "tables", url=url))["file"].removesuffix(".caligo.toml")
    (folder / "renamed.caligo.toml").write_text(f'model_id = "{model_id}"\n', encoding="utf-8")

    refused = post(client, "model", url=url, tables=["notes"])

    assert refused.status_code == 422
    assert "renamed.caligo.toml already uses model_id" in refused.json()["detail"]


def test_the_servers_database_url_can_be_used_without_being_sent(client, url, example, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", url)

    status = client.get("/api/v1/database")
    listed = ok(post(client, "tables", url=None))

    assert status.json()["env_url"] is True
    assert url not in status.text
    assert len(listed["tables"]) == 3


def test_the_database_error_is_shown_as_on_the_command_line(client, url, db, folder):
    db.execute("CREATE SCHEMA IF NOT EXISTS caligo_database_api_test")
    role = psycopg.conninfo.make_conninfo(TEST_URL, options="-c search_path=nowhere")

    response = post(client, "tables", url=role)

    assert response.status_code == 422
    assert "has no current schema" in response.json()["detail"]


# --- filling ---------------------------------------------------------------------

def counts(db, *tables):
    return [db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in tables]


def client_mark(folder):
    """The mark a preview of these files carries."""
    from caligo.api.database import _load

    return _load(folder)[1]


@pytest.fixture
def created(client, url, example):
    return ok(post(client, "model", url=url, tables=["employees"]))


def test_the_preview_says_what_will_happen_without_doing_it(client, url, db, created):
    preview = ok(post(client, "preview", url=url))

    assert preview["tables"] == [
        {"name": "departments", "rows": 0, "insert": 100},
        {"name": "employees", "rows": 0, "insert": 100},
    ]
    assert preview["add_problem"] is None
    assert counts(db, "departments", "employees") == [0, 0]


def test_fills_empty_tables(client, url, db, created):
    mark = ok(post(client, "preview", url=url))["models"]

    filled = ok(post(client, "fill", url=url, models=mark))

    assert filled["inserted"] == {"departments": 100, "employees": 100}
    assert counts(db, "departments", "employees", "notes") == [100, 100, 0]


def test_tables_with_rows_are_refused_unless_rows_are_to_be_added(client, url, db, created):
    mark = ok(post(client, "preview", url=url))["models"]
    ok(post(client, "fill", url=url, models=mark))

    assert [t["rows"] for t in ok(post(client, "preview", url=url))["tables"]] == [100, 100]
    refused = post(client, "fill", url=url, models=mark)
    assert refused.status_code == 422
    assert "these tables already have rows: departments (100), employees (100)" in refused.json()["detail"]
    assert counts(db, "departments", "employees") == [100, 100]

    ok(post(client, "fill", url=url, models=mark, add=True))
    assert counts(db, "departments", "employees") == [200, 200]


def test_there_is_no_way_to_empty_a_table(client, url, db, created):
    mark = ok(post(client, "preview", url=url))["models"]
    ok(post(client, "fill", url=url, models=mark))

    refused = post(client, "fill", url=url, models=mark, reset=True)

    assert refused.status_code == 422
    assert counts(db, "departments", "employees") == [100, 100]


def test_a_model_changed_after_the_preview_is_not_filled(client, url, db, folder, created):
    mark = ok(post(client, "preview", url=url))["models"]
    path = folder / created["file"]
    path.write_text(path.read_text(encoding="utf-8").replace("count = 100", "count = 7"), encoding="utf-8")

    refused = post(client, "fill", url=url, models=mark)

    assert refused.status_code == 409
    assert counts(db, "departments", "employees") == [0, 0]


def test_the_servers_error_is_the_command_lines(client, url, db, created):
    db.execute("ALTER TABLE departments ADD CONSTRAINT nothing CHECK (budget_k < 0)")
    mark = ok(post(client, "preview", url=url))["models"]

    refused = post(client, "fill", url=url, models=mark)

    detail = refused.json()["detail"]
    assert refused.status_code == 422
    assert detail.startswith("Nothing was changed. The database said: new row for relation")
    assert 'violates check constraint "nothing". Failing row contains' in detail
    assert counts(db, "departments", "employees") == [0, 0]


def test_a_database_that_does_not_match_is_explained(client, url, db, created):
    db.execute("DROP TABLE employees")

    refused = post(client, "preview", url=url)

    assert refused.status_code == 422
    assert "table 'employees' does not exist" in refused.json()["detail"]


def test_without_model_files_there_is_nothing_to_fill(client):
    refused = post(client, "preview", url="postgresql://localhost/x")

    assert refused.status_code == 422
    assert "no *.caligo.toml files" in refused.json()["detail"]


# --- without a database ----------------------------------------------------------

def test_status_without_a_database_url(client):
    status = client.get("/api/v1/database").json()

    assert status["driver"] is True
    assert status["env_url"] is False
    refused = post(client, "tables")
    assert refused.status_code == 422
    assert "no DATABASE_URL" in refused.json()["detail"]


def test_an_empty_url_does_not_fall_back_to_the_environment(client, monkeypatch):
    monkeypatch.setenv("PGHOST", "127.0.0.1")

    response = post(client, "tables", url="  ")

    assert response.status_code == 422
    assert response.json()["detail"] == "Enter a database URL"


def test_without_the_driver_the_screen_says_how_to_install_it(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg", None)
    for name in ("caligo.database.init", "caligo.database.seed"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    status = client.get("/api/v1/database").json()
    response = post(client, "tables", url="postgresql://localhost/x")

    assert status["driver"] is False
    assert "caligo/backend[postgres]" in status["install"]
    assert response.status_code == 501


@pytest.mark.parametrize(
    "headers",
    [{"origin": "http://evil.example"}, {"host": "evil.example"}, {"sec-fetch-site": "cross-site"}],
)
def test_another_sites_page_is_refused(client, folder, headers):
    responses = [client.get("/api/v1/database", headers=headers)] + [
        client.post(
            f"/api/v1/database/{path}", json={"url": None, "tables": ["a"], "models": "x"}, headers=headers
        )
        for path in ENDPOINTS
    ]

    assert [r.status_code for r in responses] == [403] * len(responses)


def test_only_a_project_server_connects(tmp_path):
    client = client_for(ModelRegistry(root_dir=tmp_path))

    assert client.get("/api/v1/database").status_code == 403
    assert post(client, "tables", url="postgresql://localhost/x").status_code == 403


BAD_URLS = [
    f"postgresql://user:{SECRET}@127.0.0.1:1/db",
    f"postgresql://user:{SECRET}@@127.0.0.1:1/db",
    f"postgresql://user:a?{SECRET}@127.0.0.1:1/db",
    f"postgresql://user:{SECRET}@127.0.0.1:notaport/db",
    f"postgresql:/user:{SECRET}@127.0.0.1/db",
    f"password={SECRET} nonsense",
    f"postgresql://user:{SECRET}\x00@127.0.0.1:1/db",
    f"postgresql://user:{SECRET}\ud800@127.0.0.1:1/db",
]


def bad_bodies():
    """Requests that fail before, during and after validation."""
    url = f"postgresql://user:{SECRET}@127.0.0.1:1/db"
    bodies = [{"url": u, "tables": ["a"], "models": "x"} for u in BAD_URLS]
    bodies += [
        {"url": [url], "tables": ["a"]},
        {"url": {url: url}, "tables": ["a"]},
        {"url": url, "tables": url},
        {"url": url, "tables": []},
        {"url": url, "tables": ["a"], "overwrite": url},
        {"url": url, "models": url},
        {"url": url, "models": "x", "add": url},
        [url],
        url,
    ]
    return bodies


def test_the_password_appears_in_no_response_or_log(client, folder, capsys, caplog):
    import json

    # With a model file, `preview` and `fill` get as far as connecting.
    (folder / "shop.caligo.toml").write_text(SHOP, encoding="utf-8")
    caplog.set_level(logging.DEBUG)
    for path in ENDPOINTS:
        # json.dumps escapes the lone surrogate, which the client's own encoder cannot send.
        for content in [json.dumps(b) for b in bad_bodies()] + [f'{{"url": "{SECRET}'.encode()]:
            response = client.post(
                f"/api/v1/database/{path}", content=content, headers={"content-type": "application/json"}
            )
            assert SECRET not in response.text, (path, content)
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err + caplog.text


def test_a_refused_connection_does_not_show_the_password(client, folder, url, capsys, caplog):
    (folder / "shop.caligo.toml").write_text(SHOP, encoding="utf-8")
    mark = client_mark(folder)
    wrong = psycopg.conninfo.make_conninfo(url, password=SECRET, dbname="no_such_database")

    for path in ENDPOINTS:
        response = post(client, path, url=wrong, tables=["a"], models=mark)
        assert response.status_code == 422
        assert "cannot connect to the database" in response.json()["detail"]
        assert SECRET not in response.text
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err + caplog.text


def test_serve_accepts_an_empty_folder(folder, monkeypatch, capsys):
    monkeypatch.setattr("uvicorn.run", lambda app, **options: None)

    assert main(["serve", "--dir", str(folder)]) == 0
    assert "Database screen" in capsys.readouterr().out
