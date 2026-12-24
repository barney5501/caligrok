"""`caligo init`. The database tests need CALIGO_TEST_DATABASE_URL and are skipped without it.

They work in a schema of their own, which they drop and recreate.
"""

import os
import sys
import tomllib
from pathlib import Path

import pytest

from caligo.cli import main

psycopg = pytest.importorskip("psycopg")

ROOT = Path(__file__).resolve().parents[2]
TEST_URL = os.environ.get("CALIGO_TEST_DATABASE_URL")
SCHEMA = "caligo_init_test"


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
def folder(tmp_path):
    return tmp_path / "caligo"


@pytest.fixture
def init(folder, url):
    return lambda: main(["init", "--dir", str(folder), "--url", url])


def model_file(folder):
    (path,) = folder.glob("*.caligo.toml")
    return path


def entities(folder):
    return tomllib.loads(model_file(folder).read_text(encoding="utf-8"))["entities"]


def fields(folder, table):
    return entities(folder)[table]["fields"]


def seed(folder, url):
    return main(["seed", "--dir", str(folder), "--url", url])


def query(db, text):
    return db.execute(text).fetchall()


# --- without a database ---------------------------------------------------------

def test_the_driver_is_asked_for(folder, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "psycopg", None)

    assert main(["init", "--dir", str(folder)]) == 1
    assert "`init` needs the PostgreSQL driver" in capsys.readouterr().err


def test_a_url_is_required(folder, capsys):
    assert main(["init", "--dir", str(folder)]) == 1
    assert "set DATABASE_URL or pass --url" in capsys.readouterr().err
    assert not folder.exists()


def test_the_password_is_never_printed(folder, capsys):
    url = "postgresql://u:hunter2secret@127.0.0.1:1/db?connect_timeout=2"

    assert main(["init", "--dir", str(folder), "--url", url]) == 1
    printed = capsys.readouterr()
    assert "hunter2" not in printed.out + printed.err


# --- with a database --------------------------------------------------------------

def test_each_type_is_mapped_and_seed_accepts_the_file(init, folder, url, db):
    db.execute("""
        CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy');
        CREATE DOMAIN short_text AS varchar(60);
        CREATE TABLE things (
          id serial PRIMARY KEY, small smallint NOT NULL, big bigint, price numeric(3,2) NOT NULL,
          ratio double precision NOT NULL, done boolean NOT NULL, feeling mood NOT NULL,
          title text NOT NULL, email short_text, ref uuid NOT NULL, tags text[] NOT NULL,
          scores integer[], moods mood[], refs uuid[], docs jsonb[], extra json NOT NULL,
          doc jsonb, country char(2), label varchar(10)
        );
    """)

    assert init() == 0

    got = fields(folder, "things")
    assert entities(folder)["things"]["count"] == 100
    assert got["id"] == {"type": "integer", "primary_key": True}
    assert got["small"]["type"] == "integer" and "nullable" not in got["small"]
    assert got["big"]["nullable"] is True and got["big"]["null_rate"] == 0
    assert got["price"]["distribution"] == {"kind": "uniform", "min": 0, "max": 9.99}
    assert got["ratio"]["type"] == "float"
    assert got["done"]["distribution"] == {"kind": "boolean", "p_true": 0.5}
    assert got["feeling"]["distribution"]["categories"] == ["sad", "ok", "happy"]
    assert got["feeling"]["distribution"]["probabilities"] == [1 / 3] * 3
    assert got["title"]["generator"] == "title"
    assert got["email"]["generator"] == "email"
    assert got["ref"] == {"type": "string", "generator": "uuid"}
    assert got["tags"]["item_field"] == {"type": "string", "generator": "tag"}
    assert got["moods"]["item_field"]["type"] == "categorical"
    assert got["extra"] == {"type": "object"}
    assert "country" not in got  # char(2): nothing is that short
    assert got["label"]["generator"] == "code"  # syn_label_100 does not fit
    assert seed(folder, url) == 0
    assert query(db, "SELECT count(*) FROM things")[0][0] == 100


def test_foreign_keys(init, folder, url, db, capsys):
    db.execute("""
        CREATE TABLE teams (id integer PRIMARY KEY, code text NOT NULL UNIQUE);
        CREATE TABLE players (
          id integer PRIMARY KEY,
          team_id integer NOT NULL REFERENCES teams,
          backup_id integer REFERENCES teams (id),
          team_code text REFERENCES teams (code)
        );
        CREATE TABLE profiles (id integer PRIMARY KEY REFERENCES players, bio text);
    """)

    assert init() == 0

    got = fields(folder, "players")
    assert got["team_id"] == {"type": "integer", "reference": "teams.id"}
    assert got["backup_id"]["reference"] == "teams.id" and got["backup_id"]["nullable"]
    assert "team_code" not in got
    assert fields(folder, "profiles")["id"] == {
        "type": "integer", "primary_key": True, "reference": "players.id",
    }
    assert "players.team_code: its foreign key to teams(code)" in capsys.readouterr().out
    assert seed(folder, url) == 0


def test_loops_are_opened_where_a_column_can_stay_empty(init, folder, url, db, capsys):
    db.execute("""
        CREATE TABLE a_people (id integer PRIMARY KEY, boss_id integer REFERENCES a_people,
                               team_id integer);
        CREATE TABLE b_teams (id integer PRIMARY KEY, lead_id integer NOT NULL REFERENCES a_people);
        ALTER TABLE a_people ADD FOREIGN KEY (team_id) REFERENCES b_teams;
        CREATE TABLE c_nodes (id integer PRIMARY KEY, parent_id integer NOT NULL
                              REFERENCES c_nodes DEFERRABLE INITIALLY DEFERRED);
    """)

    assert init() == 0

    out = capsys.readouterr().out
    assert set(fields(folder, "a_people")) == {"id"}
    assert fields(folder, "b_teams")["lead_id"]["reference"] == "a_people.id"
    assert fields(folder, "c_nodes")["parent_id"]["reference"] == "c_nodes.id"
    assert "a_people.boss_id: it references its own table" in out
    assert "a_people.team_id: its reference closes a loop between tables (a_people -> b_teams -> a_people)" in out
    assert "seed cannot fill" not in out
    assert seed(folder, url) == 0


def test_a_loop_of_required_columns_is_reported(init, folder, db, capsys):
    db.execute("""
        CREATE TABLE chickens (id integer PRIMARY KEY, egg_id integer NOT NULL);
        CREATE TABLE eggs (id integer PRIMARY KEY, chicken_id integer NOT NULL REFERENCES chickens);
        ALTER TABLE chickens ADD FOREIGN KEY (egg_id) REFERENCES eggs;
    """)

    assert init() == 0

    assert "seed cannot fill eggs: chicken_id is required" in capsys.readouterr().out
    assert fields(folder, "chickens")["egg_id"]["reference"] == "eggs.id"


def test_unique_columns_get_no_duplicates(init, folder, url, db, capsys):
    db.execute("""
        CREATE TABLE users (
          id integer PRIMARY KEY, full_name text NOT NULL, email varchar(80) NOT NULL UNIQUE,
          phone text NOT NULL UNIQUE, code varchar(20) NOT NULL UNIQUE, badge integer NOT NULL UNIQUE,
          score numeric(6,1) NOT NULL UNIQUE, flag boolean UNIQUE
        );
        CREATE TABLE logins (id integer PRIMARY KEY, email text NOT NULL UNIQUE,
                             user_id integer UNIQUE REFERENCES users);
        CREATE UNIQUE INDEX ON logins (lower(email));
        -- a unique full_name gets numbered values, so no email can be built from it
        CREATE TABLE people (id integer PRIMARY KEY, full_name text NOT NULL UNIQUE,
                             email text NOT NULL UNIQUE);
    """)

    assert init() == 0

    out = capsys.readouterr().out
    assert fields(folder, "users")["email"]["generator"] == "email"
    assert fields(folder, "users")["phone"]["generator"] == "unique_phone"
    assert fields(folder, "logins")["email"]["generator"] == "unique_email"
    assert fields(folder, "people")["email"]["generator"] == "unique_email"
    assert "flag" not in fields(folder, "users") and "user_id" not in fields(folder, "logins")
    assert "users(badge) is unique, but seed cannot guarantee different values" in out
    assert "is on an expression" in out
    assert seed(folder, url) == 0


def test_a_left_out_column(init, folder, db, capsys):
    db.execute("""
        CREATE TABLE events (
          id integer PRIMARY KEY,
          happened_at timestamptz NOT NULL,
          seen date,
          double_id integer GENERATED ALWAYS AS (id * 2) STORED
        );
    """)

    assert init() == 0

    out = capsys.readouterr().out
    assert set(fields(folder, "events")) == {"id"}
    assert "events.happened_at: the type timestamp with time zone is not supported" in out
    assert "events.seen: the type date is not supported" in out
    assert "events.double_id: the database generates it" in out
    assert "seed cannot fill events: happened_at is required" in out
    assert "seed cannot fill events: seen" not in out


def test_rows_are_never_read(init, folder, db, capsys):
    db.execute("CREATE TABLE users (id integer PRIMARY KEY, full_name text)")
    db.execute("INSERT INTO users VALUES (4242, 'Real Person')")

    assert init() == 0

    text = model_file(folder).read_text(encoding="utf-8") + capsys.readouterr().out
    assert "Real Person" not in text and "4242" not in text


@pytest.mark.parametrize("reply", ["y", "n", None])
def test_an_existing_file_is_only_replaced_if_asked(init, folder, db, monkeypatch, capsys, reply):
    db.execute("CREATE TABLE t (id integer PRIMARY KEY)")
    assert init() == 0
    path = model_file(folder)
    path.write_text("edited by hand", encoding="utf-8")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: reply is not None)
    monkeypatch.setattr("builtins.input", lambda prompt: reply)

    assert init() == (0 if reply == "y" else 1)

    assert (path.read_text(encoding="utf-8") == "edited by hand") == (reply != "y")
    if reply is None:
        assert "no terminal" in capsys.readouterr().err


def test_an_empty_database_writes_nothing(init, folder, url, capsys):
    assert init() == 1
    assert "no tables to write" in capsys.readouterr().err
    assert not folder.exists()


def test_the_example_schema_end_to_end(init, folder, url, db):
    db.execute((ROOT / "examples" / "schema.sql").read_text(encoding="utf-8"))

    assert init() == 0
    assert seed(folder, url) == 0

    assert query(db, "SELECT count(*), count(DISTINCT email) FROM employees") == [(100, 100)]
