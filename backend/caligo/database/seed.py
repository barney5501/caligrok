"""`caligo seed`: fill existing PostgreSQL tables with data generated from model files.

The entity name is the table name and the field name is the column name. Rows are only
inserted (and, with `--reset`, truncated); tables are never created or altered.
Everything happens in one transaction.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import numpy as np
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.types.json import Json, Jsonb

from caligo.core.schema import FieldSpec, PortableModel
from caligo.generator.engine import (
    UnsatisfiableConditionError,
    _topological_entity_order,
    generate_records_by_ids,
)
from caligo.storage.project import PATTERN, ProjectRegistry

BATCH_SIZE = 1000

_INTEGER_TYPES = {"int2", "int4", "int8"}
_JSON_TYPES = {"json": Json, "jsonb": Jsonb}


class SeedError(Exception):
    """A reason to stop that the user can act on. Nothing has been changed."""


@dataclass
class Column:
    type: str  # pg_type name; a domain is resolved to its base type
    element_type: str | None  # set for array columns
    required: bool  # NOT NULL and nothing fills it in
    generated: bool
    identity_always: bool


@dataclass
class Table:
    name: str
    model: PortableModel
    columns: dict[str, Column] = field(default_factory=dict)
    oid: int = 0

    @property
    def spec(self):
        return self.model.entities[self.name]

    @property
    def integer_keys(self) -> list[str]:
        return [n for n, f in self.spec.fields.items() if f.primary_key and f.type == "integer"]


def load_models(folder: Path) -> list[PortableModel]:
    """Read the files as `caligo serve` does, but refuse to go on if any of them is unusable."""
    if not any(folder.glob(PATTERN)):
        raise SeedError(f"no {PATTERN} files in {folder.resolve()}")
    models, errors = ProjectRegistry(folder)._scan()  # prints each error itself
    if errors:
        raise SeedError("fix the model files above first")
    owners: dict[str, list[str]] = {}
    for model_id, model in sorted(models.items()):
        for entity in model.entities:
            owners.setdefault(entity, []).append(model_id)
    twice = [f"'{e}' is defined by {' and '.join(ids)}" for e, ids in owners.items() if len(ids) > 1]
    if twice:
        raise SeedError("each table needs exactly one entity: " + "; ".join(twice))
    return [model for _, model in sorted(models.items())]


# --- connecting without ever printing the password ------------------------------

def connect(url: str, timeout: int | None = None) -> psycopg.Connection:
    """`timeout` bounds the wait for the server, unless the URL sets its own."""
    try:
        parts = conninfo_to_dict(url)
        password = str(parts.get("password") or "")
    except psycopg.Error:
        # The parser's message quotes the string, password included.
        raise SeedError(
            "the database URL is not valid; expected postgresql://user:password@host:port/dbname"
        ) from None
    options = {"connect_timeout": timeout} if timeout and "connect_timeout" not in parts else {}
    try:
        return psycopg.connect(url, **options)
    except psycopg.Error as exc:
        # An unescaped @ / ? or # splits a password, and libpq then quotes the pieces
        # as a host or port name, so its message cannot be shown at all.
        meant = re.search(r"://[^:/]*:(.*)@", url)
        if meant and re.search(r"[@/?#]", meant[1]):
            message = "write @ / ? and # in the password as %40 %2F %3F and %23"
        else:
            message = str(exc).strip()
            for secret in (password, quote(password, safe=""), meant[1] if meant else ""):
                if secret:
                    message = message.replace(secret, "***")
        raise SeedError(f"cannot connect to the database: {message}") from None


# --- checking, before anything is written ---------------------------------------

def _identifier(name: str, conn: psycopg.Connection) -> str:
    return sql.Identifier(name).as_string(conn)


def _read_table(conn: psycopg.Connection, table: Table) -> str | None:
    """Fill in the table's columns, or say why it cannot be seeded."""
    found = conn.execute(
        """SELECT c.oid, c.relname, c.relkind, n.nspname
           FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
           WHERE c.oid = to_regclass(%s)""",
        [_identifier(table.name, conn)],
    ).fetchone()
    # to_regclass cuts long names short, and finds system tables before the user's.
    if not found or found[1] != table.name or found[3] in ("pg_catalog", "information_schema"):
        return f"table '{table.name}' does not exist"
    if found[2] not in ("r", "p"):
        return f"'{table.name}' is not a table"
    table.oid = found[0]
    rows = conn.execute(
        """SELECT a.attname,
                  b.typname,
                  e.typname,
                  (a.attnotnull OR t.typnotnull)
                      AND NOT a.atthasdef AND a.attidentity = '' AND t.typdefault IS NULL,
                  a.attgenerated <> '',
                  a.attidentity = 'a'
           FROM pg_attribute a
           JOIN pg_type t ON t.oid = a.atttypid
           JOIN pg_type b ON b.oid = CASE WHEN t.typtype = 'd' THEN t.typbasetype ELSE t.oid END
           LEFT JOIN pg_type e ON e.oid = b.typelem AND b.typcategory = 'A'
           WHERE a.attrelid = %s AND a.attnum > 0 AND NOT a.attisdropped
           ORDER BY a.attnum""",
        [table.oid],
    )
    table.columns = {name: Column(*rest) for name, *rest in rows}
    return None


def _column_problems(table: Table) -> list[str]:
    problems = []
    for name, spec in table.spec.fields.items():
        column = table.columns.get(name)
        where = f"column '{table.name}.{name}'"
        if column is None:
            problems.append(f"{where} does not exist")
        elif column.generated:
            problems.append(f"{where} is generated by the database; remove the field")
        elif spec.type == "object" and column.type not in _JSON_TYPES:
            problems.append(f"{where} is {column.type}; an object field needs json or jsonb")
        elif spec.type == "array" and column.type not in _JSON_TYPES and not column.element_type:
            problems.append(f"{where} is {column.type}; an array field needs an array, json or jsonb")
    problems += [
        f"column '{table.name}.{name}' is required and has no default, but has no field"
        for name, column in table.columns.items()
        if column.required and name not in table.spec.fields
    ]
    return problems


def _foreign_keys(spec_fields: dict[str, FieldSpec]) -> dict[str, str]:
    """Field name -> parent table. A primary key is the row number, even with a reference."""
    return {
        name: f.reference.partition(".")[0]
        for name, f in spec_fields.items()
        if f.reference and not f.primary_key
    }


def _reference_problems(table: Table, tables: dict[str, Table]) -> list[str]:
    problems = []
    for name, spec in table.spec.fields.items():
        if not spec.reference or spec.primary_key:
            continue
        parent_name, _, parent_field = spec.reference.partition(".")
        parent = tables[parent_name]
        column = parent.columns.get("id")
        if (
            parent_field != "id"
            or "id" not in parent.integer_keys
            or (column and column.type not in _INTEGER_TYPES)
        ):
            problems.append(
                f"'{table.name}.{name}' references {spec.reference}; "
                "only an integer primary key named id is supported"
            )
    return problems


def check(conn: psycopg.Connection, models: list[PortableModel], add: bool) -> list[Table]:
    """Return the tables, parents first, or raise with every problem at once."""
    tables = [Table(name, m) for m in models for name in _topological_entity_order(m)]
    by_name = {t.name: t for t in tables}
    problems = []
    for table in tables:
        problem = _read_table(conn, table)
        problems += [problem] if problem else _column_problems(table)
        if not table.spec.fields:
            problems.append(f"entity '{table.name}' has no fields")
        if add:
            keys = table.integer_keys
            column = table.columns.get(keys[0]) if len(keys) == 1 else None
            if len(keys) != 1 or (column and column.type not in _INTEGER_TYPES):
                problems.append(f"--add needs one integer primary key, and '{table.name}' has none")
    for table in tables:
        problems += _reference_problems(table, by_name)
    if problems:
        raise SeedError("the database does not match the model files:\n  " + "\n  ".join(problems))
    return tables


def preview(
    conn: psycopg.Connection, models: list[PortableModel]
) -> tuple[list[tuple[str, int, int]], str | None]:
    """(table, rows now, rows a fill inserts), parents first, and why `add` cannot be used."""
    tables = check(conn, models, add=False)
    counts = _row_counts(conn, tables)
    try:
        check(conn, models, add=True)
        add_problem = None
    except SeedError as exc:
        add_problem = str(exc)
    return [(t.name, counts[t.name], t.spec.count) for t in tables], add_problem


# --- writing ---------------------------------------------------------------------

def _row_counts(conn: psycopg.Connection, tables: list[Table]) -> dict[str, int]:
    query = sql.SQL("SELECT count(*) FROM {}")
    return {
        t.name: conn.execute(query.format(sql.Identifier(t.name))).fetchone()[0] for t in tables
    }


def _empty(conn: psycopg.Connection, tables: list[Table], confirm: Callable[[dict[str, int]], bool]) -> bool:
    # TRUNCATE refuses these too, but only after the question, and suggests CASCADE.
    oids = [t.oid for t in tables]
    outside = conn.execute(
        """SELECT DISTINCT conrelid::regclass::text, confrelid::regclass::text
           FROM pg_constraint
           WHERE contype = 'f' AND conparentid = 0
             AND confrelid = ANY(%s::oid[]) AND NOT conrelid = ANY(%s::oid[])
           ORDER BY 1, 2""",
        [oids, oids],
    ).fetchall()
    if outside:
        uses = "; ".join(f"{child} references {parent}" for child, parent in outside)
        raise SeedError(
            f"--reset cannot empty these tables, because a table outside the model files uses them: {uses}"
        )
    if not confirm(_row_counts(conn, tables)):
        return False
    conn.execute(
        sql.SQL("TRUNCATE {} RESTART IDENTITY").format(
            sql.SQL(", ").join(sql.Identifier(t.name) for t in tables)
        )
    )
    return True


def _new_ids(conn: psycopg.Connection, table: Table, add: bool) -> range:
    """The record ids to generate: after the highest existing one with --add, else from 1."""
    start = 1
    if add:
        query = sql.SQL("SELECT max({}) FROM {}").format(
            sql.Identifier(table.integer_keys[0]), sql.Identifier(table.name)
        )
        start = max(1, (conn.execute(query).fetchone()[0] or 0) + 1)
    return range(start, start + table.spec.count)


def _all_ids(conn: psycopg.Connection, table: Table, new: range, add: bool) -> np.ndarray:
    """Every id the table will have, sorted: what a generated foreign key `k` picks the k-th of."""
    ids = np.arange(new.start, new.stop, dtype=np.int64)
    if not add:
        return ids
    query = sql.SQL("SELECT id FROM {} ORDER BY id").format(sql.Identifier(table.name))
    existing = np.fromiter((row[0] for row in conn.execute(query)), dtype=np.int64)
    return np.concatenate([existing, ids])


def _adapt(value, column: Column):
    if value is None:
        return None
    if column.type in _JSON_TYPES:
        return _JSON_TYPES[column.type](value)
    if column.element_type in _JSON_TYPES:
        return [None if v is None else _JSON_TYPES[column.element_type](v) for v in value]
    return value


def _insert(
    cursor: psycopg.Cursor, table: Table, new: range, parent_ids: dict[str, np.ndarray], seed: int
) -> None:
    names = list(table.spec.fields)
    overriding = any(table.columns[n].identity_always for n in names)
    query = sql.SQL("INSERT INTO {} ({}) {}VALUES ({})").format(
        sql.Identifier(table.name),
        sql.SQL(", ").join(map(sql.Identifier, names)),
        sql.SQL("OVERRIDING SYSTEM VALUE " if overriding else ""),
        sql.SQL(", ").join(sql.Placeholder() * len(names)),
    )
    references = _foreign_keys(table.spec.fields)
    parent_counts = {parent: len(ids) for parent, ids in parent_ids.items()}
    for first in range(new.start, new.stop, BATCH_SIZE):
        records = generate_records_by_ids(
            table.model,
            table.name,
            range(first, min(first + BATCH_SIZE, new.stop)),
            seed=seed,
            parent_counts=parent_counts,
        )
        for record in records:
            for name, parent in references.items():
                if record[name] is not None:
                    record[name] = int(parent_ids[parent][record[name] - 1])
        cursor.executemany(query, [[_adapt(r[n], table.columns[n]) for n in names] for r in records])


def _advance_sequences(conn: psycopg.Connection, table: Table) -> None:
    """Move each ID counter past the inserted values, never backwards."""
    for name in table.spec.fields:
        if table.columns[name].type not in _INTEGER_TYPES:
            continue
        sequence = conn.execute(
            "SELECT pg_get_serial_sequence(%s, %s)", [_identifier(table.name, conn), name]
        ).fetchone()[0]
        if sequence:
            query = sql.SQL(
                """SELECT setval(seqrelid, top)
                   FROM pg_sequence, (SELECT max({}) AS top FROM {}) AS inserted
                   WHERE seqrelid = %(sequence)s::regclass
                     AND top > coalesce(pg_sequence_last_value(seqrelid), seqmin - 1)"""
            ).format(sql.Identifier(name), sql.Identifier(table.name))
            conn.execute(query, {"sequence": sequence})


def seed_database(
    conn: psycopg.Connection,
    models: list[PortableModel],
    *,
    seed: int,
    add: bool = False,
    reset: bool = False,
    confirm: Callable[[dict[str, int]], bool] = lambda counts: False,
) -> dict[str, int] | None:
    """Fill the tables and commit. Returns rows inserted per table, or None if declined.

    With `reset`, `confirm` is shown the current row counts and decides.
    Anything raised leaves the transaction uncommitted.
    """
    tables = check(conn, models, add)
    if reset:
        if not _empty(conn, tables, confirm):
            conn.rollback()
            return None
    elif not add:
        filled = {name: n for name, n in _row_counts(conn, tables).items() if n}
        if filled:
            listed = ", ".join(f"{name} ({n})" for name, n in filled.items())
            raise SeedError(
                f"these tables already have rows: {listed}. "
                "Use --add to add more, or --reset to empty them first"
            )

    ids = {t.name: _new_ids(conn, t, add) for t in tables}
    # Read before inserting anything, so a table that references itself sees each row once.
    referenced = {p for t in tables for p in _foreign_keys(t.spec.fields).values()}
    parent_ids = {t.name: _all_ids(conn, t, ids[t.name], add) for t in tables if t.name in referenced}

    with conn.cursor() as cursor:
        for table in tables:
            try:
                _insert(cursor, table, ids[table.name], parent_ids, seed)
            except UnsatisfiableConditionError as exc:
                raise SeedError(str(exc)) from exc

    # setval is not rolled back, so it goes last, after any deferred constraint has been checked.
    conn.execute("SET CONSTRAINTS ALL IMMEDIATE")
    for table in tables:
        _advance_sequences(conn, table)
    conn.commit()
    return {t.name: len(ids[t.name]) for t in tables}


def describe(error: psycopg.Error) -> str:
    """The server's message and detail. Its hint may suggest CASCADE, so leave that out."""
    parts = [error.diag.message_primary, error.diag.message_detail]
    return ". ".join(p.rstrip(".") for p in parts if p) or str(error).strip()
