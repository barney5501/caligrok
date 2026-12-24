"""`caligo init`: write a starter model file from the structure of a PostgreSQL database.

Only the system catalogs are queried, never the rows of a table: model files are committed
to the user's repository, so nothing stored in the database may end up in one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
import tomli_w

from caligo.core import semantic
from caligo.core.serialization import loads_model
from caligo.database.seed import SeedError

COUNT = 100

_INTEGERS = {"int2", "int4", "int8"}
_FLOATS = {"numeric", "float4", "float8"}
_TEXT = {"text", "varchar", "bpchar"}
_JSON = {"json", "jsonb"}

_PEOPLE = {
    "users", "employees", "customers", "people", "persons", "contacts",
    "patients", "students", "members",
}
_BY_NAME = {
    "fullname": "full_name",
    "firstname": "first_name",
    "given_name": "first_name",
    "lastname": "last_name",
    "surname": "last_name",
    "family_name": "last_name",
    "email_address": "email",
    "mobile": "phone",
    "phone_number": "phone",
    "street": "street_address",
    "address": "street_address",
    "guid": "uuid",
    "skills": "skill",
    "department": "department_name",
}


@dataclass
class Column:
    name: str
    type: str  # pg_type name; a domain is resolved to its base type
    enum: list[str]
    element: str | None  # pg_type name of an array's items
    element_enum: list[str]
    label: str  # the type as PostgreSQL writes it, such as character varying(20)
    element_label: str
    not_null: bool
    has_default: bool
    generated: bool

    @property
    def required(self) -> bool:
        return self.not_null and not self.has_default

    @property
    def stays_null(self) -> bool:
        """Without a field, the database stores NULL here."""
        return not self.not_null and not self.has_default


@dataclass
class ForeignKey:
    columns: list[int]
    parent: int
    parent_table: str
    parent_columns: list[str]
    deferred: bool


@dataclass
class Index:
    name: str
    primary: bool
    columns: list[int]  # 0 stands for an expression
    nulls_collide: bool


@dataclass
class Table:
    name: str
    columns: dict[int, Column] = field(default_factory=dict)
    keys: list[ForeignKey] = field(default_factory=list)
    indexes: list[Index] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)

    @property
    def primary_key(self) -> int | None:
        """The primary key column, if there is exactly one."""
        for index in self.indexes:
            if index.primary and len(index.columns) == 1:
                return index.columns[0]
        return None


@dataclass
class Report:
    path: Path
    schema: str
    tables: dict[str, list[str]] = field(default_factory=dict)  # table -> fields written
    guessed: list[str] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# --- reading the structure -------------------------------------------------------

def _read_tables(conn: psycopg.Connection, report: Report) -> dict[int, Table]:
    found = conn.execute(
        """SELECT c.oid, c.relname,
                  EXISTS (SELECT 1 FROM pg_depend d
                          WHERE d.classid = 'pg_class'::regclass AND d.objid = c.oid
                            AND d.deptype = 'e'),
                  to_regclass(quote_ident(c.relname)) = c.oid
           FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = current_schema() AND c.relkind IN ('r', 'p') AND NOT c.relispartition
           ORDER BY c.relname"""
    ).fetchall()
    tables = {}
    for oid, name, from_extension, visible in found:
        if from_extension:
            report.left_out.append(f"table {name}: it belongs to a database extension")
        elif not visible:
            report.left_out.append(f"table {name}: a system table of the same name hides it from seed")
        else:
            tables[oid] = Table(name)
    oids = list(tables)

    labels: dict[int, list[str]] = {}
    for type_oid, label in conn.execute(
        "SELECT enumtypid, enumlabel FROM pg_enum ORDER BY enumtypid, enumsortorder"
    ):
        labels.setdefault(type_oid, []).append(label)

    for oid, number, name, type_, type_oid, element, element_oid, label, element_label, *flags in conn.execute(
        """SELECT a.attrelid, a.attnum, a.attname, b.typname, b.oid, e.typname, e.oid,
                  format_type(b.oid, m.typmod), format_type(e.oid, m.typmod),
                  a.attnotnull OR t.typnotnull,
                  a.atthasdef OR a.attidentity <> '' OR t.typdefault IS NOT NULL,
                  a.attgenerated <> ''
           FROM pg_attribute a
           JOIN pg_type t ON t.oid = a.atttypid
           JOIN pg_type b ON b.oid = CASE WHEN t.typtype = 'd' THEN t.typbasetype ELSE t.oid END
           CROSS JOIN LATERAL (
               SELECT CASE WHEN t.typtype = 'd' THEN t.typtypmod ELSE a.atttypmod END AS typmod) m
           LEFT JOIN pg_type e ON e.oid = b.typelem AND b.typcategory = 'A'
           WHERE a.attrelid = ANY(%s::oid[]) AND a.attnum > 0 AND NOT a.attisdropped
           ORDER BY a.attrelid, a.attnum""",
        [oids],
    ):
        tables[oid].columns[number] = Column(
            name, type_, labels.get(type_oid, []), element, labels.get(element_oid, []),
            label, element_label or "", *flags,
        )

    for oid, columns, parent, parent_table, parent_columns, deferred in conn.execute(
        """SELECT k.conrelid, k.conkey, k.confrelid, p.relname,
                  ARRAY(SELECT a.attname::text
                        FROM unnest(k.confkey) WITH ORDINALITY AS u(number, place)
                        JOIN pg_attribute a ON a.attrelid = k.confrelid AND a.attnum = u.number
                        ORDER BY u.place),
                  k.condeferred
           FROM pg_constraint k JOIN pg_class p ON p.oid = k.confrelid
           WHERE k.contype = 'f' AND k.conparentid = 0 AND k.conrelid = ANY(%s::oid[])
           ORDER BY k.conrelid, k.conname""",
        [oids],
    ):
        tables[oid].keys.append(ForeignKey(columns, parent, parent_table, parent_columns, deferred))

    for oid, *index in conn.execute(
        """SELECT i.indrelid, c.relname, i.indisprimary,
                  (i.indkey::int2[])[0:i.indnkeyatts - 1],
                  coalesce((to_jsonb(i) ->> 'indnullsnotdistinct')::boolean, false)
           FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
           WHERE i.indisunique AND i.indrelid = ANY(%s::oid[])
           ORDER BY i.indrelid, c.relname""",
        [oids],
    ):
        tables[oid].indexes.append(Index(*index))

    for oid, name in conn.execute(
        """SELECT k.conrelid, k.conname FROM pg_constraint k
           WHERE k.contype IN ('c', 'x') AND k.conrelid = ANY(%(oids)s::oid[])
           UNION
           SELECT a.attrelid, k.conname
           FROM pg_attribute a JOIN pg_constraint k ON k.contypid = a.atttypid AND k.contype = 'c'
           WHERE a.attrelid = ANY(%(oids)s::oid[]) AND NOT a.attisdropped
           ORDER BY 1, 2""",
        {"oids": oids},
    ):
        tables[oid].checks.append(name)
    return tables


# --- foreign keys ----------------------------------------------------------------

def _references(
    tables: dict[int, Table], report: Report
) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], str]]:
    """Which columns `seed` can follow, and why the others with a foreign key cannot.

    Both results are keyed by (table oid, column number).
    """
    follow: dict[tuple[int, int], tuple[int, ForeignKey]] = {}
    refused: dict[tuple[int, int], str] = {}
    for oid, table in tables.items():
        by_column: dict[int, list[ForeignKey]] = {}
        for key in table.keys:
            for number in key.columns:
                by_column.setdefault(number, []).append(key)
        for number, keys in by_column.items():
            key = keys[0]
            parent = tables.get(key.parent)
            target = parent.columns.get(parent.primary_key) if parent and parent.primary_key else None
            if len(keys) > 1:
                refused[oid, number] = "it has more than one foreign key, and seed follows one"
            elif (
                len(key.columns) != 1
                or not target
                or key.parent_columns != ["id"]
                or target.name != "id"
                or target.type not in _INTEGERS
                or table.columns[number].type not in _INTEGERS
                or "." in parent.name
            ):
                refused[oid, number] = (
                    f"its foreign key to {key.parent_table}({', '.join(key.parent_columns)}) is not one "
                    "seed can follow (one column, to an integer primary key named id of a table in this file)"
                )
            else:
                follow[oid, number] = (key.parent, key)

    # Parents are filled first, so the references must not form a loop. Keep the required
    # ones before the optional ones, so a loop is opened where a column can be left out.
    def order(item):
        (oid, number), _ = item
        table = tables[oid]
        needed = table.columns[number].required or table.primary_key == number
        return (not needed, table.name, number)

    parents: dict[int, set[int]] = {}

    def path(start: int, goal: int) -> list[int] | None:
        queue, seen = [[start]], {start}
        for route in queue:
            if route[-1] == goal:
                return route
            for step in sorted(parents.get(route[-1], ())):
                if step not in seen:
                    seen.add(step)
                    queue.append([*route, step])
        return None

    kept: dict[tuple[int, int], str] = {}
    for (oid, number), (parent, key) in sorted(follow.items(), key=order):
        if parent == oid:
            if not key.deferred:
                refused[oid, number] = (
                    "it references its own table, and seed could insert a row before the one it points to"
                )
                continue
        else:
            loop = path(parent, oid)
            if loop:
                names = " -> ".join(tables[step].name for step in [oid, *loop])
                refused[oid, number] = f"its reference closes a loop between tables ({names})"
                continue
            parents.setdefault(oid, set()).add(parent)
        kept[oid, number] = f"{tables[parent].name}.id"
    return kept, refused


# --- one field per column --------------------------------------------------------

def _guess(table: str, column: str) -> str | None:
    name = column.lower()
    if name in semantic.SUPPORTED_GENERATORS:
        return name
    if name == "name":
        if table.lower() in _PEOPLE:
            return "full_name"
        if table.lower() in ("department", "departments"):
            return "department_name"
        return None
    if name in _BY_NAME:
        return _BY_NAME[name]
    for ending, generator in (("_email", "email"), ("_phone", "phone"), ("_city", "city"), ("_uuid", "uuid")):
        if name.endswith(ending):
            return generator
    return None


def _longest(generator: str) -> int:
    """The longest value the generator makes while a table has COUNT rows."""
    def longest(values: list[str]) -> int:
        return max(map(len, values))

    name = longest(semantic.FIRST_NAMES) + 1 + longest(semantic.LAST_NAMES)
    digits = len(str(COUNT))
    lengths = {
        "first_name": longest(semantic.FIRST_NAMES),
        "last_name": longest(semantic.LAST_NAMES),
        "full_name": name,
        "email": name + digits + len("@synthetic.caligo.local"),
        "phone": len("050-1234567"),
        "city": longest(semantic.CITIES),
        "street_address": longest(semantic.STREETS) + 4,
        "department_name": longest(semantic.DEPARTMENTS),
        "uuid": 36,
        "skill": longest(semantic.SKILLS),
        "code": len("CAL-12345"),
    }
    return lengths.get(generator, len(f"syn_{generator}_") + digits)


def _modifiers(label: str) -> tuple[int | None, int]:
    """(length or precision, scale) from a type such as numeric(5,2)."""
    found = re.search(r"\((\d+)(?:,(-?\d+))?\)", label)
    return (int(found[1]), int(found[2] or 0)) if found else (None, 0)


def _text(
    table: str, column: str, label: str, unique: bool, derived: bool
) -> tuple[dict[str, Any] | None, str, bool]:
    """(field, what was guessed or why there is none, values are sure to differ)."""
    limit = _modifiers(label)[0]

    def fits(generator: str) -> bool:
        return limit is None or _longest(generator) <= limit

    def made(generator: str, why: str, differs: bool = False):
        return {"type": "string", "generator": generator}, f'generator "{generator}", {why}', differs

    guess = _guess(table, column)
    if unique:
        if guess == "uuid" and fits("uuid"):
            return made("uuid", "from the column name", True)
        if guess == "email" and derived and fits("email"):
            return made("email", "built from the full name and the row number", True)
        own = f"unique_{column}" if column in semantic.SUPPORTED_GENERATORS else column
        for generator in (own, "u"):
            if fits(generator):
                return made(generator, f"because it is unique: syn_{generator}_<row number>", True)
    if guess and fits(guess):
        return made(guess, "from the column name")
    if not guess and fits(column):
        return made(column, f"nothing known by that name: syn_{column}_<row number>")
    if fits("code"):
        return made("code", f"the only kind short enough for {label}")
    return None, f"{label} is too short for any generator", False


def _value(
    table: str, column: str, type_: str, label: str, enum: list[str], unique: bool, derived: bool
) -> tuple[dict[str, Any] | None, str, bool]:
    """(field, what was guessed or why there is none, values are sure to differ)."""
    if type_ in _INTEGERS:
        top = (32767 if type_ == "int2" else 2_000_000_000) if unique else 100
        spec = {"type": "integer", "distribution": {"kind": "uniform", "min": 0, "max": top}}
        return spec, f"uniform 0 to {top}", False
    if type_ in _FLOATS:
        precision, scale = _modifiers(label) if type_ == "numeric" else (None, 0)
        top = 100_000 if unique else 100
        decimals = 2
        if precision is not None:
            top = min(top, 10 ** (precision - scale) - 10**-scale)
            decimals = max(scale, 0)
        spec = {"type": "float", "decimals": decimals, "distribution": {"kind": "uniform", "min": 0, "max": top}}
        return spec, f"uniform 0 to {top}", False
    if type_ == "bool":
        return {"type": "boolean", "distribution": {"kind": "boolean", "p_true": 0.5}}, "half true", False
    if enum:
        spec = {
            "type": "categorical",
            "distribution": {
                "kind": "categorical",
                "categories": enum,
                "probabilities": [1 / len(enum)] * len(enum),
            },
        }
        return spec, "every enum label equally likely", False
    if type_ == "uuid":
        return {"type": "string", "generator": "uuid"}, 'generator "uuid"', True
    if type_ in _TEXT:
        return _text(table, column, label, unique, derived)
    if type_ in _JSON:
        return {"type": "object"}, "an empty object", False
    return None, f"the type {label} is not supported", False


def _field(table: str, column: Column, unique: bool, derived: bool) -> tuple[dict[str, Any] | None, str, bool]:
    if column.generated:
        return None, "the database generates it", False
    if not column.element:
        return _value(table, column.name, column.type, column.label, column.enum, unique, derived)
    # "skills" holds skills, "emails" holds emails
    one = column.name[:-1] if column.name.lower().endswith("s") and len(column.name) > 1 else column.name
    item, why, _ = _value(table, one, column.element, column.element_label, column.element_enum, False, False)
    if item is None:
        return None, f"the type {column.label} is not supported", False
    return {"type": "array", "item_field": item}, f"0 to 5 items, each {why}", False


def _entity(
    oid: int, table: Table, kept: dict, refused: dict, report: Report
) -> dict[str, Any] | None:
    alone = {i.columns[0] for i in table.indexes if len(i.columns) == 1}
    # With exactly one full_name field, the generator builds emails from it.
    full_names = [
        number
        for number, c in table.columns.items()
        if c.type in _TEXT
        and _guess(table.name, c.name) == "full_name"
        and number not in alone  # a unique one gets numbered values instead
        and (oid, number) not in refused
        and (_modifiers(c.label)[0] or _longest("full_name")) >= _longest("full_name")
    ]
    derived = len(full_names) == 1
    fields: dict[str, Any] = {}
    differs: set[int] = set()  # columns that cannot get the same value twice

    def leave_out(number: int, column: Column, why: str) -> None:
        report.left_out.append(f"{table.name}.{column.name}: {why}")
        if column.required:
            report.warnings.append(
                f"seed cannot fill {table.name}: {column.name} is required, has no default and was left out"
            )

    for number, column in table.columns.items():
        where = f"{table.name}.{column.name}"
        reference = kept.get((oid, number))
        primary = number == table.primary_key and (
            column.type in _INTEGERS | _TEXT or column.type == "uuid"
        )
        unique = number in alone

        if primary:
            if column.type in _INTEGERS:
                spec: dict[str, Any] | None = {"type": "integer"}
                why, sure = "", True
            else:
                spec, why, sure = _field(table.name, column, True, derived)
            if spec is None:
                leave_out(number, column, why)
                continue
            spec["primary_key"] = True
            if reference:
                spec["reference"] = reference
                report.warnings.append(
                    f"{where} is the row number and references {reference}: the parent table needs "
                    "rows 1 to the same count"
                )
            if (oid, number) in refused:
                report.left_out.append(f"the reference of {where}: {refused[oid, number]}")
                report.warnings.append(f"seed may break the foreign key on {where}")
        elif (oid, number) in refused:
            leave_out(number, column, refused[oid, number])
            continue
        elif reference:
            spec, why, sure = {"type": "integer", "reference": reference}, "", False
        else:
            spec, why, sure = _field(table.name, column, unique, derived)
            if spec is None:
                leave_out(number, column, why)
                continue

        # Random picks from a short list are bound to repeat; NULLs do not.
        short_list = reference or column.type in _JSON | {"bool"} or column.enum or column.element
        collide = any(i.nulls_collide for i in table.indexes if i.columns == [number])
        if unique and not sure and short_list and column.stays_null and not collide:
            leave_out(number, column, "it is unique and seed cannot keep its values apart, so it stays NULL")
            continue

        if not column.not_null and not primary:
            spec |= {"nullable": True, "null_rate": 0}
        fields[column.name] = spec
        if sure:
            differs.add(number)
        if why:
            report.guessed.append(f"{where}: {why}")

    if not fields:
        report.left_out.append(f"table {table.name}: none of its columns could be written")
        return None

    for index in table.indexes:
        columns = [table.columns.get(n) for n in index.columns]
        if None in columns:
            report.warnings.append(
                f"{table.name}: unique index {index.name} is on an expression, so seed may repeat a value"
            )
        elif not any(
            n in differs or (c.name not in fields and c.stays_null and not index.nulls_collide)
            for n, c in zip(index.columns, columns)
        ):
            listed = ", ".join(c.name for c in columns)
            report.warnings.append(
                f"{table.name}({listed}) is unique, but seed cannot guarantee different values"
            )
    if table.checks:
        report.warnings.append(
            f"{table.name}: seed may break a constraint that is not read ({', '.join(table.checks)})"
        )
    report.tables[table.name] = list(fields)
    return {"count": COUNT, "fields": fields}


# --- choosing tables -------------------------------------------------------------

def model_names(database: str) -> tuple[str, str]:
    """The file name and the model_id that `init_model` gives this database."""
    return (
        re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", database) + ".caligo.toml",
        re.sub(r"[^A-Za-z0-9_-]", "_", database),
    )


def read_database(conn: psycopg.Connection, path: Path) -> tuple[Report, dict[int, Table]]:
    """The tables of the current schema, by oid, and the start of the report about them."""
    schema = conn.execute("SELECT current_schema()").fetchone()[0]
    if schema is None:
        raise SeedError("the database URL has no current schema; check its search_path")
    report = Report(path, schema)
    return report, _read_tables(conn, report)


def with_parents(tables: dict[int, Table], names: Collection[str]) -> dict[int, Table]:
    """The named tables and every table they reference, directly or through another."""
    by_name = {table.name: oid for oid, table in tables.items()}
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise SeedError(f"no such table in the database: {', '.join(unknown)}")
    chosen = {by_name[name] for name in names}
    waiting = list(chosen)
    for oid in waiting:  # grows while it is walked
        for key in tables[oid].keys:
            if key.parent in tables and key.parent not in chosen:
                chosen.add(key.parent)
                waiting.append(key.parent)
    return {oid: table for oid, table in tables.items() if oid in chosen}


# --- writing the file ------------------------------------------------------------

def init_model(
    conn: psycopg.Connection,
    folder: Path,
    overwrite: Callable[[Path], bool],
    only: Collection[str] | None = None,
) -> Report | None:
    """Write `<folder>/<database>.caligo.toml`. Returns None if an existing file is kept.

    `only` limits the file to these tables and the ones they reference.
    """
    conn.read_only = True
    database = conn.info.dbname
    file_name, model_id = model_names(database)
    path = folder / file_name
    existed = path.exists()
    if existed and not overwrite(path):
        return None

    report, tables = read_database(conn, path)
    if only is not None:
        tables = with_parents(tables, only)
    kept, refused = _references(tables, report)
    entities = {}
    for oid, table in tables.items():
        entity = _entity(oid, table, kept, refused, report)
        if entity:
            entities[table.name] = entity
    if not entities:
        raise SeedError("\n  ".join([f"no tables to write in schema '{report.schema}'", *report.left_out]))

    text = (
        "# Created by `caligo init` from the structure of the database. Edit it freely.\n\n"
        + tomli_w.dumps({"model_id": model_id, "entities": entities})
    )
    loads_model(text)  # never leave a file that cannot load
    folder.mkdir(parents=True, exist_ok=True)
    # "x" keeps a file that appeared since it was looked for.
    with path.open("w" if existed else "x", encoding="utf-8") as file:
        file.write(text)
    return report
