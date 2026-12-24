"""The database screen of `caligo serve`: `caligo init` and `caligo seed` over HTTP.

A request here can carry a database URL with its password. The URL is kept only while the
request runs, and nothing about a request goes into an error message or the log.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import tomllib
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, SecretStr
from starlette.exceptions import HTTPException as StarletteHTTPException

from caligo.api import responses as out
from caligo.api.routes import get_registry, require_own_page
from caligo.storage.project import PATTERN, ProjectRegistry

CONNECT_SECONDS = 10
SEED = 42  # as `caligo seed` without --seed
_filling = threading.Lock()  # two fills at once would both find the tables empty

INSTALL = (
    "The database screen needs the PostgreSQL driver, the `postgres` extra of caligo. Install it with "
    '`pip install "/path/to/caligo/backend[postgres]"` (or `uv pip install`), then restart `caligo serve`.'
)


class PrivateRoute(APIRoute):
    """The usual error answers quote the request, or a value from it. These do not."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def private(request: Request):
            try:
                return await handle(request)
            except RequestValidationError:
                return JSONResponse(status_code=422, content={"detail": "The request is not valid"})
            except StarletteHTTPException:
                raise
            except Exception as exc:
                # Where it happened, without the message: that may quote the URL.
                frames = "".join(traceback.format_tb(exc.__traceback__))
                print(f"caligo: {type(exc).__name__} in a database request\n{frames}", file=sys.stderr, flush=True)
                return JSONResponse(
                    status_code=500,
                    content={"detail": f"Unexpected error ({type(exc).__name__}); see the server's terminal"},
                )

        return private


def project_folder(request: Request) -> Path:
    reg = get_registry(request)
    if not isinstance(reg, ProjectRegistry):
        raise HTTPException(status_code=403, detail="Only `caligo serve` connects to a database")
    return reg.root


database_router = APIRouter(
    prefix="/api/v1/database",
    tags=["database"],
    route_class=PrivateRoute,
    dependencies=[Depends(require_own_page)],
    responses={
        **out.ERROR_RESPONSES,
        403: {"model": out.ApiError, "description": "Not a project server, or another site's page"},
        409: {"model": out.ApiError, "description": "The model files are not as the page last saw them"},
        501: {"model": out.ApiError, "description": "The PostgreSQL driver is not installed"},
    },
)


class ConnectRequest(BaseModel):
    url: SecretStr | None = None  # None: use the server's DATABASE_URL


class CreateModelRequest(ConnectRequest):
    tables: list[str] = Field(min_length=1)
    overwrite: bool = False


class FillRequest(ConnectRequest):
    models: str  # from the preview
    add: bool = False  # add rows to tables that have some


def _driver_installed() -> bool:
    try:
        import psycopg  # noqa: F401
    except ImportError:
        return False
    return True


def _url(body: ConnectRequest) -> str:
    if body.url is None:
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise HTTPException(status_code=422, detail="The server has no DATABASE_URL; enter a URL")
        return url
    url = body.url.get_secret_value().strip()
    if not url:
        # libpq would fall back to its own environment variables.
        raise HTTPException(status_code=422, detail="Enter a database URL")
    return url


@contextmanager
def _database(body: ConnectRequest, nothing: str) -> Iterator[Any]:
    """A connection that commits on success, with the errors worded as on the command line."""
    if not _driver_installed():
        raise HTTPException(status_code=501, detail=INSTALL)
    import psycopg

    from caligo.database.seed import SeedError, connect, describe

    url = _url(body)
    try:
        with connect(url, timeout=CONNECT_SECONDS) as conn:
            yield conn
    except SeedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except psycopg.Error as exc:
        raise HTTPException(status_code=422, detail=f"{nothing}The database said: {describe(exc)}") from None


def _server(conn: Any) -> str:
    """Which server this is, so the user can tell before writing to it."""
    return f"{conn.info.host}:{conn.info.port}"


def _defined_elsewhere(folder: Path, target: Path) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Table -> file and model_id -> file, from every model file but `target`.

    Also the files that could not be read. A file that is wrong in other ways still counts.
    """
    tables: dict[str, str] = {}
    model_ids: dict[str, str] = {}
    unread: list[str] = []
    for path in sorted(folder.glob(PATTERN)):
        if target.exists() and os.path.samefile(path, target):
            continue
        try:
            data = tomllib.loads(path.read_bytes().decode("utf-8-sig"))
        except (OSError, ValueError):
            unread.append(path.name)
            continue
        entities = data.get("entities")
        for name in entities if isinstance(entities, dict) else ():
            tables.setdefault(name, path.name)
        model_ids.setdefault(str(data.get("model_id")), path.name)
    return tables, model_ids, unread


@database_router.get("", response_model=out.DatabaseStatus, dependencies=[Depends(project_folder)])
def status() -> dict[str, Any]:
    return {"driver": _driver_installed(), "install": INSTALL, "env_url": bool(os.environ.get("DATABASE_URL"))}


@database_router.post("/tables", response_model=out.DatabaseTables)
def list_tables(body: ConnectRequest, folder: Path = Depends(project_folder)) -> dict[str, Any]:
    with _database(body, "") as conn:
        from caligo.database.init import model_names, read_database

        conn.read_only = True
        file_name, _ = model_names(conn.info.dbname)
        report, tables = read_database(conn, folder / file_name)
        defined, _, _ = _defined_elsewhere(folder, report.path)
        return {
            "database": conn.info.dbname,
            "server": _server(conn),
            "db_schema": report.schema,
            "file": file_name,
            "file_exists": report.path.exists(),
            "tables": [
                {
                    "name": table.name,
                    "columns": [
                        {"name": c.name, "type": c.label, "required": c.required}
                        for c in table.columns.values()
                    ],
                    "references": sorted(
                        {tables[k.parent].name for k in table.keys if k.parent in tables} - {table.name}
                    ),
                    "defined_in": defined.get(table.name),
                }
                for table in tables.values()
            ],
            "left_out": report.left_out,
        }


@database_router.post("/model", status_code=201, response_model=out.CreatedModel)
def create_model(body: CreateModelRequest, folder: Path = Depends(project_folder)) -> dict[str, Any]:
    with _database(body, "No file was written. ") as conn:
        from caligo.database.init import init_model, model_names, read_database, with_parents

        conn.read_only = True
        file_name, model_id = model_names(conn.info.dbname)
        path = folder / file_name
        if path.exists():
            if not body.overwrite:
                raise HTTPException(status_code=409, detail=f"{file_name} exists")
            if path.resolve().parent != folder.resolve():
                raise HTTPException(status_code=403, detail=f"{file_name} points outside the model folder")

        chosen = [table.name for table in with_parents(read_database(conn, path)[1], body.tables).values()]
        defined, model_ids, unread = _defined_elsewhere(folder, path)
        taken = [f"'{name}' is already defined in {defined[name]}" for name in chosen if name in defined]
        if taken:
            raise HTTPException(status_code=422, detail="No file was written. " + "; ".join(taken))
        if model_id in model_ids:
            raise HTTPException(
                status_code=422,
                detail=f"No file was written. {model_ids[model_id]} already uses model_id '{model_id}'",
            )

        conn.rollback()  # init_model starts its own read-only transaction
        try:
            report = init_model(conn, folder, overwrite=lambda _: body.overwrite, only=body.tables)
        except FileExistsError:
            report = None
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Cannot write the model file: {exc.strerror}") from None
        if report is None:
            raise HTTPException(status_code=409, detail=f"{file_name} exists")
        return {
            "file": file_name,
            "db_schema": report.schema,
            "added": sorted(set(chosen) - set(body.tables)),
            "tables": report.tables,
            "guessed": report.guessed,
            "left_out": report.left_out,
            "warnings": report.warnings
            + [f"{name} could not be read, so it was not checked for the same tables" for name in unread],
        }


def _load(folder: Path) -> tuple[list[Any], str]:
    """The models `caligo seed` would fill, and a mark that changes when any of them does."""
    if not _driver_installed():
        raise HTTPException(status_code=501, detail=INSTALL)
    from caligo.database.seed import SeedError, load_models

    try:
        models = load_models(folder)
    except SeedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    listed = "\n".join(f"{model.model_id} {model.model_digest}" for model in models)
    return models, hashlib.sha256(listed.encode("utf-8")).hexdigest()


@database_router.post("/preview", response_model=out.FillPreview)
def preview_fill(body: ConnectRequest, folder: Path = Depends(project_folder)) -> dict[str, Any]:
    models, mark = _load(folder)
    with _database(body, "") as conn:
        from caligo.database.seed import preview

        conn.read_only = True
        tables, add_problem = preview(conn, models)
        return {
            "database": conn.info.dbname,
            "server": _server(conn),
            "models": mark,
            "tables": [{"name": name, "rows": rows, "insert": insert} for name, rows, insert in tables],
            "add_problem": add_problem,
        }


@database_router.post("/fill", response_model=out.Filled)
def fill(body: FillRequest, folder: Path = Depends(project_folder)) -> dict[str, Any]:
    models, mark = _load(folder)
    if mark != body.models:
        raise HTTPException(status_code=409, detail="The model files changed. Check the tables again.")
    if not _filling.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="The database is already being filled")
    try:
        with _database(body, "Nothing was changed. ") as conn:
            from caligo.database.seed import seed_database

            return {"inserted": seed_database(conn, models, seed=SEED, add=body.add)}
    finally:
        _filling.release()
