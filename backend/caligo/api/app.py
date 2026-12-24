"""FastAPI application factory serving the Caligo REST API and offline-first minimal Web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from caligo.version import __version__
from caligo.api.routes import api_router, entities_router
from caligo.storage.project import ProjectRegistry, ReadOnlyProjectError
from caligo.storage.registry import ModelRegistry

STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "static"


def create_app(data_dir: Path | str | None = None, registry: ModelRegistry | None = None) -> FastAPI:
    app = FastAPI(
        title="Caligo — Synthetic Data Platform",
        version=__version__,
        description="Offline-first, deterministic, privacy-aware synthetic data platform.",
    )
    app.state.registry = registry or ModelRegistry(root_dir=data_dir)
    app.include_router(api_router)
    app.include_router(entities_router)

    @app.exception_handler(ReadOnlyProjectError)
    def read_only(_request: Request, exc: ReadOnlyProjectError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    if isinstance(registry, ProjectRegistry):
        # No bundled web page here: it saves and deletes models, which a project refuses.
        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/entities")

    elif STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


def __getattr__(name: str) -> FastAPI:
    """Build the default `app` only when asked for (`uvicorn caligo.api.app:app`).

    Importing this module must not create a model registry: `caligo serve` has none.
    """
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
