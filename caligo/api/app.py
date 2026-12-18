"""FastAPI application factory serving the Caligo REST API and offline-first minimal Web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from caligo import __version__
from caligo.api.routes import api_router, entities_router
from caligo.storage.registry import ModelRegistry

STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "static"


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    app = FastAPI(
        title="Caligo — Synthetic Data Platform",
        version=__version__,
        description="Offline-first, deterministic, privacy-aware synthetic data platform.",
    )
    app.state.registry = ModelRegistry(root_dir=data_dir)
    app.include_router(api_router)
    app.include_router(entities_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
