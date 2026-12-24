# Caligo backend

The `caligo` package provides the synthetic data engine, the `caligo` CLI,
and a FastAPI application that serves the offline UI from `caligo/web/static/`.

From this directory, with Python 3.11+ and a virtual environment active, run

```sh
python -m pip install -e ".[dev]"
python -m pytest
python -m uvicorn caligo.api.app:app --host 127.0.0.1 --port 8000
```

The development install includes the dependencies for the tests that use
the shared benchmark helpers. The SDV comparison and legacy migration tests
also require `sdv` and `PyYAML`, respectively.

The source checkout uses the repository's `data/models/` directory regardless
of where you launch the server. To use another registry, set
`CALIGO_DATA_DIR` to its absolute path before starting the server.
