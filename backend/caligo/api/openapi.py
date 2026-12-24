"""Print the OpenAPI schema without starting a server: `python -m caligo.api.openapi`."""

from __future__ import annotations

import json
import os
import sys
import tempfile


def main() -> None:
    # Importing the app creates a model registry. Keep that away from real data.
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CALIGO_DATA_DIR"] = tmp
        from caligo.api.app import app

        json.dump(app.openapi(), sys.stdout, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
