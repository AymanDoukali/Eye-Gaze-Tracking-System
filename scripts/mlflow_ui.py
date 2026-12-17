"""Start the MLflow UI on the project's database: uv run python scripts/mlflow_ui.py [--port 5000]

Why a launcher: on some Windows machines the registry maps `.js` to text/plain, Python's
mimetypes reads it, and MLflow then serves its JavaScript as text/plain; with `nosniff` the
browser refuses to run it and shows a blank page. MLflow serves files from a uvicorn
subprocess, so the fix (scripts/_mime/sitecustomize.py) is injected through PYTHONPATH.
"""
import os
import sys
from pathlib import Path

from mlflow.cli import cli

from gazetrack.config import MLFLOW_URI

if __name__ == "__main__":
    mime_fix = str(Path(__file__).parent / "_mime")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [mime_fix, os.environ.get("PYTHONPATH")]))
    cli(["ui", "--backend-store-uri", MLFLOW_URI, *sys.argv[1:]])
