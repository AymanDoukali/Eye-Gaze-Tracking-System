"""Start the MLflow UI on the project's database: uv run python scripts/mlflow_ui.py [--port 5000]

Why a launcher: on some Windows machines the registry maps `.js` to text/plain, Python's
mimetypes reads it, and MLflow then serves its JavaScript as text/plain; with `nosniff` the
browser refuses to run it and shows a blank page. MLflow serves files from a uvicorn
subprocess, so the fix (scripts/_mime/sitecustomize.py) is injected through PYTHONPATH.

Second quirk: MLflow prints its startup notice with click.echo, which writes to the Windows console
API and can fail with "OSError: Windows error: 6" (invalid handle) in some terminals, killing the
server before it starts. The notice is informative only, so it falls back to plain print.
"""
import os
import sys
from pathlib import Path

import click
from mlflow.cli import cli

from gazetrack.config import MLFLOW_URI

_echo = click.echo


def safe_echo(message=None, *args, **kwargs):
    try:
        _echo(message, *args, **kwargs)
    except OSError:
        print(message, file=sys.stderr if kwargs.get("err") else sys.stdout)


click.echo = safe_echo  # mlflow.cli looks `click.echo` up at call time

if __name__ == "__main__":
    mime_fix = str(Path(__file__).parent / "_mime")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [mime_fix, os.environ.get("PYTHONPATH")]))
    cli(["ui", "--backend-store-uri", MLFLOW_URI, *sys.argv[1:]])
