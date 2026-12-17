"""Numeric report on recorded calibrations: the last session, compared with the earlier ones.

    uv run python scripts/report.py                    # every data/calibration-*.npz
    uv run python scripts/report.py a.npz b.npz        # chosen sessions (last = analysed one)

Writes data/report-<session>.md, prints it, and logs its metrics + the file to MLflow.
"""
import glob
import math
import sys
from pathlib import Path

from gazetrack.config import MLFLOW_EXPERIMENT, MLFLOW_URI, ROOT
from gazetrack.report import build_report

sys.stdout.reconfigure(encoding="utf-8")  # the report has arrows and accents; Windows consoles are cp1252
paths = sys.argv[1:] or sorted(glob.glob(str(ROOT / "data" / "calibration-*.npz")))
if not paths:
    sys.exit("No calibration found in data/: run the demo first.")
markdown, metrics = build_report(paths)
name = Path(max(paths)).stem.removeprefix("calibration-")
out = ROOT / "data" / f"report-{name}.md"
out.write_text(markdown, encoding="utf-8")
print(markdown)
print(f"\nSaved {out}")

try:
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=f"{name}/report", tags={"source": "report"}):
        mlflow.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
        mlflow.log_artifact(str(out))
except Exception as exc:  # noqa: BLE001 - tracking is optional
    print(f"MLflow logging skipped: {exc}")
