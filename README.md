# gazetrack

Estimate **approximately where you look on screen** with a plain webcam (Windows, single screen).

Pipeline: MediaPipe Face Landmarker (478 landmarks incl. iris + head pose) → per-eye iris position
in the eye's own frame + head pose → ridge regression calibrated on your own gaze → One Euro
smoothing.

> Precision: **not measured yet.** A webcam without infrared typically gives 2-5° of visual angle
> (roughly 100-250 px on a laptop at 50 cm): good for "which zone of the screen", not for small
> buttons. The demo prints the real error on 5 unseen points after each calibration.

## Install

```
uv sync
uv run python scripts/download_model.py   # fetches models/face_landmarker.task (3.8 MB)
```

## Demo

```
uv run python demo/app.py                 # calibrate (25 points, ~1 min), then live tracking
uv run python demo/app.py --load          # reuse data/model.joblib, skip calibration
```

Sit ~50 cm from the screen, head upright, in front of a light source (not behind you). Move only
your eyes during calibration. Keys: `Space` continue, `r` recalibrate, `Esc` quit.
Each calibration saves its raw samples to `data/calibration-*.npz` for offline tuning.

## Library

```python
from gazetrack import GazeModel, GazeTracker
from gazetrack.camera import Webcam

tracker = GazeTracker(screen_size=(1920, 1080), model=GazeModel.load("data/model.joblib"))
with Webcam() as cam:
    est = tracker.estimate(cam.read())   # GazeEstimate(x, y, blinking) or None (no face)
```

To calibrate from your own UI: `CalibrationSession` (targets, per-point `add_point(frames)` with
`tracker.observe(frame).vector` frames, then `fit()` → model + `ErrorReport`). See `demo/app.py`.

## Layout

```
src/gazetrack/   camera, landmarks, features, filters, model, calibration, tracker
demo/app.py      full-screen calibration + live dot
tests/           pytest on synthetic data (no webcam needed)
```

## Experiments (MLflow)

Compare feature sets / hyper-parameters on the recorded sessions in `data/`, one run per
(session, variant), tracked in `mlflow.db`:

```
uv run python scripts/experiments.py
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Develop

```
uv run pytest
uv run ruff check .
```

## Known limits

- One face, one screen, Windows (DirectShow camera, DPI call in the demo).
- The head must stay roughly where it was during calibration; head pose is a model input but it
  only compensates small moves. Recalibrate (`r`) after changing seat or lighting.
- Glasses reflections and low light degrade the iris landmarks.
