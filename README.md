# gazetrack

Estimate **approximately where you look on screen** with a plain webcam (Windows, single screen).

Pipeline: MediaPipe Face Landmarker (478 landmarks incl. iris + head pose) → per-eye iris position
in the eye's own frame + head pose → small MLP (ridge in `--mode points`) calibrated on your own gaze and on the earlier sessions
recorded on the same screen → One Euro smoothing. The live dot comes with an ellipse holding 90 % of
the model's errors: the zone you are looking at, not a pixel.

> Precision: **not measured yet.** A webcam without infrared typically gives 2-5° of visual angle
> (roughly 100-250 px on a laptop at 50 cm): good for "which zone of the screen", not for small
> buttons. The demo prints the real error on 5 unseen points after each calibration.

## Install

```
uv sync
uv run python scripts/download_model.py   # fetches models/face_landmarker.task (3.8 MB)
```

## Configuration

Every tunable (camera, blink detection, filter, calibration protocols, demo, report) is in
[config.yaml](config.yaml), read by `src/gazetrack/config.py`. Use another file with the
`GAZETRACK_CONFIG` environment variable.

## Demo

```
uv run python demo/app.py                 # continuous calibration (follow a moving dot, 90 s), then live tracking
uv run python demo/app.py --free-head     # same, tagging the session as natural head movement
uv run python demo/app.py --mode points   # original protocol: 25 fixed points, ~1 min
uv run python demo/app.py --load          # reuse data/model.joblib, skip calibration
uv run python scripts/report.py           # numeric report on the last recorded calibration
```

Sit ~50 cm from the screen, head upright, in front of a light source (not behind you). In `--mode points`, move only
your eyes; in continuous mode just follow the dot, then look at the 5 fixation points. Keys: `Space` continue, `r` recalibrate, `Esc` quit.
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

Every calibration made in the demo is logged (parameters, validation error on the 5 unseen
points, raw samples as artifact). Feature sets / hyper-parameters can be compared offline on all
recorded sessions, one run per (session, variant):

```
uv run python scripts/experiments.py
uv run python scripts/mlflow_ui.py          # http://127.0.0.1:5000
```

Use `scripts/mlflow_ui.py`, not `mlflow ui`: on machines where Windows maps `.js` to `text/plain`
(registry key `HKCU\Software\Classes\.js`), plain `mlflow ui` shows a blank page.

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
