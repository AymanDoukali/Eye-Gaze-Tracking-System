# gazetrack

Estimate **approximately where you look on screen** with a plain webcam (Windows, single screen).

Pipeline: MediaPipe Face Landmarker (478 landmarks incl. iris + head pose) → per-eye iris position
in the eye's own frame + head pose → small MLP calibrated on your own gaze and on the earlier sessions
recorded on the same screen → smoothing that holds still while the gaze does (`f` in the demo: One Euro instead). The live dot comes with an ellipse holding 90 % of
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
uv run python demo/app.py                 # menu: complete calibration / quick calibration / demo
uv run python demo/app.py --user ALICE    # one profile per person: data/ALICE/ (sessions, model)
uv run python demo/app.py --load          # skip the menu once: live tracking with the profile's model.joblib
uv run python scripts/report.py           # collection-quality report on the last recorded session
uv run python scripts/export_dataset.py   # CSV of every frame / validation point
```

The menu opens with the session. **Complete calibration** (~3.5 min); **quick calibration** (~1.5 min, offered once the profile
has a complete session on this screen); **demo**: a second menu picks, for x and for y separately, a model configuration
(`gazetrack/axis_model.py`: ridge on the retained variables, ridge on the 6 base variables, ridge + boosting, production MLP,
ridge + the **student** network's angles, ridge + the L2CS-Net teacher's angles). The student (ResNet18, 192 px, `gazetrack/dl.py`)
imitates L2CS-Net in 22 ms per frame: the whole live loop runs at ~28 frames/s. It needs the `dl` group, `models/student/`
(`scripts/distill_data.py` then `scripts/train_student.py`, ~1 h of CPU) and, the first time on a session, ~2 min to read its video.
The teacher needs 0.3 s per frame and the cache of `scripts/dl_features.py`. Models are trained in a few seconds (boosting/MLP: 15-30 s)
on the profile's last complete session, nothing is saved. After a calibration (complete or quick) a **configuration menu** opens, the same as the demo's: the configuration of x, of y, and the data the
models are trained on, **the last calibration alone** or **every complete session of the profile** (the history). Echap keeps the model fitted at the end of the
calibration (MLP on the 6 base variables, trained on this session + the history). Then the live dot; `m` goes back to the menu.

**Learning while it runs** (with a model chosen in the configuration menu). The regressors stay as the calibration left them;
a small local error map (a Gaussian process on the screen position) is added on top, learned from labels given live:
**`w` gives you the screen back**: a ring follows your gaze over your usual applications and every left click is learned (you are
taken to be looking where you click; white flash: learned, red: refused). Close the small "Suivi du regard" window to return. The
camera and the network keep running; a click is stored as face landmarks and a position, no image, no window title, no key. At most
3 of the 24 points the correction uses come from one area, so repeated clicks on a taskbar do not push the others out.
`e` shows a 5×3 grid with the error measured around each cell and the number of calibration and live points in it (the 3 worst numbered), to know where to click;
`c` shows 6 dots (~20 s), placed first where the model is weak; a **click** says "I was looking there" (move the mouse: the cursor
appears; look at the spot, not at the green dot, and click); `u` cancels the last label. A label more than 300 px from the estimate, or
given while the gaze was moving, is refused. The screen shows the error measured on the latest labels *before* they were learned,
for the running model and for the base model; if the map does worse over the last 12 labels, the base model is used again.
Labels go to their own dataset, `data/<user>/continuous/<calibration>/`, never used to train a base model. Checkpoints are written
every 6 labels and when leaving the live screen, in `data/<user>/checkpoints/<calibration>-<x>-<y>/` (`ckpt-000` is the base, none
is overwritten); the demo then offers to resume from the latest state, an earlier checkpoint or the base. A new calibration starts
a new base. `scripts/replay_corrections.py` replays all this on recorded sessions (~40 s).
The live screen shows, bottom right, the camera with the face outline of the last calibration (thick, green once your live outline matches)
and what to do to sit where you were while the points were taken; `p` hides it. The UniGaze **student** (`unistudent`: ResNet18 on the
ETH-XGaze-normalised face, ~45 ms per frame, `scripts/distill_unigaze_data.py` then `scripts/train_unistudent.py`) is the default for y.
Steps: 0 preparation (preview + five lights: face, distance, centring, light, frame rate; 2.5 s on the centre for the noise floor;
5 requested blinks), 1 fixations (25 points + 8 never-learned validation points, each accepted automatically only when the
eye really landed, stayed still and is where the fast model expects it), 2 head moves with the eyes held on a point,
3 pursuit (random point-to-point sweeps), 4 drift check. A face lost for 0.5 s pauses the session. Keys: `Space` continue,
`L` visual correction (none / glasses / lenses), `Esc` quit (the session is saved as incomplete), `m` back to the menu in live mode.
Sit ~50 cm from the screen, in front of a light source (not behind you).

Each session writes `calibration-<stamp>.npz` (schema 3, see `gazetrack/session.py`) and `calibration-<stamp>.avi`, the
full-frame video of every captured frame: landmarks, features and labels can be recomputed. Labels are never stored, they come
from `labelled_frames(session)`; blinks are masked offline with `features.blink_mask` (two-sided: a lasting step down of the
gaze is not a blink). Old sessions (schema 1-2) stay readable by the report and the history.

## Library

```python
from gazetrack import GazeModel, GazeTracker
from gazetrack.camera import Webcam

tracker = GazeTracker(screen_size=(1920, 1080), model=GazeModel.load("data/model.joblib"))
with Webcam() as cam:
    est = tracker.estimate(cam.read())   # GazeEstimate(x, y, blinking) or None (no face)
```

To calibrate from your own UI: `runner.Runner(screen, SessionRecorder(path, screen)).run()` is a generator, send it
`Frame(t, idx, tracker.observe(image, t), key)` and draw each `View` it yields; at the end `runner.result["model"]`
is fitted. It needs no camera or window, so it is tested with a simulated user. See `demo/app.py`.

## Layout

```
src/gazetrack/   camera, recording, landmarks, features, filters, model, tracker,
                 protocol (plan, fixation gate, checks), runner (session generator), session (schema 3, labels),
                 continuous (labels given live, their dataset, checkpoints)
demo/app.py      full-screen calibration + live dot
tests/           pytest on synthetic data (no webcam needed)
```

## Experiments (MLflow)

Every calibration made in the demo is logged (parameters, validation error on the unseen
points, the `.npz` as artifact, never the video). Feature sets / hyper-parameters can be compared offline on all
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
