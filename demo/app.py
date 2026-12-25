"""Full-screen demo. Run: uv run python demo/app.py

A menu opens with the session: complete calibration (~3.5 min), quick calibration (~1.5 min, needs an earlier complete
one on this screen) or demo. A calibration is followed by the live gaze dot; the demo asks which model configuration
x and y use (trained on the profile's last complete session), then shows the live dot. `--user NAME` keeps one person's
sessions and model in data/NAME/. Every session is saved raw: schema-3 `.npz` + the video of all captured frames
(see gazetrack/session.py). The live screen keeps learning from a 6-dot refresh (c) and from corrections by click
(see gazetrack/continuous.py).
"""
import argparse
import ctypes
import glob
import hashlib
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from screeninfo import get_monitors

from gazetrack import GazeModel, GazeTracker
from gazetrack.axis_model import CONFIGS, DEFAULT, PerAxisModel, l2cs_missing, student_missing, unistudent_missing
from gazetrack.camera import Webcam
from gazetrack.camera_tune import tune
from gazetrack.config import (
    BLINK_RHO,
    CAMERA_HFOV_DEG,
    CAMERA_OFFSET_MM,
    CONFIG_PATH,
    DATA_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_URI,
    MODEL_TASK_PATH,
    PROTO,
    USE_HISTORY,
    WINDOW_NAME,
)
from gazetrack.continuous import LiveLearning, Refresh, learn_click, load_labels
from gazetrack.desktop import follow
from gazetrack.history import load_history
from gazetrack.protocol import HeadGuide, local_error, refresh_targets
from gazetrack.recording import VideoRecorder, check_disk
from gazetrack.runner import Frame, Runner
from gazetrack.session import SessionRecorder, is_schema3, load_session3

WIN = WINDOW_NAME
GREY = 118
EAR_CM = 3.0  # corner-to-corner width of an eye, to estimate the distance from the camera
CURSOR_S = 2.0  # the mouse cursor stays this long after the last movement
MESSAGE_S = 3.0  # ... and the answer to a click or a key this long


def text(canvas, lines, y0=None, color=(255, 255, 255), scale=0.9, step=45, cx=None):
    """Lines centred on column `cx` (default: the middle of the canvas)."""
    h, w = canvas.shape[:2]
    cx = w // 2 if cx is None else cx
    y = y0 if y0 is not None else h // 2 - step // 2 * len(lines)
    for line in lines:
        size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
        cv2.putText(canvas, line, (cx - size[0] // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
        y += step


def target(canvas, xy, ring=0.0, cue=False):
    """Bull's-eye + cross (easier to hold than a plain dot), a ring that fills while the window is recorded."""
    x, y = int(xy[0]), int(xy[1])
    col = (255, 120, 0) if cue else (0, 0, 0)
    cv2.circle(canvas, (x, y), 24, col, -1)
    cv2.circle(canvas, (x, y), 24, (255, 255, 255), 2)
    cv2.circle(canvas, (x, y), 9, (255, 255, 255), -1)
    cv2.circle(canvas, (x, y), 3, col, -1)
    if ring > 0:
        cv2.ellipse(canvas, (x, y), (38, 38), -90, 0, 360 * ring, (0, 200, 0), 6)


def draw(view, screen, preview, result=None):
    w, h = screen
    canvas = np.full((h, w, 3), GREY, np.uint8)
    if view.kind in ("target", "gauge"):
        if view.guide is not None:  # step 2: the model silhouette (thick, green once matched) and the live one (thin) around the dot
            ghost, live, matched = view.guide
            cv2.polylines(canvas, [ghost.astype(np.int32)], True, (0, 200, 0) if matched else (255, 255, 255), 6)
            if live is not None:
                cv2.polylines(canvas, [live.astype(np.int32)], True, (255, 130, 0), 2)
        target(canvas, view.target, view.ring, view.cue)
        text(canvas, view.lines, y0=50, scale=0.8)
    elif view.kind in ("prep", "pause") and preview is not None:
        ph, pw = preview.shape[:2]
        pw2, ph2 = 640, int(640 * ph / pw)
        x0, y0 = (w - pw2) // 2, 60
        canvas[y0:y0 + ph2, x0:x0 + pw2] = cv2.resize(preview, (pw2, ph2))
        if view.guide is not None:  # between steps: the outline of step 1 (thick, green once matched) and the live one (thin) on the preview
            ghost, live, matched = view.guide
            k = pw2 / pw
            for pts, col, thick in ((ghost, (0, 200, 0) if matched else (255, 255, 255), 4), (live, (255, 130, 0), 2)):
                if pts is not None:
                    cv2.polylines(canvas, [(np.asarray(pts) * k + [x0, y0]).astype(np.int32)], True, col, thick)
        else:
            cv2.ellipse(canvas, (w // 2, y0 + ph2 // 2), (pw2 // 5, ph2 // 3), 0, 0, 360, (255, 255, 255), 2)  # guide oval
        text(canvas, [view.title], y0=y0 + ph2 + 50)
        for i, (label, ok, hint) in enumerate(view.checks):
            text(canvas, [f"{label} : {'OK' if ok else hint}"], y0=y0 + ph2 + 105 + 38 * i, scale=0.7,
                 color=(0, 220, 0) if ok else (0, 120, 255), step=38)
        text(canvas, view.lines, y0=y0 + ph2 + 105 + 38 * len(view.checks) + 20, scale=0.7)
    elif view.kind == "final" and result and "rows" in result:
        text(canvas, [view.title], y0=70)
        map_w = int(w * 0.5)
        map_h = int(map_w * h / w)
        x0, y0 = (w - map_w) // 2, 120
        cv2.rectangle(canvas, (x0, y0), (x0 + map_w, y0 + map_h), (200, 200, 200), 2)
        for tx, ty, err in result["rows"]:  # validation points: the circle is the error
            c = (int(x0 + tx / w * map_w), int(y0 + ty / h * map_h))
            cv2.circle(canvas, c, max(3, int(err / w * map_w)), (0, 200, 0) if err < 0.08 * np.hypot(w, h) else (0, 0, 255), 2)
            cv2.circle(canvas, c, 3, (0, 0, 0), -1)
        for tx, ty, err in result.get("rows_free", []):  # head-free validation points: a square
            c = (int(x0 + tx / w * map_w), int(y0 + ty / h * map_h))
            r = max(3, int(err / w * map_w))
            cv2.rectangle(canvas, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), (0, 200, 0) if err < 0.1 * np.hypot(w, h) else (0, 0, 255), 2)
            cv2.circle(canvas, c, 3, (0, 0, 0), -1)
        text(canvas, [*result.get("notes", []), *view.lines], y0=y0 + map_h + 50, scale=0.75, step=40)
    else:
        text(canvas, [view.title, "", *view.lines])
    if view.kind in ("target", "gauge", "card") and view.progress:
        cv2.rectangle(canvas, (0, h - 8), (int(w * view.progress), h), (0, 200, 0), -1)
    cv2.imshow(WIN, canvas)


def fingerprint(cam, screen, cam_fps, window_rect):
    def git(*a):
        try:
            return subprocess.run(["git", *a], check=False, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001 - not a git checkout
            return ""

    versions = {}
    for mod in ("cv2", "mediapipe", "numpy", "sklearn"):
        versions[mod] = getattr(__import__(mod), "__version__", "")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "config_yaml": CONFIG_PATH.read_text(encoding="utf-8"), "versions": versions,
            "mediapipe_model_md5": hashlib.md5(MODEL_TASK_PATH.read_bytes()).hexdigest() if MODEL_TASK_PATH.exists() else "",
            "camera": cam.properties(), "camera_fps_measured": cam_fps, "camera_offset_mm": list(CAMERA_OFFSET_MM),
            "camera_hfov_deg": CAMERA_HFOV_DEG, "screen_size": list(screen), "window_rect": list(window_rect),
            "window_matches_screen": list(window_rect[2:]) == list(screen), "started": datetime.now().isoformat(timespec="seconds")}


def log_to_mlflow(path, params, metrics):
    """MLflow run for the session (dev dependency: skipped if missing). The npz only, never the video."""
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=path.stem.removeprefix("calibration-") + "/demo", tags={"source": "demo"}):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(path))
    except Exception as exc:  # noqa: BLE001 - tracking is optional
        print(f"MLflow logging skipped: {exc}")


def last_session(folder, screen, mode=None):
    """(path, meta) of the latest complete session of this profile on this screen (of `mode` if given), or None."""
    for path in sorted(glob.glob(str(folder / "calibration-*.npz")), reverse=True):
        if is_schema3(path):
            meta = load_session3(path)["meta"]
            if meta.get("status") == "complet" and list(meta["screen_size"]) == list(screen) and mode in (None, meta.get("mode")):
                return Path(path), meta
    return None


def last_session_value(folder, screen, key):
    """`key` of the meta of the latest complete session of this profile on this screen, or None."""
    found = last_session(folder, screen)
    return found[1].get(key) if found else None


def tune_camera(cam, tracker, screen):
    """Start of every calibration: try the camera settings (size, exposure) and keep the best. The screen says what is
    going on (the window must keep pumping events, or Windows calls it unresponsive)."""
    def show(lines):
        canvas = np.full((screen[1], screen[0], 3), GREY, np.uint8)
        text(canvas, lines)
        cv2.imshow(WIN, canvas)
        cv2.waitKey(1)

    def progress(i, n, label):
        show(["Reglage de la camera", f"{i + 1}/{n} : {label}", "", "Restez face a l'ecran"])

    best, results = tune(cam, lambda image, t: (tracker.observe(image, t), cv2.waitKey(1)), progress)
    if best:
        label = f"{best['size'][0]}x{best['size'][1]}, exposition {'auto' if best['exposure'] is None else best['exposure']}"
        show(["Camera reglee", f"{label} : {best['proc_fps']:.0f} i/s traitees", "" if best["proc_fps"] >= 24 else "Cadence faible : plus de lumiere aiderait"])
        cv2.waitKey(1500)
    print(f"camera: {best} ({len(results)} reglages essayes)")
    return {"chosen": best, "tried": results}


def calibrate(cam, tracker, screen, folder, quick, cam_fps, mon_mm, tuning=None):
    """One calibration session. Returns the fitted model, or None if the user quit."""
    folder.mkdir(parents=True, exist_ok=True)
    check_disk(folder)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    npz = folder / f"calibration-{stamp}.npz"
    props = cam.properties()
    video = VideoRecorder(npz.with_suffix(".avi"), (int(props["frame_width"]), int(props["frame_height"])))
    history = load_history(screen, folder) if USE_HISTORY else None  # the new session is not on disk yet
    rect = cv2.getWindowImageRect(WIN)
    rec = SessionRecorder(npz, screen, {**fingerprint(cam, screen, cam_fps, rect), "mode": "quick" if quick else "complete",
                                        "monitor_mm": mon_mm, "user": folder.name if folder != DATA_DIR else "",
                                        "camera_tuning": tuning})
    runner = Runner(screen, rec, quick, history, seed=int(time.time()) % 100000,
                    rho=last_session_value(folder, screen, "rho") if quick else None,
                    cm_per_px=mon_mm[0] / 10 / screen[0] if mon_mm[0] else None)
    run = runner.run()
    # every captured frame of a task goes to the video, whatever the processing speed (not the time spent on cards)
    cam.on_frame = lambda *a: video.put(*a) if runner.recording else None
    last_idx, key, preview = -1, None, None
    try:
        view = next(run)
        while True:
            draw(view, screen, preview, runner.result)
            k = cv2.waitKey(1) & 0xFF
            key = None if k == 255 else k
            image, t, idx, _ = cam.read_timed(last_idx)
            last_idx, preview = idx, image
            feats = tracker.observe(image, t)
            small = image[::8, ::8]
            view = run.send(Frame(t, idx, feats, key, float(small.mean())))
    except StopIteration:
        pass
    finally:
        cam.on_frame = None
        run.close()
        rec.cap = video.close()
        rec.save(video_frames_dropped=video.dropped, video_file=npz.with_suffix(".avi").name)
    res = runner.result
    if not res or "model" not in res:
        return None, "quit", npz
    model, rep = res["model"], res["report"]
    log_to_mlflow(npz, {"mode": rec.meta["mode"], "screen": f"{screen[0]}x{screen[1]}", "model": model.kind,
                        "n_history": model.n_history, "rho": rec.meta.get("rho", "")},
                  {"val_median_px": rep.median_px, "val_p90_px": rep.p90_px, "cv_error_px": model.cv_error_px,
                   "cam_fps": cam_fps, "drift_sigma0": rec.meta.get("drift_sigma0", float("nan"))})
    print(f"{rep} | model={model.kind} cv={model.cv_error_px:.0f}px history={model.n_history} frames")
    return model, res["action"], npz


def complete_sessions(folder, screen) -> list:
    """Paths of every complete session of this profile on this screen, oldest first (the incomplete ones never train a model)."""
    return [Path(p) for p in sorted(glob.glob(str(folder / "calibration-*.npz")))
            if is_schema3(p) and load_session3(p)["meta"].get("status") == "complet" and list(load_session3(p)["meta"]["screen_size"]) == list(screen)]


def pick_and_train(screen, folder, last, escape):
    """The configuration menu (x, y, data) then the training. `last`: the session just recorded or the latest one. Returns
    (model, label), or None on Echap."""
    sessions = [p for p in complete_sessions(folder, screen) if p != last]  # the earlier ones: the history
    gaps = {"unistudent": unistudent_missing(), "student": student_missing(),
            "l2cs": next((why for p in (*sessions, last) if (why := l2cs_missing(p))), None)}  # l2cs: every session needs its cache
    keys = [k for k, c in CONFIGS.items() if not c.network] + [k for k, why in gaps.items() if why is None]
    notes = [f"Derniere calibration : {last.name}   |   historique : {len(sessions)} session(s) completes avant elle",
             "Historique : les sessions anciennes ont chacune un biais vertical propre (mesure : +15 a +48 px en y quand on en ajoute une)",
             "Reseau : premier calcul des angles ~3 min par session (ensuite en cache)", *[f"{k} : {why}" for k, why in gaps.items() if why]]
    chosen = choose_configs(screen, keys, notes=notes, escape=escape,
                            defaults=("unistudent",) * 2 if gaps["unistudent"] is None else (DEFAULT, "student"))  # UniGaze student on both axes (8.5)
    if chosen is None:
        return None
    cx, cy, full = chosen
    model = train_demo_model(screen, last, cx, cy, sessions if full else ())
    model.calibration_path = str(last)
    left_out = f" ({len(model.skipped)} sans video exploitable)" if model.skipped else ""
    return model, f"x : {CONFIGS[cx].label}   |   y : {CONFIGS[cy].label}   |   {'historique' if full else 'derniere calibration'}{left_out}"


def posture_guide(folder, screen):
    """HeadGuide on the face outline of the user's last complete calibration (where the head was while the points were taken), or None."""
    found = last_session(folder, screen, "complete") or last_session(folder, screen)
    ref = found[1].get("posture_outline") if found else None
    return None if ref is None else HeadGuide(ref, 0.0, 0.0, PROTO["posture_tol_pos"], PROTO["posture_tol_scale"])


def posture_panel(canvas, frame, guide, live_outline, t, width=420):
    """Bottom-right corner: the camera image with the calibration outline (thick, green once the live one matches) and the live outline
    (thin), plus what to do to match. shortcut: outline in the camera px of the calibration, valid while the camera size is unchanged."""
    h, w = canvas.shape[:2]
    fh, fw = frame.shape[:2]
    th = int(width * fh / fw)
    x0, y0 = w - width - 20, h - th - 70
    canvas[y0:y0 + th, x0:x0 + width] = cv2.resize(frame, (width, th))
    guide.update(t, live_outline)
    k = width / fw
    for pts, col, thick in ((guide.ghost, (0, 200, 0) if guide.matched else (255, 255, 255), 3), (live_outline, (255, 130, 0), 2)):
        if pts is not None:
            cv2.polylines(canvas, [(np.asarray(pts) * k + [x0, y0]).astype(np.int32)], True, col, thick)
    hint = "Posture : OK" if guide.matched else guide.hint(live_outline)
    cv2.putText(canvas, hint, (x0, y0 + th + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0) if guide.matched else (0, 120, 255), 2)


def set_cursor(show):
    ctypes.windll.user32.ShowCursor(bool(show))  # a counter: call it on changes only


def learning_status(model, name) -> str:
    """One line: which checkpoint runs, how many points it learned, and the error measured on the latest ones before learning them."""
    line = f"{name}   |   points appris : {len(model.labels)}"
    recent = model.recent_errors()
    if recent:
        base, current = recent
        shown = current if model.live_ok else base
        line += f"   |   erreur mesuree : {shown:.0f} px (modele de base : {base:.0f})"
        if not model.live_ok:
            line += "   |   correction moins bonne : modele de base utilise"
        if shown > 1.5 * model.target_error_px:
            line += "   |   c : rafraichissement conseille"
    return line


def refresh(cam, tracker, screen, learning):
    """The dots of a live refresh, then the variables of the kept frames. Returns the trials for `LiveLearning.learn`
    (Echap keeps the dots already accepted)."""
    model = learning.model
    targets = refresh_targets(screen, model.weak_points(), seed=int(time.time()) % 100000)
    sigma = learning.meta.get("sigma0") or np.full(6, PROTO["sigma0_min"])
    run = Refresh(targets, sigma, learning.meta.get("rho") or BLINK_RHO)
    idx = -1
    while not run.done:
        frame, t, idx, _ = cam.read_timed(idx)
        run.push(t, idx, tracker.observe(frame, t), frame)
        if run.done:
            break
        canvas = np.full((screen[1], screen[0], 3), GREY, np.uint8)
        target(canvas, run.target, run.progress)
        text(canvas, [f"Regardez le point ({run.total - len(run.queue) + 1}/{run.total})   Echap : arreter"], y0=40, scale=0.7)
        cv2.imshow(WIN, canvas)
        if cv2.waitKey(1) & 0xFF == ESC:
            break
    canvas = np.full((screen[1], screen[0], 3), GREY, np.uint8)
    text(canvas, ["Apprentissage..."])
    cv2.imshow(WIN, canvas)
    cv2.waitKey(1)
    return [(xy, "refresh", [(t, i, f, model.values(f, image)) for t, i, f, image in frames]) for xy, frames in run.accepted]


GRID = (5, 3)  # columns, rows of the error grid


def error_grid(canvas, model):
    """Each cell tinted by the error measured around it (green: the lowest, red: the highest), the 3 worst numbered, with the number
    of calibration targets and of learned live points inside it."""
    h, w = canvas.shape[:2]
    cols, rows = GRID
    cw, ch = w / cols, h / rows
    err = local_error((w, h), model.weak_points(), [((c + 0.5) * cw, (r + 0.5) * ch) for r in range(rows) for c in range(cols)])
    level = (err - err.min()) / max(np.ptp(err), 1e-6)
    cells = [(int(i % cols * cw), int(i // cols * ch), int((i % cols + 1) * cw), int((i // cols + 1) * ch)) for i in range(len(err))]
    def count(points):  # (n, 2) px -> number in each cell, same order as `cells`
        return np.histogram2d(points[:, 1], points[:, 0], bins=(rows, cols), range=((0, h), (0, w)))[0].ravel().astype(int)

    calib, live_points = count(model.seen), count(np.array([p[1] for p in model.labels]).reshape(-1, 2))
    tint = canvas.copy()
    for (x0, y0, x1, y1), v in zip(cells, level, strict=True):
        cv2.rectangle(tint, (x0, y0), (x1, y1), (0, int(255 * min(1, 2 - 2 * v)), int(255 * min(1, 2 * v))), -1)
    cv2.addWeighted(tint, 0.3, canvas, 0.7, 0, canvas)
    worst = list(np.argsort(err)[::-1][:3])
    for i, (x0, y0, x1, y1) in enumerate(cells):
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (90, 90, 90), 1)
        label = f"{err[i]:.0f} px"
        if i in worst:
            cv2.rectangle(canvas, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), (255, 255, 255), 3)
            label = f"#{worst.index(i) + 1}   {label}"
        text(canvas, [label, f"{calib[i]} calib + {live_points[i]} appris"], y0=(y0 + y1) // 2, scale=0.7, step=32, cx=(x0 + x1) // 2)
        if i in worst:
            cv2.drawMarker(canvas, ((x0 + x1) // 2, (y0 + y1) // 2 + 70), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)


def open_window():
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


FILTER_LABELS = {"changepoint": "fixation", "one_euro": "One Euro"}


def live(cam, tracker, screen, label="", guide=None, learning=None):
    last_t, fps, show, idx = time.monotonic(), 0.0, guide is not None, -1
    recent = deque(maxlen=60)  # (t, idx, features, variables) of the latest open-eye frames: what a click learns from
    mouse = {"pos": None, "until": 0.0, "click": None}
    cursor, message, message_until = False, "", 0.0
    grid = False

    def on_mouse(event, x, y, *_):
        now = time.perf_counter()
        if event == cv2.EVENT_MOUSEMOVE and (x, y) != mouse["pos"]:
            if mouse["pos"] is not None:  # the first event only says where the mouse was left
                mouse["until"] = now + CURSOR_S
            mouse["pos"] = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if now < mouse["until"]:
                mouse["click"] = (x, y, now)
            else:  # a click with no cursor on screen (to focus the window) only shows it
                mouse["until"] = now + CURSOR_S

    if learning:
        cv2.setMouseCallback(WIN, on_mouse)
    try:
        while True:
            frame, t, idx, _ = cam.read_timed(idx)  # the newest frame, at once if one arrived while we computed
            est = tracker.estimate(frame)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
            last_t = now
            if learning and est and not est.blinking:
                recent.append((t, idx, tracker.features, learning.model.last_values))
            if mouse["click"]:
                x, y, t_click = mouse["click"]
                mouse["click"] = None
                _, message = learn_click(learning, recent, (x, y), t_click)
                message_until = now + MESSAGE_S
            visible = time.perf_counter() < mouse["until"]
            if visible != cursor:
                cursor = visible
                set_cursor(cursor)
            canvas = np.zeros((screen[1], screen[0], 3), np.uint8)
            if grid:
                error_grid(canvas, learning.model)
            if show:
                posture_panel(canvas, frame, guide, tracker.outline, now)
            if est:
                color = (0, 0, 255) if est.blinking else (0, 255, 0)
                if est.ellipse and not est.blinking:  # zone that holds 90 % of the errors, faint
                    a, b, angle = est.ellipse
                    zone = canvas.copy()
                    cv2.ellipse(zone, (int(est.x), int(est.y)), (int(a), int(b)), angle, 0, 360, (90, 90, 0), -1)
                    cv2.addWeighted(zone, 0.5, canvas, 0.5, 0, canvas)
                    cv2.ellipse(canvas, (int(est.x), int(est.y)), (int(a), int(b)), angle, 0, 360, (200, 200, 0), 2)
                cv2.circle(canvas, (int(est.x), int(est.y)), 25, color, -1)
            keys = f"FPS {fps:.0f}   m: menu   Echap: quitter" + ("   p: silhouette" if guide is not None else "")
            keys += f"   f: filtre ({FILTER_LABELS[tracker.filter_kind]})"
            lines = [keys + ("   w: travailler   e: grille d'erreur   c: rafraichir   u: annuler   clic: corriger" if learning else ""), label]
            if learning:
                lines += [learning_status(learning.model, learning.name), message if now < message_until else ""]
            text(canvas, lines, y0=40, scale=0.7, step=32)
            cv2.imshow(WIN, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k == ESC:
                return False
            if k == ord("p") and guide is not None:
                show = not show
            if k == ord("f"):
                tracker.use_filter("one_euro" if tracker.filter_kind == "changepoint" else "changepoint")
            if k in (ord("m"), ord("r")):
                return True
            if k == ord("w") and learning:  # the screen is given back: the gaze is followed over the usual applications
                if cursor:
                    set_cursor(False)
                    cursor = False
                cv2.destroyWindow(WIN)
                cv2.waitKey(1)
                monitor = get_monitors()[0]
                try:
                    follow(cam, tracker, screen, (monitor.x, monitor.y), learning)
                finally:
                    open_window()
                    cv2.setMouseCallback(WIN, on_mouse)
                idx, last_t = -1, time.monotonic()
                recent.clear()
                mouse.update(pos=None, until=0.0, click=None)
            if k == ord("e") and learning:
                grid = not grid
            if k == ord("c") and learning:
                results = learning.learn(refresh(cam, tracker, screen, learning))
                errors = [error for ok, error in results if ok]
                message = f"{len(errors)} points appris" + (f" (erreur avant : {np.median(errors):.0f} px)" if errors else "")
                message_until, idx = time.monotonic() + MESSAGE_S, -1
                recent.clear()
                mouse["click"] = None
            if k == ord("u") and learning:
                message = "Dernier point annule" if learning.undo() else "Aucun point a annuler"
                message_until = now + MESSAGE_S
    finally:
        if learning:
            cv2.setMouseCallback(WIN, lambda *_: None)
            if cursor:
                set_cursor(False)
            learning.checkpoint()


def start_learning(screen, folder, model) -> LiveLearning:
    """The live dataset and checkpoints of `model`; when earlier points exist, a menu picks where to resume from."""
    learning = LiveLearning(folder, model.calibration_path, model)
    older = learning.checkpoints()
    if len(older) > 1 or load_labels(learning.data):
        earlier = older[1:-1][::-1][:6]  # newest first; the latest has its own entry, the base too
        numbers = [None, *[n for n, _ in earlier], 0]
        names = [f"Dernier etat (ckpt-{older[-1][0]:03d} et les points suivants)",
                 *[f"ckpt-{n:03d} : {info['n_labels']} points, {info['date'].replace('T', ' ')}" for n, info in earlier],
                 "Modele de base (calibration seule)"]
        choice = menu(screen, "Points appris : reprendre depuis", [(name, True) for name in names])
        learning.restore(numbers[choice or 0])
    return learning


UP, DOWN, LEFT, RIGHT, ENTER, ESC, TAB = 2490368, 2621440, 2424832, 2555904, 13, 27, 9  # cv2.waitKeyEx on Windows


def next_enabled(enabled, i, step):
    """Index of the next enabled entry from `i` in direction `step` (stays on `i` when it is the only one)."""
    for _ in range(len(enabled)):
        i = (i + step) % len(enabled)
        if enabled[i]:
            return i
    return i


def menu(screen, title, options, notes=(), selected=0):
    """options: [(label, enabled)]. Up/Down + Enter, or the number. Returns the index, or None on Echap."""
    enabled = [ok for _, ok in options]
    selected = selected if enabled[selected] else next_enabled(enabled, selected, 1)
    while True:
        canvas = np.full((screen[1], screen[0], 3), GREY, np.uint8)
        text(canvas, [title], y0=screen[1] // 4, scale=1.3)
        for i, (label, ok) in enumerate(options):
            text(canvas, [f"{'>' if i == selected else ' '} {i + 1}. {label}"], y0=screen[1] // 3 + 70 * i + 40,
                 color=(255, 255, 255) if i == selected else ((200, 200, 200) if ok else (80, 80, 80)), scale=1.0 if i == selected else 0.9)
        text(canvas, [*notes, "", "Fleches + Entree, ou le numero   |   Echap : quitter"], y0=screen[1] - 40 * (len(notes) + 2) - 20,
             color=(220, 220, 220), scale=0.6, step=36)
        cv2.imshow(WIN, canvas)
        k = cv2.waitKeyEx(30)
        if k == ESC:
            return None
        if k in (UP, DOWN):
            selected = next_enabled(enabled, selected, -1 if k == UP else 1)
        elif k == ENTER:
            return selected
        elif ord("1") <= k < ord("1") + len(options) and enabled[k - ord("1")]:
            return k - ord("1")


DATA_CHOICES = ("Derniere calibration seule", "Toutes les sessions completes (historique)")


def choose_configs(screen, keys, notes=(), defaults=(DEFAULT, DEFAULT), escape="retour"):
    """Three columns: the configuration of x, of y, and the data they are trained on (DATA_CHOICES). Left/Right (or Tab) switch
    column, Up/Down change the choice, Enter validates. Returns (config of x, config of y, True for the whole history), or None on Echap."""
    cols = [("x (horizontal)", [CONFIGS[k].label for k in keys]), ("y (vertical)", [CONFIGS[k].label for k in keys]),
            ("donnees d'entrainement", list(DATA_CHOICES))]
    pick, side = [keys.index(d) if d in keys else 0 for d in defaults] + [0], 0
    while True:
        canvas = np.full((screen[1], screen[0], 3), GREY, np.uint8)
        text(canvas, ["Configuration des modeles"], y0=screen[1] // 6, scale=1.2)
        for col, (name, labels) in enumerate(cols):
            cx = screen[0] * (2 * col + 1) // 6
            text(canvas, [name], y0=screen[1] // 3, color=(0, 220, 255) if col == side else (255, 255, 255), scale=0.95, cx=cx)
            for i, label in enumerate(labels):
                text(canvas, [f"{'>' if i == pick[col] else ' '} {label}"], y0=screen[1] // 3 + 60 + 50 * i,
                     color=(255, 255, 255) if i == pick[col] else (190, 190, 190), scale=0.6 if i != pick[col] else 0.65, cx=cx)
        text(canvas, [*notes, "", f"Gauche/Droite : colonne   |   Haut/Bas : choix   |   Entree : lancer   |   Echap : {escape}"],
             y0=screen[1] - 40 * (len(notes) + 2) - 20, color=(220, 220, 220), scale=0.6, step=36)
        cv2.imshow(WIN, canvas)
        k = cv2.waitKeyEx(30)
        if k == ESC:
            return None
        if k in (LEFT, RIGHT, TAB):
            side = (side + (-1 if k == LEFT else 1)) % len(cols)
        elif k in (UP, DOWN):
            pick[side] = (pick[side] + (-1 if k == UP else 1)) % len(cols[side][1])
        elif k == ENTER:
            return keys[pick[0]], keys[pick[1]], bool(pick[2])


def train_demo_model(screen, path, config_x, config_y, history=()):
    """PerAxisModel.from_session in a thread, the window keeps pumping events meanwhile. Returns the model."""
    box = {}
    worker = threading.Thread(target=lambda: box.update(model=PerAxisModel.from_session(path, config_x, config_y, history)), daemon=True)
    worker.start()
    t0 = time.monotonic()
    while worker.is_alive():
        canvas = np.full((screen[1], screen[0], 3), GREY, np.uint8)
        text(canvas, ["Entrainement des modeles", f"x : {CONFIGS[config_x].label}", f"y : {CONFIGS[config_y].label}",
                      f"{len(history) + 1} session(s)", "", f"{time.monotonic() - t0:.0f} s"])
        cv2.imshow(WIN, canvas)
        cv2.waitKey(100)
    worker.join()
    return box["model"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="", help="profile: sessions and model go to data/NAME/ (default: data/)")
    parser.add_argument("--load", action="store_true", help="skip the menu once: start on the profile's model.joblib")
    args = parser.parse_args()
    folder = DATA_DIR / args.user if args.user else DATA_DIR

    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # window pixels == screen pixels
    mon = get_monitors()[0]
    screen = (mon.width, mon.height)
    mon_mm = [mon.width_mm, mon.height_mm]

    open_window()
    ctypes.windll.user32.ShowCursor(False)  # a cursor on screen attracts the gaze
    model_path = folder / "model.joblib"
    tracker = GazeTracker(screen, GazeModel.load(model_path) if args.load else None)
    label = "modele enregistre" if args.load else ""
    try:
        with Webcam() as cam:
            mode = None if args.load else "menu"
            while True:
                learning = None  # only a per-axis model learns while it runs (not a loaded model, not the one of the calibration)
                if mode == "menu":
                    complete = last_session(folder, screen, "complete") or last_session(folder, screen)
                    entry = menu(screen, "Eye-gaze tracking", [
                        ("Calibration complete (~3,5 min)", True),
                        ("Calibration rapide (~1,5 min)", complete is not None),
                        ("Demo (choix des modeles x / y)", complete is not None)],
                        notes=["" if complete else "Premiere session de ce profil : faire une calibration complete."],
                        selected=0 if complete is None else 1)
                    if entry is None:
                        break
                    mode = ("complete", "quick", "demo")[entry]
                if mode in ("complete", "quick"):
                    tuning = tune_camera(cam, tracker, screen)
                    cam_fps = cam.measure_fps()
                    model, action, last = calibrate(cam, tracker, screen, folder, mode == "quick", cam_fps, mon_mm, tuning)
                    if model is None:  # quit during the session (saved as incomplete): back to the menu
                        mode = "menu"
                        continue
                    tracker.model = model
                    model.save(model_path)
                    label = f"calibration {mode} (modele de la calibration)"
                    if action == "redo":
                        continue
                    picked = pick_and_train(screen, folder, last, "garder le modele de la calibration") if action == "start" else None
                    if picked:
                        tracker.model, label = picked
                        learning = start_learning(screen, folder, tracker.model)
                elif mode == "demo":
                    picked = pick_and_train(screen, folder, last_session(folder, screen)[0], "retour")
                    if picked is None:
                        mode = "menu"
                        continue
                    tracker.model, label = picked
                    learning = start_learning(screen, folder, tracker.model)
                if not live(cam, tracker, screen, label, posture_guide(folder, screen), learning):
                    break
                mode = "menu"
    finally:
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
