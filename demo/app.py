"""Full-screen demo: calibrate, then show a live gaze dot. Run: uv run python demo/app.py

One command. A profile without earlier session (or `--full`) gets the complete calibration (~3.5 min),
otherwise the quick one (~1.5 min). `--user NAME` keeps one person's sessions and model in data/NAME/.
Every session is saved raw: schema-3 `.npz` + the video of all captured frames (see gazetrack/session.py).
"""
import argparse
import ctypes
import glob
import hashlib
import subprocess
import time
from datetime import datetime

import cv2
import numpy as np
from screeninfo import get_monitors

from gazetrack import GazeModel, GazeTracker
from gazetrack.camera import Webcam
from gazetrack.camera_tune import tune
from gazetrack.config import (
    CAMERA_HFOV_DEG,
    CAMERA_OFFSET_MM,
    CONFIG_PATH,
    DATA_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_URI,
    MODEL_TASK_PATH,
    USE_HISTORY,
    WINDOW_NAME,
)
from gazetrack.history import load_history
from gazetrack.recording import VideoRecorder, check_disk
from gazetrack.runner import Frame, Runner
from gazetrack.session import SessionRecorder, is_schema3, load_session3

WIN = WINDOW_NAME
GREY = 118
EAR_CM = 3.0  # corner-to-corner width of an eye, to estimate the distance from the camera


def text(canvas, lines, y0=None, color=(255, 255, 255), scale=0.9, step=45):
    h, w = canvas.shape[:2]
    y = y0 if y0 is not None else h // 2 - step // 2 * len(lines)
    for line in lines:
        size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
        cv2.putText(canvas, line, ((w - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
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


def last_session_value(folder, screen, key):
    """`key` of the meta of the latest complete session of this profile on this screen, or None."""
    for path in sorted(glob.glob(str(folder / "calibration-*.npz")), reverse=True):
        if is_schema3(path):
            meta = load_session3(path)["meta"]
            if meta.get("status") == "complet" and list(meta["screen_size"]) == list(screen) and key in meta:
                return meta[key]
    return None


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
        return None, "quit"
    model, rep = res["model"], res["report"]
    log_to_mlflow(npz, {"mode": rec.meta["mode"], "screen": f"{screen[0]}x{screen[1]}", "model": model.kind,
                        "n_history": model.n_history, "rho": rec.meta.get("rho", "")},
                  {"val_median_px": rep.median_px, "val_p90_px": rep.p90_px, "cv_error_px": model.cv_error_px,
                   "cam_fps": cam_fps, "drift_sigma0": rec.meta.get("drift_sigma0", float("nan"))})
    print(f"{rep} | model={model.kind} cv={model.cv_error_px:.0f}px history={model.n_history} frames")
    return model, res["action"]


def live(cam, tracker, screen):
    last_t, fps = time.monotonic(), 0.0
    while True:
        est = tracker.estimate(cam.read())
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
        last_t = now
        canvas = np.zeros((screen[1], screen[0], 3), np.uint8)
        if est:
            color = (0, 0, 255) if est.blinking else (0, 255, 0)
            if est.ellipse and not est.blinking:  # zone that holds 90 % of the errors, faint
                a, b, angle = est.ellipse
                zone = canvas.copy()
                cv2.ellipse(zone, (int(est.x), int(est.y)), (int(a), int(b)), angle, 0, 360, (90, 90, 0), -1)
                cv2.addWeighted(zone, 0.5, canvas, 0.5, 0, canvas)
                cv2.ellipse(canvas, (int(est.x), int(est.y)), (int(a), int(b)), angle, 0, 360, (200, 200, 0), 2)
            cv2.circle(canvas, (int(est.x), int(est.y)), 25, color, -1)
        text(canvas, [f"FPS {fps:.0f}   r: recalibrer   Echap: quitter"], y0=40)
        cv2.imshow(WIN, canvas)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            return False
        if k == ord("r"):
            return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="", help="profile: sessions and model go to data/NAME/ (default: data/)")
    parser.add_argument("--full", action="store_true", help="complete calibration even if the profile has history")
    parser.add_argument("--load", action="store_true", help="skip calibration, load the profile's model.joblib")
    args = parser.parse_args()
    folder = DATA_DIR / args.user if args.user else DATA_DIR

    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # window pixels == screen pixels
    mon = get_monitors()[0]
    screen = (mon.width, mon.height)
    mon_mm = [mon.width_mm, mon.height_mm]

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    ctypes.windll.user32.ShowCursor(False)  # a cursor on screen attracts the gaze
    model_path = folder / "model.joblib"
    tracker = GazeTracker(screen, GazeModel.load(model_path) if args.load else None)
    try:
        with Webcam() as cam:
            need_calibration = not args.load
            while True:
                if need_calibration:
                    tuning = tune_camera(cam, tracker, screen)
                    cam_fps = cam.measure_fps()
                    quick = not args.full and last_session_value(folder, screen, "status") is not None
                    model, action = calibrate(cam, tracker, screen, folder, quick, cam_fps, mon_mm, tuning)
                    if model is None:
                        break
                    tracker.model = model
                    model.save(model_path)
                    if action == "redo":
                        continue
                if not live(cam, tracker, screen):
                    break
                need_calibration = True  # 'r' pressed
    finally:
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
