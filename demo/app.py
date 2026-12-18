"""Full-screen demo: calibrate, then show a live gaze dot. Run: uv run python demo/app.py

Calibration modes: `--mode continuous` (default: follow a moving dot, then 5 fixation points that
measure the error) or `--mode points` (25 fixation points, the original protocol).
"""
import argparse
import ctypes
import time
from datetime import datetime

import cv2
import numpy as np
from screeninfo import get_monitors

from gazetrack import CalibrationSession, ContinuousCalibration, GazeModel, GazeTracker
from gazetrack.camera import Webcam
from gazetrack.config import (
    DATA_DIR,
    FRAMES,
    MAX_RETRIES,
    MIN_CAMERA_FPS,
    MLFLOW_EXPERIMENT,
    MLFLOW_URI,
    MODEL_KIND,
    POINT_TIMEOUT_S,
    SETTLE_S,
    USE_HISTORY,
    VALIDATION_SETTLE_S,
    WARN_PCT,
    WINDOW_NAME,
)
from gazetrack.history import load_history

DATA, WIN = DATA_DIR, WINDOW_NAME


def text(canvas, lines, y0=None, color=(255, 255, 255)):
    h, w = canvas.shape[:2]
    y = y0 if y0 is not None else h // 2 - 20 * len(lines)
    for line in lines:
        size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        cv2.putText(canvas, line, ((w - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        y += 45


def wait_key(screen, lines, keys):
    canvas = np.zeros((screen[1], screen[0], 3), np.uint8)
    text(canvas, lines)
    cv2.imshow(WIN, canvas)
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == 27:
            return None
        if k in keys:
            return k


def check_camera(cam, screen, free_head, mode="points"):
    """Measure the camera's real frame rate and show it with the instructions.
    Returns the fps, or None on Esc. A low rate only warns: Space still starts, `r` measures again."""
    pose = ("Bougez la tete naturellement, comme en lisant." if free_head
            else "Tete droite, bougez seulement les yeux.")
    while True:
        wait = np.zeros((screen[1], screen[0], 3), np.uint8)
        text(wait, ["Mesure de la camera..."])
        cv2.imshow(WIN, wait)
        cv2.waitKey(1)
        fps = cam.measure_fps()
        task = ("Suivez le point des yeux, sans le quitter." if mode == "continuous"
                else "Regardez chaque point jusqu'a ce qu'il disparaisse.")
        lines = ["Calibration", pose, task, f"Camera : {fps:.0f} images/s"]
        keys = {32}
        if fps < MIN_CAMERA_FPS:
            lines += [f"Cadence basse (< {MIN_CAMERA_FPS}) : la precision sera degradee.",
                      "Une autre application utilise peut-etre la camera, ou la lumiere est faible.",
                      "r : mesurer a nouveau"]
            keys.add(ord("r"))
        key = wait_key(screen, [*lines, "Espace : commencer"], keys)
        if key is None:
            return None
        if key == 32:
            return fps


def capture_point(cam, tracker, screen, target, progress, settle=SETTLE_S):
    """Show one target. Returns (valid frames for the model, every frame seen, no-face count),
    or None on Esc. Frames before `settle` seconds are not valid. Stops after FRAMES valid frames
    or POINT_TIMEOUT_S."""
    w, h = screen
    frames, raw, no_face, start = [], [], 0, time.monotonic()
    while True:
        feats = tracker.observe(cam.read())  # keep the landmarker running during the settle time
        elapsed = time.monotonic() - start
        if feats is None:
            no_face += 1
        else:
            raw.append([elapsed, *feats.vector, *feats.extra])
        canvas = np.zeros((h, w, 3), np.uint8)
        radius = int(30 - 22 * min(elapsed / settle, 1))  # shrinking dot = "look here"
        cv2.circle(canvas, (int(target[0]), int(target[1])), radius, (0, 255, 255), -1)
        text(canvas, [progress], y0=40)
        cv2.imshow(WIN, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return None
        if elapsed > settle and feats is not None and not feats.blinking:
            frames.append(feats.vector)
        if len(frames) >= FRAMES or elapsed > POINT_TIMEOUT_S:
            return np.array(frames), np.array(raw), no_face


def log_to_mlflow(raw_path, params, metrics):
    """Record the calibration in MLflow (dev dependency: skipped if missing, never breaks the demo)."""
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=raw_path.stem.removeprefix("calibration-") + "/demo",
                              tags={"source": "demo"}):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(raw_path))  # raw samples: re-usable by scripts/experiments.py
    except Exception as exc:  # noqa: BLE001 - tracking is optional
        print(f"MLflow logging skipped: {exc}")


def val_metrics(report, model, cam_fps):
    return {"val_median_px": report.median_px, "val_p90_px": report.p90_px,
            "val_median_pct": report.median_pct, "val_p90_pct": report.p90_pct,
            "cv_error_px": model.cv_error_px, "cam_fps": cam_fps}


def finish(model, report, raw_path, screen, extra_lines):
    """Persist the model and show the result. Returns the key pressed (Space or r), None on Esc."""
    DATA.mkdir(exist_ok=True)
    model.save(DATA / "model.joblib")
    advice = ["Precision faible: 'r' pour recalibrer"] if report.median_pct > WARN_PCT else []
    return wait_key(screen, [str(report), *extra_lines, *advice, "Espace: demarrer   r: recalibrer"],
                    {32, ord("r")})


def calibrate_points(cam, tracker, screen, posture="still", cam_fps=float("nan")):
    """Returns the fitted model, or None if the user aborted."""
    session = CalibrationSession(screen)
    for i, target in enumerate(session.targets):
        for _ in range(MAX_RETRIES):
            captured = capture_point(cam, tracker, screen, target, f"{i + 1}/{len(session.targets)}")
            if captured is None:
                return None
            frames, raw, no_face = captured
            if len(frames) and session.add_point(frames, raw, no_face):
                break
        else:
            wait_key(screen, ["Visage non detecte ou regard instable.", "Verifiez l'eclairage. Echap."], {27})
            return None
    model, report = session.fit()
    DATA.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    raw_path = DATA / f"calibration-{stamp}.npz"
    session.save_raw(raw_path, posture=posture, settle_s=SETTLE_S, frames_per_point=FRAMES,
                     cam_fps=cam_fps)
    log_to_mlflow(raw_path, {"mode": "points", "screen": f"{screen[0]}x{screen[1]}", "posture": posture,
                             "n_train": len(session.X_train), "n_val": len(session.X_val),
                             "alpha": model.alpha}, val_metrics(report, model, cam_fps))
    print(report, f"| alpha={model.alpha} cv={model.cv_error_px:.0f}px")
    key = finish(model, report, raw_path, screen, [])
    return None if key is None else (model if key == 32 else calibrate_points(cam, tracker, screen, posture, cam_fps))


def calibrate_continuous(cam, tracker, screen, posture="free", cam_fps=float("nan")):
    """Follow a moving dot for DURATION_S, then look at 5 fixation points that measure the error.
    Returns the fitted model, or None if the user aborted."""
    w, h = screen
    session = ContinuousCalibration(screen)
    start = time.monotonic()
    while (t := time.monotonic() - start) < session.duration_s:
        feats = tracker.observe(cam.read())
        if feats is None:
            session.no_face += 1
        else:
            session.add_frame(t, feats)
        canvas = np.zeros((h, w, 3), np.uint8)
        x, y = session.path.target_at(t)
        cv2.circle(canvas, (int(x), int(y)), 22, (0, 255, 255), -1)
        text(canvas, [f"Suivez le point   {session.duration_s - t:.0f} s"], y0=40)
        cv2.imshow(WIN, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return None
    for i, target in enumerate(session.val_targets):
        for _ in range(MAX_RETRIES):
            captured = capture_point(cam, tracker, screen, target, f"Verification {i + 1}/{len(session.val_targets)}",
                                     settle=VALIDATION_SETTLE_S)
            if captured is None:
                return None
            if len(captured[0]) and session.add_validation(captured[0]):
                break
        else:
            wait_key(screen, ["Visage non detecte ou regard instable.", "Verifiez l'eclairage. Echap."], {27})
            return None
    history = load_history(screen) if USE_HISTORY else None  # earlier sessions; the new one is not saved yet
    model, report, info = session.fit(MODEL_KIND, history)
    DATA.mkdir(exist_ok=True)
    raw_path = DATA / f"calibration-{datetime.now().strftime('%Y%m%d-%H%M%S')}.npz"
    session.save_raw(raw_path, posture=posture, cam_fps=cam_fps)
    lag_ms = info["lag_s"] * 1000
    a, b, _ = model.ellipse()
    inside = int(model.inside_ellipse(model.predict(np.array(session.X_val)) - session.val_targets).sum())
    log_to_mlflow(raw_path, {"mode": "continuous", "screen": f"{w}x{h}", "posture": posture, "model": model.kind,
                             "n_frames": info["n_frames"], "n_history": model.n_history, "alpha": model.alpha,
                             "lag_ms": lag_ms},
                  {**val_metrics(report, model, cam_fps), "ellipse_a_px": a, "ellipse_b_px": b,
                   "val_inside_ellipse": inside})
    print(report, f"| model={model.kind} lag={lag_ms:.0f}ms blocks-cv={model.cv_error_px:.0f}px "
                  f"frames={info['n_frames']}+{model.n_history} history | ellipse {a:.0f}x{b:.0f}px, "
                  f"{inside}/{len(session.X_val)} validation points inside")
    key = finish(model, report, raw_path, screen,
                 [(f"Retard : {lag_ms:.0f} ms   Erreur par blocs : {model.cv_error_px:.0f} px   "
                  f"Historique : {model.n_history} frames"),
                  f"Zone a 90 % : ellipse {a:.0f} x {b:.0f} px   {inside}/{len(session.X_val)} points de verification dedans"])
    return None if key is None else (model if key == 32 else calibrate_continuous(cam, tracker, screen, posture, cam_fps))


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
    parser.add_argument("--load", nargs="?", const=str(DATA / "model.joblib"),
                        help="skip calibration and load a saved model")
    parser.add_argument("--free-head", action="store_true",
                        help="calibrate while moving the head naturally (recorded as posture=free)")
    parser.add_argument("--mode", choices=["continuous", "points"], default="continuous",
                        help="calibration protocol (default: continuous)")
    args = parser.parse_args()
    calibrate = calibrate_continuous if args.mode == "continuous" else calibrate_points
    posture = "free" if args.free_head else "still"

    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # window pixels == screen pixels
    mon = get_monitors()[0]
    screen = (mon.width, mon.height)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    tracker = GazeTracker(screen, GazeModel.load(args.load) if args.load else None)
    try:
        with Webcam() as cam:
            need_calibration = args.load is None
            while True:
                if need_calibration:
                    cam_fps = check_camera(cam, screen, args.free_head, args.mode)
                    if cam_fps is None:
                        break
                    tracker.model = calibrate(cam, tracker, screen, posture, cam_fps)
                    if tracker.model is None:
                        break
                if not live(cam, tracker, screen):
                    break
                need_calibration = True  # 'r' pressed
    finally:
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
