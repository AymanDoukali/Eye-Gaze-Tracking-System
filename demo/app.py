"""Full-screen demo: calibrate, then show a live gaze dot. Run: uv run python demo/app.py"""
import argparse
import ctypes
import time
from datetime import datetime

import cv2
import numpy as np
from screeninfo import get_monitors

from gazetrack import CalibrationSession, GazeModel, GazeTracker
from gazetrack.camera import Webcam
from gazetrack.config import MIN_CAMERA_FPS, MLFLOW_EXPERIMENT, MLFLOW_URI, ROOT

DATA = ROOT / "data"
WIN = "gazetrack"
SETTLE_S = 0.7      # time for the eye to reach the target before recording
FRAMES = 30         # valid frames recorded per target
POINT_TIMEOUT_S = 5.0
MAX_RETRIES = 3
WARN_PCT = 8.0      # median validation error (% of diagonal) above which we advise redoing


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


def check_camera(cam, screen, free_head):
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
        lines = ["Calibration", pose, "Regardez chaque point jusqu'a ce qu'il disparaisse.",
                 f"Camera : {fps:.0f} images/s"]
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


def capture_point(cam, tracker, screen, target, progress):
    """Show one target. Returns (valid frames for the model, every frame seen, no-face count),
    or None on Esc. Stops after FRAMES valid frames or POINT_TIMEOUT_S."""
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
        radius = int(30 - 22 * min(elapsed / SETTLE_S, 1))  # shrinking dot = "look here"
        cv2.circle(canvas, (int(target[0]), int(target[1])), radius, (0, 255, 255), -1)
        text(canvas, [progress], y0=40)
        cv2.imshow(WIN, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return None
        if elapsed > SETTLE_S and feats is not None and not feats.blinking:
            frames.append(feats.vector)
        if len(frames) >= FRAMES or elapsed > POINT_TIMEOUT_S:
            return np.array(frames), np.array(raw), no_face


def log_to_mlflow(session, model, report, raw_path, posture, cam_fps):
    """Record the calibration in MLflow (dev dependency: skipped if missing, never breaks the demo)."""
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=raw_path.stem.removeprefix("calibration-") + "/demo",
                              tags={"source": "demo"}):
            mlflow.log_params({"screen": f"{session.screen_size[0]}x{session.screen_size[1]}",
                               "n_train": len(session.X_train), "n_val": len(session.X_val),
                               "n_features": len(session.X_train[0]),
                               "alpha": model.alpha, "posture": posture})
            mlflow.log_metrics({"val_median_px": report.median_px, "val_p90_px": report.p90_px,
                                "val_median_pct": report.median_pct, "val_p90_pct": report.p90_pct,
                                "cv_error_px": model.cv_error_px, "cam_fps": cam_fps})
            mlflow.log_artifact(str(raw_path))  # raw samples: re-usable by scripts/experiments.py
    except Exception as exc:  # noqa: BLE001 - tracking is optional
        print(f"MLflow logging skipped: {exc}")


def calibrate(cam, tracker, screen, posture="still", cam_fps=float("nan")):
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
    model.save(DATA / "model.joblib")
    log_to_mlflow(session, model, report, raw_path, posture, cam_fps)
    print(report, f"| alpha={model.alpha} cv={model.cv_error_px:.0f}px")
    advice = ["Precision faible: 'r' pour recalibrer"] if report.median_pct > WARN_PCT else []
    key = wait_key(screen, [str(report), *advice, "Espace: demarrer   r: recalibrer"], {32, ord("r")})
    return None if key is None else (model if key == 32 else calibrate(cam, tracker, screen, posture, cam_fps))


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
    args = parser.parse_args()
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
                    cam_fps = check_camera(cam, screen, args.free_head)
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
