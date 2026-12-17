"""Constants shared across the package. MediaPipe FaceMesh landmark indices (478 pts with iris)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_TASK_PATH = ROOT / "models" / "face_landmarker.task"
MODEL_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

CAMERA_SIZE = (1280, 720)
MIN_CAMERA_FPS = 20  # below this the calibration is advised against (informational, never blocking)

MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"  # dev tool: scripts/experiments.py, demo, UI
MLFLOW_EXPERIMENT = "gazetrack-calibration"

# Eye corners as seen in the image: (image-left corner, image-right corner).
# "right" eye = the subject's right eye, which appears on the left of the image.
EYE_CORNERS = {"right": (33, 133), "left": (362, 263)}
IRIS_CENTER = {"right": 468, "left": 473}
# EAR order: p1 (corner), p2, p3 (upper lid), p4 (corner), p5, p6 (lower lid)
EYE_EAR = {
    "right": (33, 160, 158, 133, 153, 144),
    "left": (362, 385, 387, 263, 373, 380),
}

EAR_BLINK_THRESHOLD = 0.18
BLINK_HOLD_FRAMES = 2  # frames ignored after a blink (eyelid still moving)

# One Euro filter (pixels): lower min_cutoff = smoother at rest, higher beta = less lag on motion.
FILTER_MIN_CUTOFF = 1.0
FILTER_BETA = 0.01
