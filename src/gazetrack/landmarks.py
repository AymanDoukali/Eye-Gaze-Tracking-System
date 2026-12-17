from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gazetrack.config import MODEL_TASK_PATH


@dataclass
class Face:
    points: np.ndarray  # (478, 3) float32; x, y in pixels (sub-pixel), z in x-pixel units
    pose: np.ndarray    # (4, 4) face-to-camera transform from MediaPipe


class FaceLandmarker:
    """MediaPipe Face Landmarker (Tasks API): 478 landmarks incl. iris + head pose matrix."""

    def __init__(self, model_path=MODEL_TASK_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} missing: run `uv run scripts/download_model.py`")
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray) -> Face | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)  # strictly increasing
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.face_landmarks or not len(result.facial_transformation_matrixes):
            return None
        h, w = frame_bgr.shape[:2]
        pts = np.array([(p.x * w, p.y * h, p.z * w) for p in result.face_landmarks[0]], np.float32)
        return Face(pts, np.asarray(result.facial_transformation_matrixes[0], dtype=float))

    def close(self) -> None:
        self._landmarker.close()
