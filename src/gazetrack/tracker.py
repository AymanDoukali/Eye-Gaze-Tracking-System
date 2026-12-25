from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from gazetrack.config import (
    BLINK_PAD_AFTER_S,
    FILTER_BETA,
    FILTER_KIND,
    FILTER_MEMORY,
    FILTER_MIN_CUTOFF,
    FILTER_NOISE_PX,
    FILTER_THRESHOLD,
    MODEL_TASK_PATH,
)
from gazetrack.features import BlinkDetector, Features, extract_features
from gazetrack.filters import ChangepointFilter, OneEuroFilter
from gazetrack.landmarks import FaceLandmarker
from gazetrack.model import GazeModel
from gazetrack.protocol import FACE_OVAL


@dataclass
class GazeEstimate:
    x: float  # screen pixels
    y: float
    blinking: bool  # True: eyes closed, (x, y) is the last valid estimate
    ellipse: tuple | None = None  # (semi-major px, semi-minor px, angle deg): zone holding most errors


class GazeTracker:
    """Frame in, screen position out.

    `observe()` gives raw features (what calibration records); `estimate()` needs a fitted model.
    """

    def __init__(self, screen_size, model: GazeModel | None = None, model_path=MODEL_TASK_PATH):
        self.screen_size = tuple(screen_size)
        self.model = model
        self._landmarker = FaceLandmarker(model_path)
        self.use_filter(FILTER_KIND)
        self._blink = BlinkDetector()
        self._blink_until = -np.inf  # eyelid still moving until then
        self._last: GazeEstimate | None = None
        self.outline = None  # face outline (36 points, camera px) of the latest observed frame, None without a face
        self.features: Features | None = None  # of the latest observed frame

    def use_filter(self, kind: str) -> None:
        """Smoothing of `estimate()`: "changepoint" or "one_euro", started afresh."""
        if kind not in ("changepoint", "one_euro"):
            raise ValueError(f"unknown filter {kind!r}: changepoint or one_euro")
        self.filter_kind = kind
        self._filter = (ChangepointFilter(FILTER_NOISE_PX, FILTER_THRESHOLD, FILTER_MEMORY) if kind == "changepoint"
                        else OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA))

    def observe(self, frame: np.ndarray, t: float | None = None) -> Features | None:
        """Features of the face in `frame`, or None if no face is found. `t`: capture time on the
        `time.perf_counter` clock (default: now); `feats.raw` is the Face (landmarks, pose, blendshapes)."""
        now = time.perf_counter() if t is None else t
        face = self._landmarker.detect(frame, now)
        self.outline = None if face is None else np.asarray(face.points)[list(FACE_OVAL), :2]
        self.features = None
        if face is None:
            return None
        feats = extract_features(face.points, face.pose)
        feats.raw = face
        self.features = feats
        legacy = self._blink(now, feats.ear)  # always fed: it is the fallback until the model knows the open-eye EAR
        if self.model is not None and self.model.ear_coef is not None and self._last is not None:
            feats.blinking = self.model.is_blink(feats.ear, self._last.y, feats.vector[5])
        else:
            feats.blinking = legacy
        if feats.blinking:
            self._blink_until = now + BLINK_PAD_AFTER_S
        return feats

    def estimate(self, frame: np.ndarray, t: float | None = None) -> GazeEstimate | None:
        """Smoothed gaze position, or None if there is no face or nothing valid yet."""
        if self.model is None:
            raise RuntimeError("No model: calibrate first or load one")
        feats = self.observe(frame, t)
        if feats is None:
            return None
        now = time.perf_counter() if t is None else t
        if feats.blinking or now < self._blink_until:
            feats.blinking = True
            return GazeEstimate(self._last.x, self._last.y, True, self._last.ellipse) if self._last else None
        if self.filter_kind == "changepoint":
            self._filter.noise_px = FILTER_NOISE_PX if self.model.noise_px is None else self.model.noise_px
        x, y = self._filter(self.model.predict_frame(feats, frame)[0], now)
        self._last = GazeEstimate(float(x), float(y), False, self.model.ellipse())
        return self._last

    def close(self) -> None:
        self._landmarker.close()
