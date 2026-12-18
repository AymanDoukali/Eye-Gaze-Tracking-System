from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from gazetrack.config import (
    BLINK_HOLD_FRAMES,
    FILTER_BETA,
    FILTER_MIN_CUTOFF,
    MODEL_TASK_PATH,
)
from gazetrack.features import BlinkDetector, Features, extract_features
from gazetrack.filters import OneEuroFilter
from gazetrack.landmarks import FaceLandmarker
from gazetrack.model import GazeModel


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
        self._filter = OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA)
        self._blink = BlinkDetector()
        self._blink_hold = 0
        self._last: GazeEstimate | None = None

    def observe(self, frame: np.ndarray) -> Features | None:
        """Features of the face in `frame`, or None if no face is found."""
        face = self._landmarker.detect(frame)
        if face is None:
            return None
        feats = extract_features(face.points, face.pose)
        feats.blinking = self._blink(time.monotonic(), feats.ear)
        return feats

    def estimate(self, frame: np.ndarray) -> GazeEstimate | None:
        """Smoothed gaze position, or None if there is no face or nothing valid yet."""
        if self.model is None:
            raise RuntimeError("No model: calibrate first or load one")
        feats = self.observe(frame)
        if feats is None:
            return None
        if feats.blinking:
            self._blink_hold = BLINK_HOLD_FRAMES
            blinking = True
        elif self._blink_hold > 0:  # eyelids still moving right after a blink
            self._blink_hold -= 1
            blinking = True
        else:
            blinking = False
        if blinking:
            return GazeEstimate(self._last.x, self._last.y, True, self._last.ellipse) if self._last else None
        x, y = self._filter(self.model.predict(feats.vector)[0], time.monotonic())
        self._last = GazeEstimate(float(x), float(y), False, self.model.ellipse())
        return self._last

    def close(self) -> None:
        self._landmarker.close()
