from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int


class FaceDetector:
    """
    Face detector using MediaPipe.
    Detects a single face per frame.
    """

    def __init__(self, min_confidence: float = 0.6):
        self._mp_face = mp.solutions.face_detection
        self._detector = self._mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_confidence,
        )

    def detect(self, frame: np.ndarray) -> Optional[BoundingBox]:
        """
        Detects the most prominent face in the frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image frame.

        Returns
        -------
        BoundingBox or None
            Face bounding box in pixel coordinates.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        if not results.detections:
            return None

        h, w, _ = frame.shape
        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box

        return BoundingBox(
            x=int(bbox.xmin * w),
            y=int(bbox.ymin * h),
            w=int(bbox.width * w),
            h=int(bbox.height * h),
        )
