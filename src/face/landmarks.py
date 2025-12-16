from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


class FaceLandmarkDetector:
    """
    Detects facial landmarks using MediaPipe Face Mesh.
    """

    def __init__(self, static_mode: bool = False, max_faces: int = 1):
        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=static_mode,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Detects facial landmarks.

        Parameters
        ----------
        frame : np.ndarray
            BGR image.

        Returns
        -------
        np.ndarray or None
            Array of shape (468, 2) with pixel coordinates.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        h, w, _ = frame.shape
        landmarks = results.multi_face_landmarks[0]

        points = np.array(
            [(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark],
            dtype=np.int32,
        )

        return points
