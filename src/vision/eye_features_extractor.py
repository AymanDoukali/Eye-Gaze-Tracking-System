from dataclasses import dataclass
import numpy as np
import cv2
from typing import Dict, Optional


@dataclass
class EyeFeatures:
    ear: float
    pupil_center: np.ndarray  # (x, y) in normalized eye coords
    corner_vector: np.ndarray
    is_blinking: bool
    eye_image: Optional[np.ndarray]


class EyeFeatureExtractor:
    """
    Extracts geometric and optional appearance-based features from one eye.
    """

    def __init__(
        self,
        eye_image_size=(32, 16),
        ear_blink_threshold=0.18,
        extract_image=True,
        pupil_threshold=50,
    ):
        self.eye_image_size = eye_image_size
        self.ear_blink_threshold = ear_blink_threshold
        self.extract_image = extract_image
        self.threshold = pupil_threshold  # for pupil detection
    def extract(
        self,
        eye_landmarks: np.ndarray,
        frame: np.ndarray
    ) -> EyeFeatures:
        """
        Args:
            eye_landmarks: (N, 2) eye landmarks in pixel coordinates
            frame: original BGR frame

        Returns:
            EyeFeatures object
        """
        ear = self._compute_ear(eye_landmarks) # Eye Aspect Ratio
        is_blinking = ear < self.ear_blink_threshold

        corner_vector = self._compute_corner_vector(eye_landmarks)

        eye_img, pupil_center = self._extract_eye_image_and_pupil(
            eye_landmarks, frame
        )

        return EyeFeatures(
            ear=ear,
            pupil_center=pupil_center,
            corner_vector=corner_vector,
            is_blinking=is_blinking,
            eye_image=eye_img if self.extract_image else None
        )

    def _compute_ear(self, lm: np.ndarray) -> float:
        # Expected landmark order: [p1, p2, p3, p4, p5, p6]
        vertical_1 = np.linalg.norm(lm[1] - lm[5])
        vertical_2 = np.linalg.norm(lm[2] - lm[4])
        horizontal = np.linalg.norm(lm[0] - lm[3])
        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    def _compute_corner_vector(self, lm: np.ndarray) -> np.ndarray:
        vec = lm[3] - lm[0]
        return vec / (np.linalg.norm(vec) + 1e-6)

    def _extract_eye_image_and_pupil(
        self,
        lm: np.ndarray,
        frame: np.ndarray
    ):
        x_min, y_min = lm.min(axis=0).astype(int)
        x_max, y_max = lm.max(axis=0).astype(int)

        eye_crop = frame[y_min:y_max, x_min:x_max]
        if eye_crop.size == 0:
            return None, None

        gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, self.eye_image_size)

        # Simple pupil estimation via thresholding
        _, thresh = cv2.threshold(
            resized, self.threshold, 255, cv2.THRESH_BINARY_INV
        )

        moments = cv2.moments(thresh)
        if moments["m00"] == 0:
            pupil = np.array([0.5, 0.5])
        else:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            pupil = np.array([
                cx / self.eye_image_size[0],
                cy / self.eye_image_size[1]
            ])

        return resized, pupil
