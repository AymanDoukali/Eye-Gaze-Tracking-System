import numpy as np
from typing import Dict, List, Tuple


class CalibrationDataset:
    """
    Stores gaze calibration samples.
    """

    def __init__(self):
        self.data: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
            "left_eye": [],
            "right_eye": [],
            "both_eyes": []
        }

    def add_sample(self,
        left_features: np.ndarray,
        right_features: np.ndarray,
        screen_point: Tuple[float, float]):
        """
        Add a single calibration sample.

        Args:
            left_features: (D,) left eye gaze feature vector
            right_features: (D,) right eye gaze feature vector
            screen_point: (x, y) screen coordinates in pixels
        """
        y = np.array(screen_point)

        self.data["left_eye"].append((left_features, y))
        self.data["right_eye"].append((right_features, y))
        self.data["both_eyes"].append((
            np.concatenate([left_features, right_features]), y
        ))

    def as_arrays(self, mode: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            X: (N, D) feature matrix
            Y: (N, 2) target matrix
        """
        X, Y = zip(*self.data[mode])
        return np.vstack(X), np.vstack(Y)
