from __future__ import annotations

from itertools import product

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DEGREES = (1, 2)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def build_pipeline(degree: int, alpha: float):
    return make_pipeline(
        StandardScaler(), PolynomialFeatures(degree, include_bias=False), Ridge(alpha=alpha)
    )


class GazeModel:
    """Maps a feature vector to a screen position in pixels.

    Fitted on normalised targets (0..1) so both axes weigh the same; hyper-parameters are chosen
    by leave-one-group-out CV, where a group is one calibration point (frames of the same point
    are near-duplicates, so a random split would leak and hide the real error).
    """

    def __init__(self, screen_size: tuple[int, int]):
        self.screen_size = tuple(screen_size)
        self.pipeline = None
        self.degree = self.alpha = self.cv_error_px = None

    def fit(self, X: np.ndarray, Y_px: np.ndarray, groups: np.ndarray) -> GazeModel:
        scale = np.array(self.screen_size, dtype=float)
        Y = np.asarray(Y_px, dtype=float) / scale
        logo = LeaveOneGroupOut()
        best = (np.inf, None, None)
        for degree, alpha in product(DEGREES, ALPHAS):
            pred = cross_val_predict(build_pipeline(degree, alpha), X, Y, groups=groups, cv=logo)
            err = np.linalg.norm((pred - Y) * scale, axis=1).mean()
            if err < best[0]:
                best = (err, degree, alpha)
        self.cv_error_px, self.degree, self.alpha = best
        self.pipeline = build_pipeline(self.degree, self.alpha).fit(X, Y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(N, D) features -> (N, 2) pixel positions clipped to the screen."""
        scale = np.array(self.screen_size, dtype=float)
        pred = self.pipeline.predict(np.atleast_2d(X)) * scale
        return np.clip(pred, 0, scale - 1)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> GazeModel:
        return joblib.load(path)
