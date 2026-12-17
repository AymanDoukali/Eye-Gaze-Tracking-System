from __future__ import annotations

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def build_pipeline(alpha: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


class GazeModel:
    """Maps a feature vector to a screen position in pixels.

    Fitted on normalised targets (0..1) so both axes weigh the same; the Ridge penalty is chosen
    by leave-one-group-out CV, where a group is one calibration point (frames of the same point
    are near-duplicates, so a random split would leak and hide the real error).
    """

    def __init__(self, screen_size: tuple[int, int]):
        self.screen_size = tuple(screen_size)
        self.pipeline = None
        self.alpha = self.cv_error_px = None

    def fit(self, X: np.ndarray, Y_px: np.ndarray, groups: np.ndarray | None = None,
            folds: list | None = None) -> GazeModel:
        """`groups`: one id per sample (leave-one-group-out CV). Or `folds`: explicit
        (train_idx, test_idx) pairs whose test sets partition the samples (blocked CV)."""
        scale = np.array(self.screen_size, dtype=float)
        Y = np.asarray(Y_px, dtype=float) / scale
        cv, kw = (folds, {}) if folds is not None else (LeaveOneGroupOut(), {"groups": groups})
        best = (np.inf, None)
        for alpha in ALPHAS:
            pred = cross_val_predict(build_pipeline(alpha), X, Y, cv=cv, **kw)
            err = np.linalg.norm((pred - Y) * scale, axis=1).mean()
            if err < best[0]:
                best = (err, alpha)
        self.cv_error_px, self.alpha = best
        self.pipeline = build_pipeline(self.alpha).fit(X, Y)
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
