from __future__ import annotations

import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gazetrack.config import ALPHAS, BLINK_RHO, ELLIPSE_QUANTILE, MLP_ALPHA, MLP_HIDDEN


def build_pipeline(alpha: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def build_mlp():
    # lbfgs: small data, deterministic; alpha = L2 penalty (nested CV picked 32 units, alpha 10)
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=MLP_HIDDEN, alpha=MLP_ALPHA,
                                                        solver="lbfgs", max_iter=1000, random_state=0))


class GazeModel:
    """Maps a feature vector to a screen position in pixels, with the error it typically makes.

    Fitted on normalised targets (0..1) so both axes weigh the same. `kind="ridge"` picks the Ridge
    penalty by CV; `kind="mlp"` is a small fixed network. The CV is blocked (a group is one
    calibration point, or a block of time): frames of the same point are near-duplicates, so a
    random split would leak and hide the real error. Its out-of-fold residuals give `cov_px`, the
    covariance of the error, from which `ellipse()` draws the zone the gaze falls in.
    """

    kind = "ridge"  # class defaults: models saved before these attributes existed still load
    cov_px = None
    noise_px = None  # per axis, frame-to-frame std of the estimate while the gaze is still (input of the live filter)
    n_history = 0
    ear_coef = None  # open-eye EAR ~ a + b*y/H + c*head_pitch, see expected_ear
    blink_rho = BLINK_RHO

    def __init__(self, screen_size: tuple[int, int], kind: str = "ridge"):
        self.screen_size = tuple(screen_size)
        self.kind = kind
        self.pipeline = None
        self.alpha = self.cv_error_px = None

    def fit(self, X: np.ndarray, Y_px: np.ndarray, groups: np.ndarray | None = None,
            folds: list | None = None, history: tuple | None = None, ear: np.ndarray | None = None) -> GazeModel:
        """`groups`: one id per sample (leave-one-group-out CV). Or `folds`: explicit
        (train_idx, test_idx) pairs whose test sets partition the samples (blocked CV).
        `history`: (X, Y_px) of earlier sessions, always added to the training side, never tested on.
        `ear`: EAR of each sample (blink-free rows only): fits the open-eye EAR the live blink detector expects."""
        scale = np.array(self.screen_size, dtype=float)
        if ear is not None:
            A = np.c_[np.ones(len(X)), np.asarray(Y_px, float)[:, 1] / scale[1], np.asarray(X)[:, 5]]
            self.ear_coef = np.linalg.lstsq(A, np.asarray(ear, float), rcond=None)[0]
        Y = np.asarray(Y_px, dtype=float) / scale
        if folds is None:
            folds = list(LeaveOneGroupOut().split(X, groups=groups))
        Xh, Yh = (np.empty((0, X.shape[1])), np.empty((0, 2))) if history is None else (history[0], history[1] / scale)
        self.n_history = len(Xh)

        def out_of_fold(make):
            pred = np.empty_like(Y)
            for tr, te in folds:
                pred[te] = make().fit(np.vstack([X[tr], Xh]), np.vstack([Y[tr], Yh])).predict(X[te])
            return pred

        with warnings.catch_warnings():  # lbfgs stopping early on a tiny fold is harmless
            warnings.simplefilter("ignore", ConvergenceWarning)
            self._fit_models(X, Y, Xh, Yh, scale, out_of_fold)
        return self

    def _fit_models(self, X, Y, Xh, Yh, scale, out_of_fold) -> None:
        if self.kind == "mlp":
            pred = out_of_fold(build_mlp)
            make = build_mlp
        else:
            best = (np.inf, None, None)
            for alpha in ALPHAS:
                pred = out_of_fold(lambda a=alpha: build_pipeline(a))
                err = np.linalg.norm((pred - Y) * scale, axis=1).mean()
                if err < best[0]:
                    best = (err, alpha, pred)
            _, self.alpha, pred = best
            make = lambda: build_pipeline(self.alpha)
        residual = (pred - Y) * scale
        self.cv_error_px = float(np.linalg.norm(residual, axis=1).mean())
        self.cov_px = np.cov(residual.T)
        self.pipeline = make().fit(np.vstack([X, Xh]), np.vstack([Y, Yh]))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(N, D) features -> (N, 2) pixel positions clipped to the screen."""
        scale = np.array(self.screen_size, dtype=float)
        pred = self.pipeline.predict(np.atleast_2d(X)) * scale
        return np.clip(pred, 0, scale - 1)

    def predict_frame(self, feats, frame=None) -> np.ndarray:
        """Live entry point: `feats` is a features.Features, `frame` the camera image (some models need more than the 6 variables)."""
        return self.predict(feats.vector)

    def is_blink(self, ear: float, y_px: float, head_pitch: float) -> bool:
        """EAR under rho x what an open eye shows at this gaze height and head pitch. `y_px` is the last
        valid estimate: the current frame's own gaze is unusable while the lid moves."""
        a, b, c = self.ear_coef
        return ear < self.blink_rho * (a + b * y_px / self.screen_size[1] + c * head_pitch)

    def ellipse(self, quantile: float = ELLIPSE_QUANTILE):
        """(semi-major px, semi-minor px, angle of the major axis in degrees) of the zone that holds
        `quantile` of the errors, assuming a Gaussian error (checked on recorded sessions)."""
        if self.cov_px is None:
            return None
        values, vectors = np.linalg.eigh(self.cov_px)
        k = -2 * np.log(1 - quantile)  # chi-square quantile, 2 degrees of freedom
        a, b = np.sqrt(np.maximum(values[::-1], 0) * k)
        return float(a), float(b), float(np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1])))

    def inside_ellipse(self, errors_px: np.ndarray, quantile: float = ELLIPSE_QUANTILE) -> np.ndarray:
        """Which (prediction - truth) vectors fall inside the ellipse."""
        d2 = np.einsum("ij,jk,ik->i", errors_px, np.linalg.inv(self.cov_px), errors_px)
        return d2 <= -2 * np.log(1 - quantile)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> GazeModel:
        return joblib.load(path)
