"""Regressors of the training experiments: a linear base plus a non-linear corrector on its residuals.

The base keeps the extrapolation linear (the failure seen when a whole protocol is held out), the corrector only
reshapes what the base misses inside the training range."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Subsampled(RegressorMixin, BaseEstimator):
    """Fits `estimator` on at most `max_points` evenly spaced rows: neighbouring frames are near-duplicates, so a
    kernel method loses nothing and a GP stays affordable."""

    def __init__(self, estimator=None, max_points: int = 600):
        self.estimator, self.max_points = estimator, max_points

    def fit(self, X, y):
        keep = slice(None, None, max(1, int(np.ceil(len(X) / self.max_points))))
        self.model_ = clone(self.estimator).fit(X[keep], y[keep])
        return self

    def predict(self, X):
        return self.model_.predict(X)


class ResidualOf(RegressorMixin, BaseEstimator):
    """prediction = ridge(X) + corrector(standardised X) fitted on the ridge's residuals."""

    def __init__(self, corrector=None, alpha: float = 1.0):
        self.corrector, self.alpha = corrector, alpha

    def fit(self, X, y):
        self.base_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X, y)
        self.scaler_ = StandardScaler().fit(X)
        self.corrector_ = clone(self.corrector).fit(self.scaler_.transform(X), y - self.base_.predict(X))
        return self

    def predict(self, X):
        return self.base_.predict(X) + self.corrector_.predict(self.scaler_.transform(X))
