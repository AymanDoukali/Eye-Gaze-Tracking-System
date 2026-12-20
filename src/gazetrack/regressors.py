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


class MLPEnsemble(RegressorMixin, BaseEstimator):
    """Mean of `n_seeds` MLPs that differ by their initialisation only (lbfgs: deterministic given the seed): removes the
    run-to-run noise of a small net, which on ~40 groups would otherwise read as a model difference."""

    def __init__(self, hidden=(16,), alpha: float = 10.0, activation: str = "tanh", n_seeds: int = 3, max_iter: int = 500):
        self.hidden, self.alpha, self.activation, self.n_seeds, self.max_iter = hidden, alpha, activation, n_seeds, max_iter

    def fit(self, X, y):
        import warnings

        from sklearn.exceptions import ConvergenceWarning
        from sklearn.neural_network import MLPRegressor

        with warnings.catch_warnings():  # lbfgs stopping early on a small fold is harmless
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.nets_ = [MLPRegressor(hidden_layer_sizes=self.hidden, activation=self.activation, alpha=self.alpha, solver="lbfgs",
                                       max_iter=self.max_iter, random_state=s).fit(X, y) for s in range(self.n_seeds)]
        return self

    def predict(self, X):
        return np.mean([n.predict(X) for n in self.nets_], axis=0)
