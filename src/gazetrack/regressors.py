"""Regressors of the training experiments: a linear base plus a non-linear corrector on its residuals.

The base keeps the extrapolation linear (the failure seen when a whole protocol is held out), the corrector only
reshapes what the base misses inside the training range."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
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


class InverseCalibration(RegressorMixin, BaseEstimator):
    """Classical calibration (Brown 1982): fit the DIRECT model variables = g(x, y) + noise, then read a frame back by
    weighted least squares, (x, y) = argmin (v - g(t))' S^-1 (v - g(t)), t kept on the screen.

    A ridge learns the inverse (target <- variables); when the variables only explain part of y it shrinks every
    prediction toward the mean, the most at the edges. Here the variables are the noisy side, so the edges are not shrunk.
    Joint estimator (x and y together, targets in [0, 1]): the lid variables also depend on x, which is well measured.
    `degree` 1 or 2 in (x, y); `shrink` pulls the residual covariance toward its diagonal; `diag` forces it diagonal.
    shortcut: Gauss-Newton from the degree-1 solution with no line search, may stop in a local minimum of a degree-2 g."""

    joint = True

    def __init__(self, degree: int = 2, shrink: float = 0.1, diag: bool = False, ridge: float = 1e-3, steps: int = 15):
        self.degree, self.shrink, self.diag, self.ridge, self.steps = degree, shrink, diag, ridge, steps

    @staticmethod
    def _basis(T, degree):
        a, b = T[:, 0] - 0.5, T[:, 1] - 0.5
        cols = [np.ones_like(a), a, b] + ([a * a, a * b, b * b] if degree == 2 else [])
        return np.column_stack(cols)

    @staticmethod
    def _dbasis(T, degree):  # (n, p, 2): derivative of each basis function with respect to (x, y)
        a, b = T[:, 0] - 0.5, T[:, 1] - 0.5
        z, o = np.zeros_like(a), np.ones_like(a)
        rows = [(z, z), (o, z), (z, o)] + ([(2 * a, z), (b, a), (z, 2 * b)] if degree == 2 else [])
        return np.stack([np.stack(r, axis=1) for r in rows], axis=1)

    def _direct(self, V, T, degree):
        B = self._basis(T, degree)
        return np.linalg.solve(B.T @ B + self.ridge * np.eye(B.shape[1]), B.T @ V)

    def fit(self, X, Y):
        self.scaler_ = StandardScaler().fit(X)
        V = self.scaler_.transform(X)
        self.coef_ = self._direct(V, Y, self.degree)
        self.lin_ = self._direct(V, Y, 1)
        R = V - self._basis(Y, self.degree) @ self.coef_
        S = np.cov(R.T)
        S = np.diag(np.diag(S)) if self.diag else (1 - self.shrink) * S + self.shrink * np.diag(np.diag(S))
        self.W_ = np.linalg.inv(S + 1e-6 * np.eye(len(S)))
        return self

    def predict(self, X):
        V = self.scaler_.transform(X)
        L = self.lin_  # degree-1 solution in closed form: the starting point, and the answer when degree == 1
        J = L[1:].T                                              # (m, 2)
        T = 0.5 + np.linalg.solve(J.T @ self.W_ @ J + 1e-9 * np.eye(2), J.T @ self.W_ @ (V - L[0]).T).T
        T = np.clip(T, 0.0, 1.0)
        if self.degree == 1:
            return T
        for _ in range(self.steps):
            G = np.einsum("npk,pm->nmk", self._dbasis(T, 2), self.coef_)  # (n, m, 2) Jacobian of g
            r = V - self._basis(T, 2) @ self.coef_
            A = np.einsum("nmk,mj,njl->nkl", G, self.W_, G) + 1e-3 * np.eye(2)
            b = np.einsum("nmk,mj,nj->nk", G, self.W_, r)
            T = np.clip(T + np.linalg.solve(A, b[..., None])[..., 0], 0.0, 1.0)
        return T


class SessionRidge(RegressorMixin, BaseEstimator):
    """Ridge whose slopes are shared by every session and whose intercept is free per session.

    The LAST column of X is the session id (not a feature). 5.6 showed that sessions differ by a vertical shift of 55 to
    332 px with a constant sign: a pooled ridge averages those shifts and is wrong everywhere, here each session
    carries its own shift and only the relation between the variables and the screen is pooled. A session never seen
    in training gets the mean intercept. The intercepts are not penalised (1e-6)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def _onehot(self, s):
        return (np.asarray(s)[:, None] == self.ids_[None]).astype(float)

    def fit(self, X, y):
        F, s = X[:, :-1], X[:, -1]
        self.scaler_, self.ids_ = StandardScaler().fit(F), np.unique(s)
        A = np.c_[self.scaler_.transform(F), self._onehot(s)]
        P = np.diag([self.alpha] * F.shape[1] + [1e-6] * len(self.ids_))
        self.coef_ = np.linalg.solve(A.T @ A + P, A.T @ y)
        return self

    def predict(self, X):
        F, s = X[:, :-1], X[:, -1]
        k = F.shape[1]
        O = self._onehot(s)
        known = O.sum(1) > 0
        icpt = np.where(known[:, None] if self.coef_.ndim > 1 else known, O @ self.coef_[k:], np.mean(self.coef_[k:], axis=0))
        return self.scaler_.transform(F) @ self.coef_[:k] + icpt


class ResidualMap:
    """Correction (px) to add to a prediction, learned from the errors seen at a few places of the screen.

    A Gaussian process on the predicted position, with fixed settings (nothing is tuned on a handful of labels): one label corrects
    half of its own error, agreeing neighbours correct more, and the correction fades to 0 away from every label."""

    LENGTH, NOISE_PX = 0.25, 40.0  # share of the screen a label reaches; scatter of a label around the true local error

    def __init__(self, screen, points_px, residuals_px, prior_px: float = 40.0):
        self.scale = np.asarray(screen, float)
        self._gp = None
        if len(points_px):
            kernel = ConstantKernel(prior_px**2, "fixed") * RBF(self.LENGTH, "fixed") + WhiteKernel(self.NOISE_PX**2, "fixed")
            self._gp = GaussianProcessRegressor(kernel, optimizer=None).fit(np.asarray(points_px, float) / self.scale, np.asarray(residuals_px, float))

    def __call__(self, points_px) -> np.ndarray:
        """(n, 2) predictions in px -> (n, 2) corrections in px."""
        P = np.asarray(points_px, float)
        return np.zeros_like(P) if self._gp is None else self._gp.predict(P / self.scale)
