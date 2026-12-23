import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gazetrack.regressors import InverseCalibration


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.uniform(0, 1, (n, 2))
    base = np.column_stack([T[:, 0] - 0.5, T[:, 1] - 0.5, (T[:, 1] - 0.5) ** 2, 0.5 * (T[:, 0] - 0.5) + 0.8 * (T[:, 1] - 0.5)])
    V = base * np.array([2.0, 0.6, 1.0, 1.0]) + rng.normal(0, 0.35, (n, 4))  # variable 2 (y) is weak: R2 well under 1
    return V, T


def test_the_inverse_does_not_shrink_the_edges_like_a_ridge_does():
    V, T = _data(3000, 0)
    Vt, Tt = _data(3000, 1)
    inv = InverseCalibration(degree=2).fit(V, T).predict(Vt)
    rid = make_pipeline(StandardScaler(), Ridge(1.0)).fit(V, T).predict(Vt)
    assert inv.shape == (3000, 2) and inv.min() >= 0 and inv.max() <= 1
    edge = Tt[:, 1] > 0.9
    bias = lambda P: abs((P[edge, 1] - Tt[edge, 1]).mean())
    assert bias(inv) < 0.6 * bias(rid)                       # the ridge pulls the top edge toward the middle
    slope = lambda P: np.polyfit(Tt[:, 1], P[:, 1], 1)[0]    # calibration slope: 1 = no shrinkage
    assert slope(rid) < 0.5 and slope(inv) > 0.65             # 1 = no shrinkage; the price (variance) shows in the mean error, not tested here


def test_degree_one_is_the_closed_form_and_stays_on_the_screen():
    V, T = _data()
    p = InverseCalibration(degree=1).fit(V, T).predict(V * 50)  # absurd inputs: clipped to [0, 1]
    assert p.min() >= 0 and p.max() <= 1


def test_session_ridge_pools_the_slopes_and_keeps_one_intercept_per_session():
    from gazetrack.regressors import SessionRidge

    rng = np.random.default_rng(0)
    shifts = {0: 0.0, 1: 0.30, 2: -0.25}                       # each session sits at its own vertical offset
    X = np.vstack([np.c_[rng.normal(size=(400, 2)), np.full(400, s)] for s in shifts])
    y = np.concatenate([0.5 + 0.2 * X[i * 400:(i + 1) * 400, 0] - 0.1 * X[i * 400:(i + 1) * 400, 1] + o for i, o in enumerate(shifts.values())])
    pooled = make_pipeline(StandardScaler(), Ridge(1.0)).fit(X[:, :2], y)
    m = SessionRidge(1.0).fit(X, y)
    assert np.abs(m.predict(X) - y).max() < 1e-2                # exact up to ridge shrinkage
    assert np.abs(pooled.predict(X[:, :2]) - y).max() > 0.2     # the pooled ridge cannot
    Xn = np.c_[rng.normal(size=(5, 2)), np.full(5, 9.0)]        # unseen session: mean intercept, no crash
    assert np.isfinite(m.predict(Xn)).all()
