import numpy as np

from gazetrack.model import GazeModel

SCREEN = (1920, 1080)


def _data(n_points=20, frames=5, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (n_points, 2))
    P = np.repeat(pts, frames, axis=0)
    # features: noisy affine function of the target position + 2 nuisance dimensions
    X = np.c_[0.3 * P[:, 0] + 0.1, 0.5 * P[:, 1] - 0.2, rng.normal(size=(len(P), 2))]
    X[:, :2] += rng.normal(scale=noise, size=(len(P), 2))
    return X, P * SCREEN, np.repeat(np.arange(n_points), frames)


def test_recovers_affine_mapping():
    X, Y, g = _data()
    model = GazeModel(SCREEN).fit(X, Y, g)
    Xt, Yt, _ = _data(seed=1)
    err = np.linalg.norm(model.predict(Xt) - Yt, axis=1).mean()
    assert err < 60  # px, on a 1920x1080 screen
    assert model.cv_error_px < 80


def test_predictions_clipped_to_screen():
    X, Y, g = _data()
    model = GazeModel(SCREEN).fit(X, Y, g)
    out = model.predict(X * 100)
    assert (out >= 0).all() and (out[:, 0] <= SCREEN[0] - 1).all() and (out[:, 1] <= SCREEN[1] - 1).all()


def test_save_load_roundtrip(tmp_path):
    X, Y, g = _data()
    model = GazeModel(SCREEN).fit(X, Y, g)
    model.save(tmp_path / "m.joblib")
    loaded = GazeModel.load(tmp_path / "m.joblib")
    np.testing.assert_allclose(loaded.predict(X), model.predict(X))


def test_mlp_with_history_and_error_ellipse():
    X, Y, g = _data(n_points=30, frames=4)
    Xh, Yh, _ = _data(n_points=20, frames=4, seed=5)
    folds = [(np.flatnonzero(g % 4 != k), np.flatnonzero(g % 4 == k)) for k in range(4)]
    model = GazeModel(SCREEN, "mlp").fit(X, Y, folds=folds, history=(Xh, Yh))
    assert model.n_history == len(Xh) and model.cv_error_px < 150
    a, b, angle = model.ellipse()
    assert a >= b > 0 and -180 <= angle <= 180
    Xt, Yt, _ = _data(seed=1)
    inside = model.inside_ellipse(model.predict(Xt) - Yt).mean()
    assert 0.7 < inside <= 1.0  # the 90 % ellipse holds most unseen points


def test_open_eye_ear_follows_gaze_height_and_flags_blinks():
    rng = np.random.default_rng(0)
    n = 200
    Y = np.c_[rng.uniform(0, SCREEN[0], n), rng.uniform(0, SCREEN[1], n)]
    X = np.c_[rng.normal(size=(n, 5)), np.zeros(n)]  # last column: head pitch
    ear = 0.32 - 0.08 * Y[:, 1] / SCREEN[1]  # lids lower when looking down
    model = GazeModel(SCREEN).fit(X, Y, np.arange(n), ear=ear)
    top, bottom = 50, SCREEN[1] - 50
    assert not model.is_blink(0.31, top, 0.0) and not model.is_blink(0.25, bottom, 0.0)  # open eyes, any height
    assert model.is_blink(0.10, top, 0.0) and model.is_blink(0.10, bottom, 0.0)
    assert GazeModel(SCREEN).ear_coef is None  # models saved before this still load
