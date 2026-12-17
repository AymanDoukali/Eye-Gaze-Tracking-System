import numpy as np

from gazetrack.calibration import MIN_FRAMES, CalibrationSession, aggregate_frames

SCREEN = (1920, 1080)


def _frames(target_px, rng, n=30, noise=0.005):
    """Fake per-frame features for a given target: affine in the target + noise."""
    t = np.asarray(target_px) / SCREEN
    base = np.array([0.3 * t[0], 0.5 * t[1], 0.2 * t[0] + 0.1, 0.4 * t[1], 0, 0, 0, 0, 0, 0.0])
    return base + rng.normal(scale=noise, size=(n, 10))


def test_aggregate_rejects_outlier_frames():
    rng = np.random.default_rng(0)
    frames = rng.normal(scale=0.01, size=(30, 10))
    frames[:3] += 5  # three saccade/blink frames
    assert np.abs(aggregate_frames(frames)).max() < 0.05


def test_aggregate_rejects_a_point_with_too_few_clean_frames():
    assert aggregate_frames(np.zeros((MIN_FRAMES - 1, 10))) is None


def test_full_session_validates_on_unseen_points():
    rng = np.random.default_rng(0)
    s = CalibrationSession(SCREEN)
    assert len(s.targets) == 25
    for target in s.targets:
        assert s.add_point(_frames(target, rng))
    assert s.complete
    _, report = s.fit()
    assert report.n_points == 5 and report.median_px < 40
    assert len(s.X_train) == 20 and len(s.X_val) == 5


def test_noisy_point_is_refused_and_not_counted():
    s = CalibrationSession(SCREEN)
    assert not s.add_point(np.random.default_rng(0).normal(size=(5, 10)))
    assert s.n_done == 0
