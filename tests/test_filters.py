import numpy as np

from gazetrack.filters import ChangepointFilter, OneEuroFilter


def test_first_sample_passes_through():
    assert np.allclose(OneEuroFilter()([3.0, 4.0], 0.0), [3.0, 4.0])


def test_reduces_jitter_at_rest():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    raw = 500 + rng.normal(scale=10, size=300)
    out = np.array([f([x], i / 30)[0] for i, x in enumerate(raw)])
    assert out[30:].std() < raw[30:].std() / 2


def test_follows_a_step():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    for i in range(30):
        f([0.0], i / 30)
    for i in range(30, 90):
        y = f([1000.0], i / 30)[0]
    assert y > 950


def _run(signal, noise=20.0, seed=0):
    """Changepoint filter at 15 frames/s on `signal` (n, 2) plus gaussian frame noise."""
    f = ChangepointFilter((noise, noise))
    rng = np.random.default_rng(seed)
    return np.array([f(p + rng.normal(scale=noise, size=2), i / 15) for i, p in enumerate(signal)])


def _step(size, n=40):
    return np.r_[np.zeros((n, 2)), np.tile([size, 0.0], (n, 1))] + 500


def test_changepoint_is_steady_at_rest():
    out = _run(np.full((600, 2), 500.0))[30:]
    assert out.std(0).max() < 20 / 3


def test_changepoint_follows_a_big_move_in_2_frames():
    out = np.array([_run(_step(300.0), seed=k)[:, 0] for k in range(20)])
    assert np.median(out[:, 41]) > 750


def test_changepoint_follows_a_small_move_in_6_frames():
    out = np.array([_run(_step(60.0), seed=k)[:, 0] for k in range(50)])
    assert np.median(out[:, 45]) > 545


def test_changepoint_ignores_one_glitch():
    signal = np.full((60, 2), 500.0)
    signal[40] = 900
    assert np.abs(_run(signal)[40:] - 500).max() < 30


def test_changepoint_forgets_after_a_gap():
    f = ChangepointFilter((20.0, 20.0))
    for i in range(30):
        f([500.0, 500.0], i / 15)
    assert np.allclose(f([530.0, 500.0], 5.0), [530.0, 500.0])
