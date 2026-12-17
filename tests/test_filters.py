import numpy as np

from gazetrack.filters import OneEuroFilter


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
