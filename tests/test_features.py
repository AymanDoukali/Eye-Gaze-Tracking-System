import numpy as np

from gazetrack.features import eye_aspect_ratio, head_pose_features, iris_position

L, R = np.array([0.0, 0.0]), np.array([30.0, 0.0])


def test_iris_centered_is_zero():
    assert iris_position(L, R, np.array([15.0, 0.0])) == (0.0, 0.0)


def test_iris_right_and_down_are_positive():
    u, v = iris_position(L, R, np.array([21.0, 3.0]))
    assert np.isclose(u, 0.2) and np.isclose(v, 0.1)


def test_iris_invariant_to_scale_translation_and_roll():
    base = iris_position(L, R, np.array([21.0, 3.0]))
    th = np.deg2rad(25)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    def f(p):
        return 2.5 * rot @ p + np.array([100.0, -40.0])

    assert np.allclose(iris_position(f(L), f(R), f(np.array([21.0, 3.0]))), base)


def test_ear_open_vs_closed():
    open_eye = np.array([[0, 0], [10, -6], [20, -6], [30, 0], [20, 6], [10, 6]], float)
    closed = open_eye * [1, 0.05]
    assert eye_aspect_ratio(open_eye) > 0.3
    assert eye_aspect_ratio(closed) < 0.18


def test_head_pose_identity_has_zero_angles():
    assert np.allclose(head_pose_features(np.eye(4)), [0, 0])


def test_head_turn_changes_forward_axis():
    th = np.deg2rad(20)  # yaw: rotation around the vertical axis
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]
    assert np.allclose(head_pose_features(pose), [np.sin(th), 0])


def test_relative_blink_threshold_follows_gaze_down():
    from gazetrack.features import BlinkDetector, blink_flags

    t = np.arange(0, 12, 1 / 15)
    ear = np.where(t < 6, 0.30, 0.22)  # looking down: lids lower, nothing is closed
    ear[40], ear[41] = 0.05, 0.08       # real blink at the top
    ear[130], ear[131] = 0.04, 0.07     # real blink while looking down
    flags = blink_flags(t, ear)
    assert set(np.flatnonzero(flags)) == {40, 41, 130, 131}
    d = BlinkDetector()
    assert d(0.0, 0.10)  # no history yet: fixed fallback threshold


def _dip(t, ear, t0, depth=0.05, dur=0.2):
    ear[(t >= t0) & (t < t0 + dur)] = depth


def test_blink_mask_ignores_a_step_down_and_finds_blinks_at_any_level():
    from gazetrack.features import blink_mask

    for fps in (15, 30):
        t = np.arange(0, 12, 1 / fps)
        ear = np.where(t < 6, 0.30, 0.18)  # looking down: ratio 0.6, the value that fooled the causal rule
        _dip(t, ear, 2.0)                    # blink at the top
        _dip(t, ear, 6.1)                    # blink right after the step (the old reference was still "high")
        _dip(t, ear, 9.0, depth=0.02)        # blink at the bottom
        m = blink_mask(t, ear)
        events = np.flatnonzero(np.diff(m.astype(int)) == 1)
        assert len(events) == 3, fps
        assert not m[(t > 4) & (t < 5.7)].any() and not m[(t > 7) & (t < 8.5)].any()  # no false positive on the step
        for t0 in (2.0, 6.1, 9.0):  # masked from 150 ms before the lid starts closing to 200 ms after it reopens
            assert m[(t >= t0 - 0.12) & (t < t0 + 0.3)].all() and not m[(t < t0 - 0.2) & (t > t0 - 0.5)].any()


def test_blink_mask_masks_long_closures_and_ignores_missing_face():
    from gazetrack.features import blink_mask

    t = np.arange(0, 8, 1 / 30)
    ear = np.full(len(t), 0.28)
    _dip(t, ear, 3.0, dur=1.0)
    ear[(t > 6) & (t < 6.5)] = np.nan  # no face: neither a blink nor a reason to mask the neighbours
    m = blink_mask(t, ear)
    assert m[(t > 3.0) & (t < 4.0)].all() and not m[t < 2.7].any() and not m[t > 4.4].any()
