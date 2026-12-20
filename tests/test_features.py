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


def _frame(iris_shift=(0.0, 0.0)):
    """One synthetic frame: both eyes 30 px wide, lids at +-6 px, iris ring 10 px wide, iris moved by `iris_shift` px."""
    from gazetrack.config import EYE_CORNERS, EYE_EAR, IRIS_CENTER, IRIS_RING

    pts = np.zeros((1, 478, 2))
    for k, (cx, cy) in {"right": (100.0, 100.0), "left": (200.0, 100.0)}.items():
        a, b = EYE_CORNERS[k]
        pts[0, a], pts[0, b] = (cx - 15, cy), (cx + 15, cy)
        e = EYE_EAR[k]
        pts[0, [e[1], e[2]]] = [(cx - 5, cy - 6), (cx + 5, cy - 6)]
        pts[0, [e[4], e[5]]] = [(cx + 5, cy + 6), (cx - 5, cy + 6)]
        pts[0, IRIS_CENTER[k]] = (cx + iris_shift[0], cy + iris_shift[1])
        for i, (dx, dy) in zip(IRIS_RING[k], [(-5, 0), (5, 0), (0, -5), (0, 5)], strict=True):
            pts[0, i] = (cx + iris_shift[0] + dx, cy + iris_shift[1] + dy)
    return pts


def _yaw_pose(th):
    pose = np.eye(4)[None].copy()
    pose[0, :3, :3] = [[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]
    return pose


def test_axis_features_centred_iris_looking_straight():
    from gazetrack.features import axis_features

    f = axis_features(_frame(), np.eye(4)[None], np.array([0.4]))
    assert np.allclose([f["tan_gaze_x"], f["tan_gaze_y"]], 0)
    assert np.allclose(f["iris_to_upper"], 6 / 30) and np.allclose(f["iris_to_lower"], 6 / 30)
    assert np.allclose(f["ear_R"], f["ear_L"]) and np.allclose(f["ear_R"], 0.4)  # 2 * 12 / (2 * 30)
    assert np.allclose(f["ear"], 0.4)


def test_axis_features_head_yaw_and_eye_angle_add_up():
    from gazetrack.features import R_GLOBE_MM, R_IRIS_MM, axis_features

    th = np.deg2rad(15)
    f = axis_features(_frame(), _yaw_pose(th), np.array([0.4]))
    assert np.allclose(f["tan_gaze_x"], np.tan(th))  # centred iris: only the head turns
    f = axis_features(_frame((5.0, 2.0)), np.eye(4)[None], np.array([0.4]))  # 5 px = half an iris diameter; image down = +
    assert np.allclose(f["tan_gaze_x"], np.tan(np.arcsin(0.5 * R_IRIS_MM / R_GLOBE_MM)))
    assert f["tan_gaze_y"] < 0 < f["iris_to_upper"] - f["iris_to_lower"]  # iris moved down: closer to the lower lid, gaze below the head axis


def test_axis_features_rows_are_independent():
    from gazetrack.features import axis_features

    both = axis_features(np.concatenate([_frame(), _frame((3.0, 1.0))]), np.concatenate([np.eye(4)[None], _yaw_pose(0.2)]), np.array([0.4, 0.3]))
    one = axis_features(_frame((3.0, 1.0)), _yaw_pose(0.2), np.array([0.3]))
    assert all(np.allclose(both[k][1], one[k][0]) for k in one)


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


def test_face_crop_is_centred_square_and_pads_outside_the_image():
    from gazetrack.dl import face_crop

    frame = np.full((100, 200, 3), 255, np.uint8)
    pts = np.array([[170.0, 50.0], [210.0, 90.0]])  # face box across the right edge: its right quarter is outside
    crop = face_crop(frame, pts, size=64, margin=1.0)
    assert crop.shape == (64, 64, 3) and crop[32, 8].min() == 255 and crop[32, 60].max() == 0  # image inside, black padding outside
