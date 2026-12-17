import numpy as np

from gazetrack.calibration import CalibrationSession
from gazetrack.report import build_report

SCREEN = (1920, 1080)


def make_session(path, seed, raw=True, noise=0.01):
    """Fake session: features affine in the target, white noise, a settling transient < 0.7 s."""
    rng = np.random.default_rng(seed)
    s = CalibrationSession(SCREEN)
    for target in s.targets:
        t = target / SCREEN
        base = np.array([0.3 * t[0], 0.5 * t[1], 0.2 * t[0] + 0.1, 0.4 * t[1], 0.1 * t[0], 0.1 * t[1]])
        ts = np.arange(45) / 30
        vec = base + rng.normal(scale=noise, size=(45, 6)) + np.exp(-ts / 0.15)[:, None] * 0.05
        extra = np.tile([0.0, 0, 0, -40, 100, 100, 0.3], (45, 1)) + rng.normal(scale=0.01, size=(45, 7))
        rec = np.c_[ts, vec, extra]
        assert s.add_point(rec[ts > 0.7, 1:7], raw=rec if raw else None)
    s.save_raw(path, posture="free", settle_s=0.7, cam_fps=29.6)


def test_full_report_on_a_session_with_frames(tmp_path):
    p = tmp_path / "calibration-20260101-000000.npz"
    make_session(p, 0)
    md, m = build_report([p])
    for section in ("## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7."):
        assert section in md
    assert m["loo_median_px"] < 150 and m["snr_min"] > 1
    # averaging white noise over 5 frames must reduce the jitter
    assert m["jitter_k5_px"] < m["jitter_k1_px"]
    assert 95 < m["eye_w_right_px"] < 105
    assert "30 images/s" in md


def test_session_without_frames_still_reports_the_model(tmp_path):
    p = tmp_path / "calibration-20260101-000000.npz"
    make_session(p, 0, raw=False)
    md, m = build_report([p])
    assert "## 2." in md and "## 4." not in md and "loo_median_px" in m


def test_transfer_section_compares_with_the_previous_session(tmp_path):
    a, b = tmp_path / "calibration-20260101-000000.npz", tmp_path / "calibration-20260101-000100.npz"
    make_session(a, 0)
    make_session(b, 1)
    md, m = build_report([a, b])
    assert "précédentes" in md and m["transfer_prev_median_px"] < 150
