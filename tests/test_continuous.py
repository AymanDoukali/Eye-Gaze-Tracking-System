from types import SimpleNamespace

import numpy as np

from gazetrack.calibration import (
    LEAD_IN_S,
    ContinuousCalibration,
    PursuitPath,
    glitch_mask,
    space_block_folds,
    time_block_folds,
)

SCREEN = (1920, 1080)
TRUE_LAG = 0.2


def feats_from(gaze_px, rng, noise=0.005, ear=0.3):
    g = np.asarray(gaze_px) / SCREEN
    vec = np.array([0.3 * g[0], 0.5 * g[1], 0.2 * g[0] + 0.1, 0.4 * g[1], 0.1 * g[0], 0.1 * g[1]])
    return SimpleNamespace(vector=vec + rng.normal(scale=noise, size=6),
                           extra=np.array([0, 0, 0, -40, 100, 100, ear]))


def synthetic_session(fps=30, seed=0):
    """The eye follows the dot with a TRUE_LAG delay; blinks and isolated glitches are sprinkled in."""
    rng = np.random.default_rng(seed)
    s = ContinuousCalibration(SCREEN, seed=seed)
    for k, t in enumerate(np.arange(0, s.duration_s, 1 / fps)):
        f = feats_from(s.path.target_at(t - TRUE_LAG), rng, ear=0.1 if k % 97 == 0 else 0.3)
        if k % 53 == 0:
            f.vector = f.vector + 5  # landmark glitch, one frame
        s.add_frame(t, f)
    for target in s.val_targets:
        assert s.add_validation(np.array([feats_from(target, rng).vector for _ in range(25)]))
    return s


def test_path_is_smooth_space_filling_and_starts_at_rest():
    p = PursuitPath.random(SCREEN)
    t = np.arange(0, 60, 1 / 30)
    xy = p.target_at(t)
    assert np.allclose(p.target_at(0.0), p.target_at(LEAD_IN_S))  # waits, then moves
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 30
    assert speed.max() < 600 and speed[: int(LEAD_IN_S * 30)].max() < 1e-6
    cells = {(int(x / 1920 * 6), int(y / 1080 * 4)) for x, y in xy.clip(0, [1919, 1079])}
    assert len(cells) >= 22  # of 24
    assert (xy.min(axis=0) > 0).all() and (xy.max(axis=0) < SCREEN).all()


def test_folds_partition_the_samples_and_purge_the_neighbourhood():
    t = np.arange(0, 60, 1 / 30)
    folds = time_block_folds(t, n_blocks=6, purge_s=1.0)
    assert np.array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(len(t)))
    for tr, te in folds:
        assert abs(t[tr][:, None] - t[te][None, :]).min() > 1.0
    xy = np.random.default_rng(0).uniform(0, SCREEN, (3000, 2))
    folds = space_block_folds(xy, SCREEN, purge_px=100)
    assert np.array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(len(xy)))
    tr, te = folds[4]  # centre cell
    d = np.linalg.norm(xy[tr][:, None] - xy[te][None, :], axis=2).min(axis=1)
    assert d.min() > 100 - 1e-6  # purge is measured to the cell, so to every point inside it too


def test_glitch_mask_drops_isolated_spikes_but_keeps_slow_movement():
    t = np.linspace(0, 10, 300)[:, None]
    F = np.hstack([np.sin(t), np.cos(t)]) * 0.1 + np.random.default_rng(0).normal(scale=0.002, size=(300, 2))
    F[100] += 1.0
    keep = glitch_mask(F)
    assert not keep[100] and keep.mean() > 0.97


def test_pursuit_calibration_recovers_the_eye_delay_and_validates_on_fixations():
    s = synthetic_session()
    model, report, info = s.fit()
    assert abs(info["lag_s"] - TRUE_LAG) <= 0.05
    assert info["lag_curve"][info["lag_s"]] < info["lag_curve"][0.0] / 2  # ignoring the lag is much worse
    assert report.median_px < 40 and model.cv_error_px < 60
    assert info["n_frames"] < len(s.records)  # blinks, glitches and the lead-in were dropped


def test_report_on_a_continuous_session(tmp_path):
    from gazetrack.report import build_report

    path = tmp_path / "calibration-20260101-000000.npz"
    synthetic_session().save_raw(path, posture="free", cam_fps=30.0)
    md, m = build_report([str(path)])
    assert abs(m["lag_ms"] - TRUE_LAG * 1000) <= 50
    assert m["val_median_px"] < 60 and m["block_time_median_px"] < 100 and m["coverage_cells_6x4"] >= 20
    assert "## 6. Couverture" in md and "## 8. Postures" in md
    assert 0 <= m["head_from_iris_r2"] <= 1 and m["posture_unseen_x_median_px"] > 0
    synthetic_session(seed=1).save_raw(tmp_path / "calibration-20260101-000001.npz", posture="free", cam_fps=30.0)
    md, m = build_report([str(path), str(tmp_path / "calibration-20260101-000001.npz")])
    assert "Regroupée" in md and m["pooled_median_px"] > 0


def test_config_is_read_from_yaml():
    from gazetrack import config

    assert config.CONFIG_PATH.name == "config.yaml" and config.GRID == (5, 4) and len(config.LAGS_S) == 10
    assert config.EYE_CORNERS["right"] == (33, 133) and config.DATA_DIR.name == "data"
