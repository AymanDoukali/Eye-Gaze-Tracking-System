import io

import joblib
import numpy as np
import pytest

from gazetrack.axis_model import CONFIGS, PerAxisModel
from gazetrack.bench import Dataset, concat_datasets
from gazetrack.features import FEATURE_NAMES, axis_features, extract_features
from gazetrack.landmarks import Face
from test_features import _frame

SCREEN = np.array([1000.0, 600.0])


def _session(n=240, seed=0):
    """Synthetic session: the iris shift decides where the user looks (linearly), 24 groups of 10 frames."""
    rng = np.random.default_rng(seed)
    shifts = rng.uniform(-4, 4, (n, 2))
    pts = np.concatenate([_frame(s) for s in shifts])
    pose = np.tile(np.eye(4), (n, 1, 1))
    F = np.array([extract_features(p, pose[0]).vector for p in pts])
    ear = np.array([extract_features(p, pose[0]).ear for p in pts])
    feat = {k: F[:, j] for j, k in enumerate(FEATURE_NAMES)} | axis_features(pts, pose, ear)
    y = SCREEN / 2 + shifts * np.array([100.0, 60.0])
    group = np.repeat(np.arange(n // 10), 10)
    ds = Dataset(feat, y, np.arange(n) * 0.03 + group * 2.0, group, np.full(n, "fixation"), SCREEN)
    return ds, pts, pose, y


@pytest.mark.parametrize("cx, cy", [("ridge", "ridge"), ("ridge6", "boost"), ("mlp6", "ridge")])
def test_per_axis_model_predicts_a_live_frame_like_its_training_rows(cx, cy):
    ds, pts, pose, y = _session()
    model = PerAxisModel(SCREEN, cx, cy).fit_dataset(ds)
    feats = extract_features(pts[7], pose[7])
    feats.raw = Face(pts[7], pose[7])
    pred = model.predict_frame(feats)[0]
    assert np.abs(pred - y[7]).max() < 25
    assert model.ellipse() is not None and model.ear_coef is not None and model.cv_error_px < 60
    assert model.noise_px.shape == (2,) and (model.noise_px < 60).all()  # measured on the fixations, per axis


def test_each_axis_uses_its_own_variables():
    ds, *_ = _session()
    model = PerAxisModel(SCREEN, "ridge", "ridge6").fit_dataset(ds)
    assert model.models[0].named_steps["ridge"].coef_.size == len(CONFIGS["ridge"].names(0))
    assert model.models[1].named_steps["ridge"].coef_.size == len(FEATURE_NAMES)


def test_unistudent_config_takes_its_two_variables_from_the_live_frame(monkeypatch):
    from gazetrack import dl

    ds, pts, pose, y = _session()
    ds.feat.update(su_pitch=(y[:, 1] - 300) / 1000, su_yaw=np.zeros(len(y)))  # a student that "knows" y
    model = PerAxisModel(SCREEN, "ridge", "unistudent").fit_dataset(ds)
    assert model.models[1].named_steps["ridge"].coef_.size == len(CONFIGS["unistudent"].names(1))
    seen = []
    monkeypatch.setattr(dl, "load_unistudent", lambda: "net")
    monkeypatch.setattr(dl, "unistudent_gaze", lambda net, frame, points, pose_, f_px=None: (seen.append((net, frame)), 0.0, 0.0, (y[7, 1] - 300) / 1000, 0.0)[1:])
    feats = extract_features(pts[7], pose[7])
    feats.raw = Face(pts[7], pose[7])
    pred = model.predict_frame(feats, "FRAME")[0]
    assert seen == [("net", "FRAME")] and abs(pred[1] - y[7, 1]) < 5


def test_history_sessions_are_added_to_the_training_rows(monkeypatch):
    from gazetrack import axis_model

    sets = {"old": _session(seed=1)[0], "last": _session(seed=2)[0]}
    monkeypatch.setattr(axis_model, "load_dataset", lambda p: sets[p])
    alone = PerAxisModel.from_session("last", "ridge", "ridge")
    pooled = PerAxisModel.from_session("last", "ridge", "ridge", history=["old"])
    assert alone.cv_error_px < 60 and pooled.cv_error_px < 60
    assert not np.allclose(alone.models[0].named_steps["ridge"].coef_, pooled.models[0].named_steps["ridge"].coef_)


def test_a_network_config_leaves_out_history_sessions_whose_video_cannot_be_read(monkeypatch):
    from gazetrack import axis_model

    sets = {"old": _session(seed=1)[0], "last": _session(seed=2)[0]}
    for d in sets.values():
        d.feat.update(su_pitch=d.feat["ear"] * 0, su_yaw=d.feat["ear"] * 0)
    monkeypatch.setattr(axis_model, "load_dataset", lambda p: sets[p])
    monkeypatch.setattr(axis_model, "attach_unistudent", lambda ds, p: None)
    monkeypatch.setattr(axis_model, "_video_aligned", lambda p: p != "old")
    model = PerAxisModel.from_session("last", "ridge", "unistudent", history=["old"])
    assert model.skipped == ["old"]
    assert PerAxisModel.from_session("last", "ridge", "ridge", history=["old"]).skipped == []  # no network: the video is not needed


def test_a_label_corrects_its_own_area_only_and_can_be_undone():
    ds, *_ = _session()
    model = PerAxisModel(SCREEN).fit_dataset(ds)
    here, far = np.array([[200.0, 150.0]]), np.array([[950.0, 560.0]])
    before = model.corrected(np.vstack([here, far]))
    assert model.add_label(here[0], before[0] + [80, 0])
    after = model.corrected(np.vstack([here, far]))
    assert after[0, 0] - before[0, 0] == pytest.approx(40, abs=1)  # one label: half of its error
    assert np.abs(after[1] - before[1]).max() < 1
    assert model.recent_errors() == pytest.approx((80, 80))  # measured before it was learned
    model.undo_label()
    assert np.allclose(model.corrected(np.vstack([here, far])), before) and model.recent_errors() is None


def test_a_label_far_from_the_estimate_is_refused():
    model = PerAxisModel(SCREEN).fit_dataset(_session()[0])
    assert not model.add_label([200.0, 150.0], [900.0, 500.0]) and not model.labels


def test_the_live_map_is_dropped_when_the_base_model_does_better():
    model = PerAxisModel(SCREEN).fit_dataset(_session()[0])
    spot = np.array([500.0, 300.0])
    truth = model.corrected(spot, live=False)[0]
    for i in range(12):  # contradictory labels: what one teaches is wrong for the next
        assert model.live_ok
        model.add_label(spot, truth + [150 if i % 2 else -150, 0])
    assert not model.live_ok


def test_a_model_saved_with_its_labels_predicts_the_same_once_loaded():
    ds, pts, pose, _ = _session()
    model = PerAxisModel(SCREEN, "ridge", "boost").fit_dataset(ds)
    model.add_label([200.0, 150.0], [260.0, 150.0])
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    feats = extract_features(pts[7], pose[7])
    feats.raw = Face(pts[7], pose[7])
    assert np.array_equal(joblib.load(buffer).predict_frame(feats), model.predict_frame(feats))


def test_the_calibration_map_ignores_the_history_rows():
    old, last = _session(seed=1)[0], _session(seed=2)[0]
    old.y = old.y + 200  # another day, another shift
    model = PerAxisModel(SCREEN).fit_dataset(concat_datasets([old, last]), n_last=len(last.t))
    assert len(model.seen) == len(np.unique(last.group))


def test_a_live_measurement_replaces_the_older_ones_of_its_area():
    model = PerAxisModel(SCREEN).fit_dataset(_session()[0])
    x, y, _ = model.seen[0]
    assert model.add_label(model.corrected(np.array([x, y]))[0], (x, y))
    points = model.weak_points()
    near = np.hypot(*((points[:, :2] - (x, y)) / np.array(SCREEN)).T) <= 0.15
    assert near.sum() == 1 and points[near][0, 2] == model.labels[0][3]
    assert len(points) < len(model.seen) + 1


def test_clicks_piled_on_one_spot_do_not_push_the_other_areas_out():
    model = PerAxisModel(SCREEN).fit_dataset(_session()[0])
    near, far = model.corrected(np.array([200.0, 200.0]))[0], np.array([900.0, 500.0])
    assert model.add_label(far, model.corrected(far)[0] + [120, 0])
    before = model.corrected(far)[0]
    for _ in range(30):
        assert model.add_label([200.0, 200.0], near)
    assert np.allclose(model.corrected(far)[0], before, atol=2)  # 24 latest alone would have forgotten it
    assert len(model._live_set()) == 4
