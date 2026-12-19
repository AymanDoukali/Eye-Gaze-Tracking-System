from types import SimpleNamespace

import numpy as np

from gazetrack.session import SessionRecorder, is_schema3, labelled_frames, load_session3

SCREEN = (1920, 1080)


def _feats(rng, ear=0.3):
    face = SimpleNamespace(points=rng.normal(size=(478, 3)), pose=np.eye(4), blendshapes=None)
    return SimpleNamespace(raw=face, vector=rng.normal(scale=0.01, size=6), extra=np.r_[np.zeros(6), ear])


def _recorded(tmp_path):
    rng = np.random.default_rng(0)
    rec = SessionRecorder(tmp_path / "calibration-x.npz", SCREEN, {"user": "test"})
    for i in range(180):  # 6 s at 30 fps; no face between 4.5 s and 4.6 s
        t = i / 30
        rec.add_frame(t, i, None if 4.5 <= t < 4.6 else _feats(rng))
    rec.add_stim(0.0, 1, 0, 500, 300)
    rec.add_stim(3.0, 3, 2, 500, 300)
    rec.add_stim(6.0, 3, 2, 1500, 300)  # the dot sweeps 3 s -> 6 s
    rec.add_trial(id=0, step=1, kind="fixation", split="train", tx=500, ty=300, t_win0=1, t_win1=2, status="ok")
    rec.add_trial(id=1, step=1, kind="fixation", split="val", tx=900, ty=900, t_win0=2.2, t_win1=2.9, status="failed")
    rec.add_trial(id=2, step=3, kind="pursuit", split="train", t_win0=3.0, t_win1=5.9, status="ok")
    rec.add_event(0.0, "start")
    rec.save("complet")
    return tmp_path / "calibration-x.npz"


def test_round_trip_and_labels(tmp_path):
    path = _recorded(tmp_path)
    assert is_schema3(path)
    s = load_session3(path)
    assert s["meta"]["user"] == "test" and s["meta"]["status"] == "complet" and s["frm_points"].shape == (180, 478, 3)
    assert s["name"] == "x" and list(s["S"]) == list(SCREEN)
    lf = labelled_frames(s, lag_s=0.12)
    fix = lf["trial"] == 0
    assert (lf["Y"][fix] == [500, 300]).all() and lf["usable"][fix].mean() > 0.9
    assert not lf["usable"][lf["trial"] == 1].any()  # failed trial: kept in the file, never used
    i = np.flatnonzero(lf["kind"] == "pursuit")[10]  # label = where the dot was 0.12 s earlier
    assert abs(lf["Y"][i, 0] - (500 + 1000 * (lf["t"][i] - 0.12 - 3.0) / 3)) < 1e-6
    assert not lf["usable"][(lf["t"] >= 4.5) & (lf["t"] < 4.6)].any()  # no face


def test_incomplete_status_is_saved_and_readable(tmp_path):
    rec = SessionRecorder(tmp_path / "calibration-y.npz", SCREEN)
    rec.save()  # nothing recorded yet, as after an immediate Escape
    s = load_session3(tmp_path / "calibration-y.npz")
    assert s["meta"]["status"] == "incomplet" and len(s["frm_t"]) == 0
    assert labelled_frames(s)["usable"].shape == (0,)


def test_history_mixes_schema3_with_nothing_else_in_the_folder(tmp_path):
    from gazetrack.history import load_history

    _recorded(tmp_path)
    X, Y = load_history(SCREEN, tmp_path)
    assert X.shape[1] == 6 and len(X) == len(Y) > 50
    assert load_history((1280, 720), tmp_path) is None  # another screen: not mixed in


def test_sweep_kinds_are_labelled_with_the_lag_and_names_are_not_truncated(tmp_path):
    rng = np.random.default_rng(1)
    rec = SessionRecorder(tmp_path / "calibration-k.npz", SCREEN)
    for i in range(120):
        rec.add_frame(i / 30, i, _feats(rng))
    rec.add_stim(0.0, 4, 0, 0, 100)
    rec.add_stim(4.0, 4, 0, 1200, 100)
    rec.add_trial(id=0, step=4, kind="head_pointing", split="train", t_win0=0.5, t_win1=3.5, status="ok")
    rec.add_trial(id=1, step=4, kind="validation", split="val_free", tx=900, ty=900, t_win0=3.6, t_win1=3.9, status="ok")
    rec.save("complet")
    lf = labelled_frames(load_session3(tmp_path / "calibration-k.npz"), lag_s=0.5)
    i = np.flatnonzero(lf["trial"] == 0)[10]
    assert lf["kind"][i] == "head_pointing" and abs(lf["Y"][i, 0] - 1200 * (lf["t"][i] - 0.5) / 4) < 1e-6
    assert set(lf["split"][lf["trial"] == 1]) == {"val_free"}
