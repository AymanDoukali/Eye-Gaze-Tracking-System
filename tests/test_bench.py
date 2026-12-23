import numpy as np
import pandas as pd

from gazetrack.bench import (
    Dataset,
    Result,
    Tuned,
    Weighted,
    adopt,
    concat_datasets,
    evaluate,
    group_weights,
    joint,
    leave_one_kind_out,
    paired_delta,
    repeated_group_cv,
    ridge,
    veto,
)


def _dataset(seed=0, n_groups=20, per=30):
    """y = 400 * signal + noise; `lure` is pure noise. Groups are 3 s apart in time, 5 protocols."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n_groups), per)
    t = group * 3.0 + np.tile(np.arange(per) / 30, n_groups)
    signal = np.repeat(rng.uniform(-1, 1, n_groups), per) + 0.02 * rng.standard_normal(len(t))
    y = np.c_[500 + 400 * signal, np.full(len(t), 500.0)]
    kinds = np.array(["fixation", "head", "head_pointing", "free_gaze", "pursuit"])[group % 5]
    return Dataset({"signal": signal, "lure": rng.standard_normal(len(t))}, y, t, group, kinds, np.array([1000.0, 1000.0]))


def test_informative_variable_beats_a_lure_in_both_schemes():
    ds, mk = _dataset(), lambda g, t: ridge(1.0)
    for scheme in (repeated_group_cv, leave_one_kind_out):
        good, bad = scheme(mk, ds, ["signal"], 0), scheme(mk, ds, ["lure"], 0)
        assert good.essai < 20 < bad.essai
        assert set(good.group.index) == set(range(20))  # every group is tested


def test_groups_are_held_out_whole_and_kind_scheme_reports_each_protocol():
    ds = _dataset()
    r = leave_one_kind_out(lambda g, t: ridge(1.0), ds, ["signal"], 0)
    assert set(r.kind_frames.index) == {"fixation", "head", "head_pointing", "free_gaze", "pursuit"}
    assert (r.kind_of == pd.Series(ds.kind).groupby(ds.group).first().loc[r.group.index]).all()


def test_extra_session_only_feeds_training_and_none_changes_nothing():
    ds, mk = _dataset(), lambda g, t: ridge(1.0)
    other = _dataset(seed=1)
    for scheme in (repeated_group_cv, leave_one_kind_out):
        base = scheme(mk, ds, ["signal"], 0)
        assert scheme(mk, ds, ["signal"], 0, extra=None).group.equals(base.group)
        r = scheme(mk, ds, ["signal"], 0, extra=other)
        assert set(r.group.index) == set(base.group.index)  # the extra groups are never scored
    # a poisoned extra session (wrong labels) must hurt: proves its rows really reach the training side
    bad = _dataset(seed=2); bad.y[:, 0] = 1000 - bad.y[:, 0]
    assert repeated_group_cv(mk, ds, ["signal"], 0, extra=bad).essai > repeated_group_cv(mk, ds, ["signal"], 0).essai + 10
    both = concat_datasets([ds, other])
    assert len(both.t) == 2 * len(ds.t) and len(set(both.group)) == 40 and len(set(both.t)) == len(both.t)


def test_tuned_takes_the_simplest_configuration_within_one_standard_error():
    ds = _dataset()
    X, y = ds.X(["signal"]), ds.y[:, 0] / 1000
    grid = {"alpha": [1000.0, 10.0, 0.01]}  # simplest (strongest penalty) first
    free = Tuned(ridge, grid, ds.group, ds.t, one_se=False).fit(X, y)
    se = Tuned(ridge, grid, ds.group, ds.t, one_se=True).fit(X, y)
    assert se.best_ <= free.best_ and np.isfinite(se.predict(X)).all()


def test_paired_delta_sign_and_veto_and_adopt():
    idx = pd.Index(range(30))
    kinds = pd.Series(["fixation", "head", "pursuit"] * 10, index=idx)
    a = Result(pd.Series(100.0, index=idx), kinds, pd.Series({"fixation": 100.0, "head": 100.0, "pursuit": 100.0}))
    better = Result(pd.Series(80.0, index=idx), kinds, pd.Series({"fixation": 80.0, "head": 80.0, "pursuit": 80.0}))
    extrapolates = Result(pd.Series(80.0, index=idx), kinds, pd.Series({"fixation": 80.0, "head": 400.0, "pursuit": 80.0}))
    assert paired_delta(a, better)[0] == -20 and paired_delta(a, better)[2] < 0
    assert veto(a, better) == [] and veto(a, extrapolates) == ["head"]
    assert adopt(a, better, a, better)["adopt"] and not adopt(a, extrapolates, a, extrapolates)["adopt"]
    assert not adopt(a, a, a, a)["adopt"]  # no gain: the interval contains 0


def test_joint_estimator_is_fitted_on_both_axes_and_scored_on_one():
    from sklearn.linear_model import Ridge

    ds = _dataset()
    ds.y[:, 1] = 1000 - ds.y[:, 0]  # y is a function of the same signal
    a, b = evaluate("test/joint", lambda g, t: joint(Ridge(alpha=1e-6)), ds, ["signal"], 1, seeds=range(1), log=False)
    assert a.essai < 20 and b.kind_frames.max() < 40


def test_group_weights_make_each_group_or_protocol_count_once():
    g = np.array([0, 0, 0, 0, 1, 1, 2])
    w = group_weights(g)
    assert np.allclose([w[g == i].sum() for i in range(3)], 1)
    assert np.allclose(group_weights(g, power=0), 1)
    w = group_weights(g, {0: "a", 1: "a", 2: "b"}, by_kind=True)
    assert np.isclose(w[:6].sum(), 1) and np.isclose(w[6:].sum(), 1)


def test_weighted_ridge_follows_the_heavy_rows():
    X = np.r_[np.zeros((50, 1)), np.ones((1, 1))]
    y = np.r_[np.zeros(50), [10.0]]
    light = Weighted(ridge(1e-6), np.ones(51)).fit(X, y).predict([[1.0]])[0]
    heavy = Weighted(ridge(1e-6), np.r_[np.ones(50), [1000.0]]).fit(X, y).predict([[1.0]])[0]
    assert abs(heavy - 10) < abs(light - 10)


def test_weights_are_rescaled_so_the_penalty_keeps_its_meaning():
    X = np.random.default_rng(0).standard_normal((40, 2))
    y = X @ [1.0, -2.0]
    a = Weighted(ridge(1.0), np.ones(40)).fit(X, y).predict(X)
    b = Weighted(ridge(1.0), np.full(40, 0.001)).fit(X, y).predict(X)
    assert np.allclose(a, b)


def test_masks_keep_rows_out_of_training_but_the_test_rows_stay_the_same():
    ds = _dataset()
    keep = ds.kind != "head"
    test = np.ones(len(keep), bool)
    full = repeated_group_cv(lambda g, t: ridge(1.0), ds, ["signal"], 0, seeds=range(1))
    cut = repeated_group_cv(lambda g, t: ridge(1.0), ds, ["signal"], 0, seeds=range(1), train_mask=keep, test_mask=test)
    assert set(cut.group.index) == set(full.group.index)  # head groups are still scored, only never learned from
    only = repeated_group_cv(lambda g, t: ridge(1.0), ds, ["signal"], 0, seeds=range(1), test_mask=(ds.kind == "head"))
    assert set(only.kind_of) == {"head"}


def test_cached_computes_once(tmp_path, monkeypatch):
    from gazetrack import bench

    monkeypatch.setattr(bench, "DATA_DIR", tmp_path)
    calls = []
    assert bench.cached("a b/c", lambda: calls.append(1) or 41) == 41
    assert bench.cached("a b/c", lambda: calls.append(1) or 99) == 41 and len(calls) == 1


def test_residual_of_keeps_the_linear_extrapolation_and_learns_the_bend():
    from sklearn.kernel_ridge import KernelRidge

    from gazetrack.regressors import ResidualOf, Subsampled

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (400, 1))
    y = 3 * X[:, 0] + 0.5 * np.sin(4 * X[:, 0])
    m = ResidualOf(Subsampled(KernelRidge(kernel="rbf", gamma=2.0, alpha=0.01), max_points=200)).fit(X, y)
    assert np.abs(m.predict(X) - y).mean() < 0.05  # the sine is learned
    far = m.predict([[8.0]])[0]
    assert abs(far - 3 * 8.0) < 2.0  # far outside the range the corrector falls back to the ridge line


def test_mlp_ensemble_is_deterministic_and_fits_a_curve():
    from gazetrack.regressors import MLPEnsemble

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 1))
    y = np.sin(3 * X[:, 0])
    a, b = MLPEnsemble((8,), alpha=0.01).fit(X, y), MLPEnsemble((8,), alpha=0.01).fit(X, y)
    assert np.allclose(a.predict(X), b.predict(X)) and np.abs(a.predict(X) - y).mean() < 0.1


def test_holdout_prediction_is_one_row_per_trial_and_read_once(tmp_path, monkeypatch):
    from gazetrack import bench

    monkeypatch.setattr(bench, "DATA_DIR", tmp_path)
    tr, rng = _dataset(), np.random.default_rng(1)
    sig = rng.uniform(-1, 1, 3)
    hold = Dataset({"signal": np.repeat(sig, 10), "lure": rng.standard_normal(30)}, np.c_[np.repeat(500 + 400 * sig, 10), np.full(30, 500.0)],
                   np.arange(30.0), np.repeat([100, 101, 102], 10), np.array(["val"] * 20 + ["drift"] * 10), np.array([1000.0, 1000.0]))
    make = (lambda g, t: ridge(1.0),) * 2
    r = bench.read_holdout("t", make, tr, hold, (["signal"], ["signal"]))
    assert list(r.index) == [100, 101, 102] and list(r.split) == ["val", "val", "drift"]
    assert np.abs(r.px - r.tx).max() < 20 and np.abs(r.py - r.ty).max() < 20
    bench.read_holdout("t", make, tr, hold, (["signal"], ["signal"]))
    assert (tmp_path / "cache-training" / "holdout_reads.log").read_text().count("\n") == 1  # second call did not read again


def test_attach_l2cs_joins_on_frame_time_and_pca_is_label_free(tmp_path, monkeypatch):
    from gazetrack import bench

    monkeypatch.setattr(bench, "DATA_DIR", tmp_path)
    (tmp_path / "cache-training").mkdir()
    rng = np.random.default_rng(0)
    frm_t = np.arange(10.0) / 30
    np.savez(tmp_path / "calibration-s1.npz", frm_t=frm_t)
    rows = np.array([1, 3, 4, 8])
    np.savez(tmp_path / "cache-training" / "l2cs-s1.npz", rows=rows, pitch=np.array([0, 10, 20, 30.0]), yaw=np.array([5, 5, 5, 5.0]),
             feat=rng.standard_normal((4, 12)).astype(np.float16))
    ds = Dataset({}, np.zeros((3, 2)), frm_t[[3, 4, 8]], np.zeros(3, int), np.array(["fixation"] * 3), np.array([1.0, 1.0]))
    pca = bench.attach_l2cs(ds, tmp_path / "calibration-s1.npz", k=2)
    assert np.allclose(np.rad2deg(ds.feat["l2cs_pitch"]), [10, 20, 30]) and "l2cs_pc01" in ds.feat
    hold = Dataset({}, np.zeros((1, 2)), frm_t[[1]], np.zeros(1, int), np.array(["val"]), np.array([1.0, 1.0]))
    bench.attach_l2cs(hold, tmp_path / "calibration-s1.npz", pca=pca)  # projected with the training PCA, not refitted
    assert np.isclose(np.rad2deg(hold.feat["l2cs_pitch"][0]), 0)


def test_attach_student_joins_on_frame_time(tmp_path, monkeypatch):
    from gazetrack import bench, dl

    frm_t = np.arange(10.0) / 30
    np.savez(tmp_path / "calibration-s1.npz", frm_t=frm_t)
    monkeypatch.setattr(dl, "student_angles", lambda path: (np.array([1, 3, 4, 8]), np.array([0, 10, 20, 30.0]), np.array([5, 6, 7, 8.0])))
    ds = Dataset({}, np.zeros((3, 2)), frm_t[[3, 4, 8]], np.zeros(3, int), np.array(["fixation"] * 3), np.array([1.0, 1.0]))
    bench.attach_student(ds, tmp_path / "calibration-s1.npz")
    assert np.allclose(np.rad2deg(ds.feat["student_pitch"]), [10, 20, 30]) and np.allclose(np.rad2deg(ds.feat["student_yaw"]), [6, 7, 8])


def test_attach_unigaze_joins_on_frame_time_and_keeps_the_three_angle_sets_apart(tmp_path, monkeypatch):
    from gazetrack import bench

    monkeypatch.setattr(bench, "DATA_DIR", tmp_path)
    (tmp_path / "cache-training").mkdir()
    frm_t = np.arange(10.0) / 30
    np.savez(tmp_path / "calibration-s1.npz", frm_t=frm_t)
    a = lambda *v: np.array(v, np.float32)
    np.savez(tmp_path / "cache-training" / "unigaze-s1.npz", rows=np.array([1, 3, 4, 8]), pitch=a(0, .1, .2, .3), yaw=a(1, 1, 1, 1),
             norm_pitch=a(5, 6, 7, 8), norm_yaw=a(0, 0, 0, 0), raw_pitch=a(-1, -2, -3, -4), raw_yaw=a(9, 9, 9, 9))
    ds = Dataset({}, np.zeros((3, 2)), frm_t[[3, 4, 8]], np.zeros(3, int), np.array(["fixation"] * 3), np.array([1.0, 1.0]))
    bench.attach_unigaze(ds, tmp_path / "calibration-s1.npz")
    assert np.allclose(ds.feat["uni_pitch"], [.1, .2, .3]) and np.allclose(ds.feat["uni_norm_pitch"], [6, 7, 8])
    assert np.allclose(ds.feat["uniraw_pitch"], [-2, -3, -4]) and np.allclose(ds.feat["uniraw_yaw"], 9)


def test_attach_unigaze_pcs_joins_on_frame_time_and_the_pca_is_reusable(tmp_path, monkeypatch):
    from gazetrack import bench

    monkeypatch.setattr(bench, "DATA_DIR", tmp_path)
    (tmp_path / "cache-training").mkdir()
    frm_t = np.arange(10.0) / 30
    np.savez(tmp_path / "calibration-s1.npz", frm_t=frm_t)
    feat = np.random.default_rng(0).standard_normal((4, 12)).astype(np.float16)
    np.savez(tmp_path / "cache-training" / "unigaze-s1.npz", rows=np.array([1, 3, 4, 8]), feat=feat)
    ds = Dataset({}, np.zeros((3, 2)), frm_t[[3, 4, 8]], np.zeros(3, int), np.array(["fixation"] * 3), np.array([1.0, 1.0]))
    pca = bench.attach_unigaze_pcs(ds, tmp_path / "calibration-s1.npz", k=2)
    assert set(ds.feat) == {"unif_pc00", "unif_pc01"}
    hold = Dataset({}, np.zeros((1, 2)), frm_t[[1]], np.zeros(1, int), np.array(["val"]), np.array([1.0, 1.0]))
    bench.attach_unigaze_pcs(hold, tmp_path / "calibration-s1.npz", pca=pca)  # the training PCA, not refitted
    assert np.isfinite(hold.feat["unif_pc00"]).all()


def test_attach_unistudent_joins_on_frame_time(tmp_path, monkeypatch):
    from gazetrack import bench, dl

    frm_t = np.arange(10.0) / 30
    np.savez(tmp_path / "calibration-s1.npz", frm_t=frm_t)
    a = lambda *v: np.array(v, np.float32)
    monkeypatch.setattr(dl, "unistudent_angles", lambda path, tag="": (np.array([1, 3, 4, 8]), a(5, 6, 7, 8), a(0, 0, 0, 0), a(0, .1, .2, .3), a(1, 1, 1, 1)))
    ds = Dataset({}, np.zeros((3, 2)), frm_t[[3, 4, 8]], np.zeros(3, int), np.array(["fixation"] * 3), np.array([1.0, 1.0]))
    bench.attach_unistudent(ds, tmp_path / "calibration-s1.npz")
    assert np.allclose(ds.feat["su_pitch"], [.1, .2, .3]) and np.allclose(ds.feat["su_norm_pitch"], [6, 7, 8]) and np.allclose(ds.feat["su_yaw"], 1)
