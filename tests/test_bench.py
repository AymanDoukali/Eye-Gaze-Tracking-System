import numpy as np
import pandas as pd

from gazetrack.bench import (
    Dataset,
    Result,
    Tuned,
    adopt,
    evaluate,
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
