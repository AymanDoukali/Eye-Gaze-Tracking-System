"""Test bench of the training plan: one axis at a time, groups as the unit, nothing tuned on the test side.

Rows are frames, but the real sample is the group: a trial (fixation, head) or an 8 s block of a sweep
(pursuit, head pointing, free gaze). Two outer schemes, both leave whole groups out:
  A  `repeated_group_cv`    K blocked folds (1 s purge around the test frames), repeated over seeds
  B  `leave_one_kind_out`   one whole protocol held out: the split that exposed head position and mouth variables
Anything learned (scaler, spline knots, hyper-parameters) is fitted on the training side of each fold:
`make(group, t)` receives the training rows' groups and times, so `Tuned` can run its own inner CV on them."""
from __future__ import annotations

import pickle
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gazetrack.config import DATA_DIR, LAG_PRIOR_S, MLFLOW_URI, PURGE_S
from gazetrack.features import axis_features
from gazetrack.session import SWEEP_KINDS, grouped_folds, labelled_frames, load_session3

KINDS = ("fixation", "head", "head_pointing", "free_gaze", "pursuit")  # protocols of the training split
BLOCK_S = 8.0  # sweeps are cut in blocks of this many seconds (the convention of session.fit_session)
MLFLOW_BENCH_EXPERIMENT = "gazetrack-training"


@dataclass
class Dataset:
    """Train frames of one session (usable, split "train"), with every candidate variable by name."""
    feat: dict[str, np.ndarray]
    y: np.ndarray       # (n, 2) target px
    t: np.ndarray       # (n,) seconds
    group: np.ndarray   # (n,) trial id, or 100000 * (sweep index + 1) + block for sweeps
    kind: np.ndarray    # (n,) protocol
    screen: np.ndarray  # (2,) px

    def X(self, names) -> np.ndarray:
        return np.column_stack([self.feat[n] for n in names])


HOLDOUT_SPLITS = ("val", "val_free", "drift")  # the 17 targets no choice of the feature engineering was based on


def load_dataset(path, lag_s: float = LAG_PRIOR_S, rho: float | None = None, glitch: bool = True, splits=("train",)) -> Dataset:
    """`rho`, `glitch`: see session.labelled_frames. Rows of one session only differ between recipes by being kept or not,
    so `load_dataset(path, rho=-1, glitch=False)` is the superset every recipe is a mask of (`recipe_mask`)."""
    from gazetrack.features import EXTRA_NAMES, FEATURE_NAMES

    s = load_session3(path)
    lf = labelled_frames(s, lag_s, rho, glitch)
    m = lf["usable"] & np.isin(lf["split"], splits)
    F = np.c_[lf["X"], lf["extra"]]
    feat = {n: F[m, j] for j, n in enumerate((*FEATURE_NAMES, *EXTRA_NAMES))}
    face = np.flatnonzero(m)
    feat.update({k: v for k, v in axis_features(s["frm_points"][face], s["frm_pose"][face], feat["ear"]).items() if k != "ear"})
    t, kind = lf["t"][m], lf["kind"][m]
    group = lf["trial"][m].copy()
    if tuple(splits) != ("train",):  # hold-out: the unit is the trial, the "kind" is its split
        return Dataset(feat, lf["Y"][m], t, group, lf["split"][m], s["S"])
    for j, k in enumerate(SWEEP_KINDS):
        sw = kind == k
        if sw.any():
            group[sw] = 100000 * (j + 1) + ((t[sw] - t[sw].min()) // BLOCK_S).astype(int)
    return Dataset(feat, lf["Y"][m], t, group, kind, s["S"])


def recipe_mask(path, rho: float | None = None, glitch: bool = True, lag_s: float = LAG_PRIOR_S) -> np.ndarray:
    """Which rows of the superset dataset (`rho=-1, glitch=False`) a recipe keeps: train and test can then be masked
    differently while the test frames stay identical across recipes."""
    s = load_session3(path)
    every = labelled_frames(s, lag_s, -1.0, False)
    keep = labelled_frames(s, lag_s, rho, glitch)
    train = every["split"] == "train"
    return keep["usable"][every["usable"] & train]


def ridge(alpha: float = 1.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


class Tuned:
    """Picks the hyper-parameters by an inner blocked CV on its own training rows, then refits.

    `grid` is listed from the simplest to the most complex configuration (ParameterGrid order). With
    `one_se` the simplest configuration within one standard error of the best is kept: fewer arbitrary
    choices on ~40 groups. The inner score is the mean over folds of the median absolute error."""

    def __init__(self, make_estimator, grid: dict, group, t, k: int = 5, one_se: bool = True, seed: int = 0):
        self.make_estimator, self.grid, self.group, self.t = make_estimator, grid, group, t
        self.k, self.one_se, self.seed = k, one_se, seed

    def fit(self, X, y):
        configs = list(ParameterGrid(self.grid))
        folds = grouped_folds(self.group, self.t, k=self.k, seed=self.seed)
        scores = np.array([[np.median(abs(self.make_estimator(**c).fit(X[tr], y[tr]).predict(X[te]) - y[te]))
                            for tr, te in folds] for c in configs])
        mean, se = scores.mean(1), scores.std(1) / np.sqrt(scores.shape[1])
        best = int(mean.argmin())
        self.best_ = next(i for i in range(len(configs)) if mean[i] <= mean[best] + (se[best] if self.one_se else 0))
        self.params_ = configs[self.best_]
        self.model_ = self.make_estimator(**self.params_).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class Weighted:
    """An estimator fitted with per-row weights computed from the training rows only. The weights are rescaled to a
    mean of 1: a ridge penalty is not scaled with them, so unnormalised weights summing to 43 instead of 3500 rows
    would make alpha ~80 times stronger and the comparison would measure the penalty, not the weighting."""

    def __init__(self, estimator, weights, param: str = "ridge__sample_weight"):
        self.estimator, self.weights, self.param = estimator, weights, param

    def fit(self, X, y):
        w = np.asarray(self.weights, float)
        self.estimator.fit(X, y, **{self.param: w * len(w) / w.sum()})
        return self

    def predict(self, X):
        return self.estimator.predict(X)


def group_weights(group, kind_of_group: dict | None = None, power: float = 1.0, by_kind: bool = False) -> np.ndarray:
    """Weight of each training row: 1 / (frames of its group) ** power, so a group counts the same whatever its length
    (power 1), or in between (0.5). `by_kind`: each protocol present counts the same, whatever its number of frames."""
    group = np.asarray(group)
    if by_kind:
        kind = np.array([kind_of_group[g] for g in group])
        n = pd.Series(kind).map(pd.Series(kind).value_counts()).to_numpy()
        return 1.0 / n
    n = pd.Series(group).map(pd.Series(group).value_counts()).to_numpy()
    return 1.0 / n.astype(float) ** power


@dataclass
class Result:
    """Held-out errors (px, one axis)."""
    group: pd.Series        # median |error| of each group (averaged over the repeats), indexed by group id
    kind_of: pd.Series      # protocol of each group
    kind_frames: pd.Series  # median |error| over all the frames of each held-out protocol (scheme B only)

    @property
    def essai(self) -> float:
        return float(self.group.median())

    @property
    def p90(self) -> float:
        return float(self.group.quantile(0.9))

    @property
    def fixation(self) -> float:
        return float(self.group[self.kind_of == "fixation"].median())

    def by_kind(self) -> pd.Series:
        return self.group.groupby(self.kind_of).median()

    def summary(self) -> dict:
        return {"essai": self.essai, "p90": self.p90, "fixation": self.fixation,
                **{f"kind_{k}": v for k, v in self.by_kind().items()}}


def joint(estimator):
    """Marks a 2-output estimator (x and y together, like the production MLP): it is fitted on both axes, scored on one."""
    estimator.joint = True
    return estimator


def _fit_predict(make, ds: Dataset, X, tr, te, axis, ex=None):
    """`ex` = (X, y px, group, t) of rows added to the training side only (other sessions); never tested."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xtr, ytr, gtr, ttr = X[tr], ds.y[tr], ds.group[tr], ds.t[tr]
        if ex is not None:
            Xtr, ytr, gtr, ttr = np.vstack([Xtr, ex[0]]), np.vstack([ytr, ex[1]]), np.r_[gtr, ex[2]], np.r_[ttr, ex[3]]
        model = make(gtr, ttr)
        both = getattr(model, "joint", False)
        Y = ytr / ds.screen
        pred = model.fit(Xtr, Y if both else Y[:, axis]).predict(X[te])
        return (pred[:, axis] if both else pred) * ds.screen[axis]


def concat_datasets(parts: list[Dataset]) -> Dataset:
    """Rows of several sessions (same screen) as one Dataset. Times and group ids are offset per session so that
    nothing collides (the blocked folds and the inner CV of `Tuned` work on `t` and `group`)."""
    assert all((p.screen == parts[0].screen).all() for p in parts), "sessions on different screens"
    names = set.intersection(*(set(p.feat) for p in parts))
    return Dataset({n: np.concatenate([p.feat[n] for p in parts]) for n in names},
                   np.vstack([p.y for p in parts]),
                   np.concatenate([p.t + 1e5 * i for i, p in enumerate(parts)]),
                   np.concatenate([p.group + 1_000_000 * i for i, p in enumerate(parts)]),
                   np.concatenate([p.kind for p in parts]), parts[0].screen)


def _extra(extra: Dataset | None, names, keep=None):
    if extra is None:
        return None
    m = np.ones(len(extra.t), bool) if keep is None else keep
    return extra.X(names)[m], extra.y[m], extra.group[m], extra.t[m]


def repeated_group_cv(make, ds: Dataset, names, axis: int, k: int = 8, seeds=range(5), train_mask=None, test_mask=None,
                      extra: Dataset | None = None) -> Result:
    """Scheme A. Each group is tested once per seed; its errors are averaged over the seeds.
    `train_mask` / `test_mask` (bool per row): rows never trained on / never scored (recipe experiments).
    `extra`: rows of other sessions, added to every training side and never tested."""
    X = ds.X(names)
    ex = _extra(extra, names)
    train_mask = np.ones(len(X), bool) if train_mask is None else train_mask
    test_mask = np.ones(len(X), bool) if test_mask is None else test_mask
    per_seed = []
    for seed in seeds:
        err = np.full(len(X), np.nan)
        for tr, te in grouped_folds(ds.group, ds.t, k=k, purge_s=PURGE_S, seed=seed):
            tr, te = tr[train_mask[tr]], te[test_mask[te]]
            if not len(te):
                continue
            err[te] = abs(_fit_predict(make, ds, X, tr, te, axis, ex) - ds.y[te, axis])
        per_seed.append(pd.Series(err).groupby(ds.group).median())
    g = pd.concat(per_seed, axis=1).mean(axis=1).dropna()
    kind_of = pd.Series(ds.kind).groupby(ds.group).first().loc[g.index]
    return Result(g, kind_of, pd.Series(dtype=float))


def leave_one_kind_out(make, ds: Dataset, names, axis: int, kinds=KINDS, train_mask=None, test_mask=None,
                       extra: Dataset | None = None) -> Result:
    """Scheme B. Train on every other protocol, test on the one held out (no purge needed: no shared time).
    `extra` loses its rows of the held-out protocol too: that protocol must stay unseen."""
    X = ds.X(names)
    train_mask = np.ones(len(X), bool) if train_mask is None else train_mask
    test_mask = np.ones(len(X), bool) if test_mask is None else test_mask
    err = np.full(len(X), np.nan)
    for k in kinds:
        te = np.flatnonzero((ds.kind == k) & test_mask)
        if len(te):
            err[te] = abs(_fit_predict(make, ds, X, np.flatnonzero((ds.kind != k) & train_mask), te, axis,
                                       _extra(extra, names, None if extra is None else extra.kind != k)) - ds.y[te, axis])
    ok = ~np.isnan(err)
    g = pd.Series(err[ok]).groupby(ds.group[ok]).median()
    kind_of = pd.Series(ds.kind[ok]).groupby(ds.group[ok]).first().loc[g.index]
    return Result(g, kind_of, pd.Series(err[ok]).groupby(ds.kind[ok]).median())


def paired_delta(a: Result, b: Result, B: int = 5000, seed: int = 0):
    """Median over groups of (b - a) with a 90 % bootstrap interval (groups resampled together). Negative: b is better."""
    d = (b.group - a.group).dropna().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    lo, hi = np.percentile(np.median(d[idx], axis=1), [5, 95])
    return float(np.median(d)), float(lo), float(hi)


def veto(a: Result, b: Result, rel: float = 0.25, px: float = 30.0) -> list[str]:
    """Protocols (scheme B results) where b is worse than a by more than `rel` and `px`: the extrapolation failures."""
    return [k for k in a.kind_frames.index if b.kind_frames[k] - a.kind_frames[k] > max(px, rel * a.kind_frames[k])]


def adopt(a: Result, b: Result, a_b: Result, b_b: Result) -> dict:
    """The adoption rule of the plan for candidate b against reference a: results of scheme A (a, b) and B (a_b, b_b)."""
    delta, lo, hi = paired_delta(a, b)
    vetoed = veto(a_b, b_b)
    return {"delta": delta, "lo": lo, "hi": hi, "veto": vetoed, "p90_ok": b.p90 <= a.p90,
            "adopt": hi < 0 and not vetoed and b.p90 <= a.p90}


def attach_l2cs(ds: Dataset, session_path, pca=None, k: int = 32):
    """Adds the frozen L2CS-Net variables (scripts/dl_features.py) to `ds.feat`, joined on the exact frame time:
    l2cs_pitch / l2cs_yaw (radians), their tangents, and `l2cs_pc00..` the first k principal components of the 2048-d
    descriptor. The PCA uses no labels; fit it on the training rows once and pass it back in for the hold-out rows."""
    from sklearn.decomposition import PCA

    session_path = Path(session_path)
    z = np.load(DATA_DIR / "cache-training" / f"l2cs-{session_path.stem.removeprefix('calibration-')}.npz")
    ts = np.load(session_path)["frm_t"][z["rows"]]
    j = np.searchsorted(ts, ds.t)
    assert (j < len(ts)).all() and (ts[j] == ds.t).all(), "some rows have no L2CS features (rerun scripts/dl_features.py)"
    pitch, yaw = np.deg2rad(z["pitch"][j]), np.deg2rad(z["yaw"][j])
    ds.feat.update(l2cs_pitch=pitch, l2cs_yaw=yaw, l2cs_tan_pitch=np.tan(pitch), l2cs_tan_yaw=np.tan(yaw))
    feat = z["feat"][j].astype(np.float32)
    pca = pca or make_pipeline(StandardScaler(), PCA(k, random_state=0)).fit(feat)
    ds.feat.update({f"l2cs_pc{i:02d}": c for i, c in enumerate(pca.transform(feat).T)})
    return pca


def attach_unigaze(ds: Dataset, session_path):
    """Adds the frozen UniGaze-B angles (scripts/unigaze_features.py) to `ds.feat`, joined on the exact frame time, in radians:
    `uni_pitch` / `uni_yaw` (normalised face, gaze turned back to the real camera: the variables compared to L2CS),
    `uni_norm_pitch` / `uni_norm_yaw` (same network, angles of the normalised camera: diagnostic) and
    `uniraw_pitch` / `uniraw_yaw` (plain face crop without normalisation: the control)."""
    session_path = Path(session_path)
    z = np.load(DATA_DIR / "cache-training" / f"unigaze-{session_path.stem.removeprefix('calibration-')}.npz")
    ts = np.load(session_path)["frm_t"][z["rows"]]
    j = np.searchsorted(ts, ds.t)
    assert (j < len(ts)).all() and (ts[j] == ds.t).all(), "some rows have no UniGaze angles (rerun scripts/unigaze_features.py)"
    for name, key in (("uni", ""), ("uni_norm", "norm_"), ("uniraw", "raw_")):
        ds.feat.update({f"{name}_pitch": z[key + "pitch"][j].astype(float), f"{name}_yaw": z[key + "yaw"][j].astype(float)})


def attach_unigaze_pcs(ds: Dataset, session_path, pca=None, k: int = 32):
    """Adds `unif_pc00..` to `ds.feat`: the first k principal components of UniGaze's 768-d embedding of the normalised face
    (scripts/unigaze_features.py), joined on the exact frame time. Same contract as `attach_l2cs`: the PCA uses no labels; fit it
    on the training rows once and pass it back in for other rows."""
    from sklearn.decomposition import PCA

    session_path = Path(session_path)
    z = np.load(DATA_DIR / "cache-training" / f"unigaze-{session_path.stem.removeprefix('calibration-')}.npz")
    ts = np.load(session_path)["frm_t"][z["rows"]]
    j = np.searchsorted(ts, ds.t)
    assert (j < len(ts)).all() and (ts[j] == ds.t).all(), "some rows have no UniGaze features (rerun scripts/unigaze_features.py)"
    feat = z["feat"][j].astype(np.float32)
    pca = pca or make_pipeline(StandardScaler(), PCA(k, random_state=0)).fit(feat)
    ds.feat.update({f"unif_pc{i:02d}": c for i, c in enumerate(pca.transform(feat).T)})
    return pca


def attach_eyephoto(ds: Dataset, session_path):
    """Adds the photometric eye measures (scripts/eye_photo.py) to `ds.feat`, joined on the exact frame time:
    `phR_<m>` / `phL_<m>` per eye and `ph_<m>` their mean, for m in eyepatch.PHOTO_NAMES."""
    from gazetrack.eyepatch import PHOTO_NAMES

    session_path = Path(session_path)
    z = np.load(DATA_DIR / "cache-training" / f"eyephoto-{session_path.stem.removeprefix('calibration-')}.npz")
    ts = np.load(session_path)["frm_t"][z["rows"]]
    j = np.searchsorted(ts, ds.t)
    assert (j < len(ts)).all() and (ts[j] == ds.t).all(), "some rows have no eye photometry (rerun scripts/eye_photo.py)"
    f = z["feat"][j]
    for e, side in enumerate("RL"):
        ds.feat.update({f"ph{side}_{m}": f[:, e * 5 + k] for k, m in enumerate(PHOTO_NAMES)})
    ds.feat.update({f"ph_{m}": (f[:, k] + f[:, 5 + k]) / 2 for k, m in enumerate(PHOTO_NAMES)})


def attach_student(ds: Dataset, session_path):
    """Adds `student_pitch` / `student_yaw` (radians): the fast student network's angles (dl.student_angles), joined on the frame row."""
    from gazetrack.dl import student_angles

    session_path = Path(session_path)
    rows, pitch, yaw = student_angles(session_path)
    ts = np.load(session_path)["frm_t"][rows]
    j = np.searchsorted(ts, ds.t)
    assert (j < len(ts)).all() and (ts[j] == ds.t).all(), "some rows have no student angles"
    ds.feat.update(student_pitch=np.deg2rad(pitch[j]), student_yaw=np.deg2rad(yaw[j]))


def attach_unistudent(ds: Dataset, session_path, tag: str = "", prefix: str = "su"):
    """Adds the UniGaze student's angles (dl.unistudent_angles), joined on the frame time, in radians: `<prefix>_pitch` / `<prefix>_yaw`
    (gaze turned back to the real camera: the variables comparable to `uni_*`) and `<prefix>_norm_pitch` / `<prefix>_norm_yaw`
    (normalised camera). `tag` picks a student variant (models/student/unistudent<tag>_resnet18.safetensors)."""
    from gazetrack.dl import unistudent_angles

    session_path = Path(session_path)
    rows, npitch, nyaw, pitch, yaw = unistudent_angles(session_path, tag=tag)
    ts = np.load(session_path)["frm_t"][rows]
    j = np.searchsorted(ts, ds.t)
    assert (j < len(ts)).all() and (ts[j] == ds.t).all(), "some rows have no UniGaze-student angles"
    ds.feat.update({f"{prefix}_pitch": pitch[j].astype(float), f"{prefix}_yaw": yaw[j].astype(float),
                    f"{prefix}_norm_pitch": npitch[j].astype(float), f"{prefix}_norm_yaw": nyaw[j].astype(float)})


def holdout_predictions(make, train: Dataset, hold: Dataset, names) -> pd.DataFrame:
    """Fit both axes on `train` (the whole training split), predict the median of each hold-out trial.
    Columns: split, tx, ty, px, py. One row per trial. Read each configuration ONCE (see `read_holdout`)."""
    out = {}
    for axis in (0, 1):
        n = names[axis]
        model = make[axis](train.group, train.t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = model.fit(train.X(n), train.y[:, axis] / train.screen[axis]).predict(hold.X(n)) * train.screen[axis]
        out[axis] = pd.Series(pred).groupby(hold.group).median()
    rows = pd.DataFrame({"split": pd.Series(hold.kind).groupby(hold.group).first(),
                         "tx": pd.DataFrame(hold.y).groupby(hold.group)[0].first(), "ty": pd.DataFrame(hold.y).groupby(hold.group)[1].first(),
                         "px": out[0], "py": out[1]})
    return rows


def read_holdout(label: str, make, train: Dataset, hold: Dataset, names) -> pd.DataFrame:
    """`holdout_predictions`, memorised by `label`: the hold-out is looked at once per configuration, a re-run of the
    notebook returns the stored numbers and cannot be used to tune against them. Every read is appended to
    data/cache-training/holdout_reads.log."""
    def read():
        path = DATA_DIR / "cache-training" / "holdout_reads.log"
        path.parent.mkdir(exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S} {label}\n")
        return holdout_predictions(make, train, hold, names)
    return cached(f"holdout_{label}", read)


def evaluate(label: str, make, ds: Dataset, names, axis: int, seeds=range(5), params: dict | None = None, log: bool = True,
             train_mask=None, test_mask=None, extra: Dataset | None = None):
    """Both schemes for one configuration; one MLflow run. Returns (scheme A result, scheme B result)."""
    a = repeated_group_cv(make, ds, names, axis, seeds=seeds, train_mask=train_mask, test_mask=test_mask, extra=extra)
    b = leave_one_kind_out(make, ds, names, axis, train_mask=train_mask, test_mask=test_mask, extra=extra)
    if log:
        log_run(f"{label}/{'xy'[axis]}", {"axis": "xy"[axis], "n_vars": len(names), "vars": ",".join(names), **(params or {})},
                {**{f"A_{k}": v for k, v in a.summary().items()}, **{f"B_{k}": v for k, v in b.kind_frames.items()},
                 "B_mean": b.kind_frames.mean()}, {"phase": label.split("/")[0]})
    return a, b


def cached(key: str, fn):
    """Result of fn() stored under data/cache-training/<key>.pkl: re-running the notebook does not recompute finished
    experiments. shortcut: the key is the only invalidation; change it (or delete the file) when the code or data changes."""
    path = DATA_DIR / "cache-training" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", key) + ".pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = fn()
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def log_run(name: str, params: dict, metrics: dict, tags: dict | None = None) -> None:
    """One MLflow run per configuration tested; tracking is optional (never blocks an experiment)."""
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(MLFLOW_BENCH_EXPERIMENT)
        with mlflow.start_run(run_name=name, tags=tags or {}):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
    except Exception as exc:  # noqa: BLE001
        print(f"MLflow logging skipped: {exc}")
