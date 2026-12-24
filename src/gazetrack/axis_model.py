"""Demo model: x and y each have their own configuration (variables + regressor), trained on one recorded session.

The configurations are the ones of the training study (notebooks/training.ipynb). Training follows its frozen recipe:
the `train` frames of a session, targets normalised by the screen size, residuals from a blocked group CV (one group = a
trial or an 8 s block of a sweep) give the error ellipse. Nothing is saved: the demo rebuilds the model in a few seconds."""
from __future__ import annotations

import importlib.util
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gazetrack.bench import Dataset, Tuned, attach_l2cs, attach_student, attach_unistudent, concat_datasets, load_dataset, ridge
from gazetrack.config import DATA_DIR, PURGE_S
from gazetrack.features import FEATURE_NAMES, X_NAMES, Y_NAMES, axis_features
from gazetrack.model import GazeModel
from gazetrack.regressors import MLPEnsemble, ResidualOf
from gazetrack.session import grouped_folds

ELLIPSE_COV_SCALE = 1.21  # = 1.10 ** 2: the out-of-fold residuals of a calibration are a little optimistic (step 4.3)
L2CS_NAMES = ("l2cs_pitch", "l2cs_yaw")
STUDENT_NAMES = ("student_pitch", "student_yaw")
UNISTUDENT_NAMES = ("su_pitch", "su_yaw")  # UniGaze student, gaze in the real camera (step 8.5)
HGB_GRID = {"max_depth": [2, 3], "learning_rate": [0.03, 0.1]}


def _hgb(max_depth, learning_rate):
    return ResidualOf(HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=learning_rate, max_iter=150,
                                                    min_samples_leaf=100, l2_regularization=1.0, random_state=0))


@dataclass(frozen=True)
class AxisConfig:
    label: str
    names: Callable[[int], tuple]       # axis -> variables
    make: Callable                      # (group, t) -> estimator, fitted on one normalised axis
    network: str | None = None          # "l2cs" (teacher, slow) or "student" (fast): a network adds two variables, optional dependency


CONFIGS = {
    "ridge": AxisConfig("Ridge, variables retenues (rapide)", lambda a: (X_NAMES, Y_NAMES)[a], lambda g, t: ridge(1.0)),
    "ridge6": AxisConfig("Ridge, 6 variables de base", lambda a: FEATURE_NAMES, lambda g, t: ridge(1.0)),
    "boost": AxisConfig("Ridge + boosting, variables retenues", lambda a: (X_NAMES, Y_NAMES)[a],
                        lambda g, t: Tuned(_hgb, HGB_GRID, g, t)),
    "mlp6": AxisConfig("MLP 32 unites, 6 variables (production)", lambda a: FEATURE_NAMES,
                       lambda g, t: make_pipeline(StandardScaler(), MLPEnsemble(hidden=(32,), alpha=10.0))),
    "l2cs": AxisConfig("Ridge + reseau L2CS (lent, ~3 i/s)", lambda a: ((X_NAMES, Y_NAMES)[a] + L2CS_NAMES),
                       lambda g, t: ridge(1.0), network="l2cs"),
    "student": AxisConfig("Ridge + reseau eleve (temps reel)", lambda a: ((X_NAMES, Y_NAMES)[a] + STUDENT_NAMES),
                          lambda g, t: ridge(1.0), network="student"),
    "unistudent": AxisConfig("Ridge + eleve UniGaze (temps reel, y)", lambda a: ((X_NAMES, Y_NAMES)[a] + UNISTUDENT_NAMES),
                             lambda g, t: ridge(1.0), network="unistudent"),
}
DEFAULT = "ridge"


def _video_aligned(path) -> bool:
    from gazetrack.dl import video_aligned

    return video_aligned(path)


def student_missing() -> str | None:
    from gazetrack.dl import STUDENT_PATH

    if importlib.util.find_spec("torch") is None:
        return "torch absent (uv sync --group dl)"
    if not STUDENT_PATH.exists():
        return "reseau eleve absent (scripts/train_student.py)"
    return None


def unistudent_missing() -> str | None:
    from gazetrack.dl import UNISTUDENT_PATH

    if importlib.util.find_spec("torch") is None:
        return "torch absent (uv sync --group dl)"
    if not UNISTUDENT_PATH.exists():
        return "eleve UniGaze absent (scripts/distill_unigaze_data.py puis train_unistudent.py)"
    return None


def l2cs_missing(session_path) -> str | None:
    """Why the L2CS configuration cannot run on this session, or None if it can."""
    from gazetrack.dl import L2CS_PATH

    if importlib.util.find_spec("torch") is None:
        return "torch absent (uv sync --group dl)"
    if not L2CS_PATH.exists():
        return f"poids absents ({L2CS_PATH.name})"
    stamp = session_path.stem.removeprefix("calibration-")
    if not (DATA_DIR / "cache-training" / f"l2cs-{stamp}.npz").exists():
        return f"lancer : uv run python scripts/dl_features.py {session_path}"
    return None


class PerAxisModel(GazeModel):
    """A GazeModel whose x and y come from two independent configurations. Same interface: `predict_frame`, `ellipse`, blinks."""

    kind = "per_axis"

    def __init__(self, screen_size, config_x: str = DEFAULT, config_y: str = DEFAULT):
        super().__init__(screen_size, "per_axis")
        self.config_names = (config_x, config_y)
        self.configs = tuple(CONFIGS[c] for c in self.config_names)
        self.models = [None, None]
        self._nets = {}
        self.skipped = []  # history sessions left out because their video cannot feed a network

    @classmethod
    def from_session(cls, path, config_x: str = DEFAULT, config_y: str = DEFAULT, history=()) -> PerAxisModel:
        """Trained on the train frames of `path`, plus those of the earlier sessions `history` (same screen) if any.
        shortcut: a network config computes its angles on every session's video the first time (~3 min each, then cached)."""
        nets = {CONFIGS[c].network for c in (config_x, config_y)} - {None}
        parts, skipped = [], []
        for p in (*history, path):
            if nets and p != path and not _video_aligned(p):  # a network needs the video: such a session cannot join the history
                skipped.append(str(p))
                continue
            ds = load_dataset(p)
            if "l2cs" in nets:
                attach_l2cs(ds, p)
            if "student" in nets:
                attach_student(ds, p)
            if "unistudent" in nets:
                attach_unistudent(ds, p)
            parts.append(ds)
        ds = concat_datasets(parts) if len(parts) > 1 else parts[0]
        model = cls(ds.screen, config_x, config_y).fit_dataset(ds)
        model.skipped = skipped
        return model

    def fit_dataset(self, ds: Dataset, k: int = 8) -> PerAxisModel:
        scale = np.asarray(self.screen_size, float)
        Y = ds.y / scale
        folds = grouped_folds(ds.group, ds.t, k=k, purge_s=PURGE_S, seed=0)
        residual = np.full(ds.y.shape, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for axis, cfg in enumerate(self.configs):
                X = ds.X(cfg.names(axis))
                for tr, te in folds:
                    residual[te, axis] = (cfg.make(ds.group[tr], ds.t[tr]).fit(X[tr], Y[tr, axis]).predict(X[te]) - Y[te, axis]) * scale[axis]
                self.models[axis] = cfg.make(ds.group, ds.t).fit(X, Y[:, axis])
        ok = ~np.isnan(residual).any(axis=1)
        self.cov_px = np.cov(residual[ok].T) * ELLIPSE_COV_SCALE
        self.cv_error_px = float(np.linalg.norm(residual[ok], axis=1).mean())
        A = np.c_[np.ones(len(Y)), Y[:, 1], ds.feat[FEATURE_NAMES[5]]]  # open-eye EAR ~ a + b y/H + c head pitch (GazeModel.fit)
        self.ear_coef = np.linalg.lstsq(A, ds.feat["ear"], rcond=None)[0]
        return self

    def values(self, feats, frame=None) -> dict:
        """Every variable a configuration may ask for, from one live frame (`feats.raw` is the landmarks.Face)."""
        face = feats.raw
        v = dict(zip(FEATURE_NAMES, feats.vector, strict=True))
        v.update({k: float(a[0]) for k, a in axis_features(face.points[None], face.pose[None], np.array([feats.ear])).items()})
        nets = {c.network for c in self.configs}
        if "l2cs" in nets:
            from gazetrack.dl import face_crop, l2cs_forward, load_l2cs

            self._nets["l2cs"] = self._nets.get("l2cs") or load_l2cs()
            pitch, yaw, _ = l2cs_forward(self._nets["l2cs"], face_crop(frame, face.points)[None])
            v.update(l2cs_pitch=float(np.deg2rad(pitch[0])), l2cs_yaw=float(np.deg2rad(yaw[0])))
        if "student" in nets:
            from gazetrack.dl import STUDENT_SIZE, face_crop, load_student, student_forward

            self._nets["student"] = self._nets.get("student") or load_student()
            pitch, yaw = student_forward(self._nets["student"], face_crop(frame, face.points, STUDENT_SIZE)[None])
            v.update(student_pitch=float(np.deg2rad(pitch[0])), student_yaw=float(np.deg2rad(yaw[0])))
        if "unistudent" in nets:
            from gazetrack.dl import load_unistudent, unistudent_gaze

            self._nets["unistudent"] = self._nets.get("unistudent") or load_unistudent()
            *_, pitch, yaw = unistudent_gaze(self._nets["unistudent"], frame, face.points, face.pose)
            v.update(su_pitch=pitch, su_yaw=yaw)
        return v

    def predict_frame(self, feats, frame=None) -> np.ndarray:
        v = self.values(feats, frame)
        scale = np.asarray(self.screen_size, float)
        pred = [m.predict(np.array([[v[n] for n in cfg.names(a)]]))[0] for a, (m, cfg) in enumerate(zip(self.models, self.configs, strict=True))]
        return np.clip(np.array([pred]) * scale, 0, scale - 1)

    def predict(self, X):
        raise NotImplementedError("a per-axis model needs the whole frame: use predict_frame")
