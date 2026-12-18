"""Calibration logic (no UI): targets, robust per-point feature aggregation, fit and validation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import cross_val_predict

from gazetrack.config import EAR_BLINK_THRESHOLD
from gazetrack.features import EXTRA_NAMES, FEATURE_NAMES
from gazetrack.model import GazeModel, build_pipeline

GRID = (5, 4)  # columns x rows of training points
MARGIN = 0.05  # fraction of the screen kept free around the targets
# Held-out points, between the training grid nodes: used only to measure the real error.
VALIDATION_POINTS = ((0.3875, 0.2), (0.1625, 0.5), (0.5, 0.5), (0.8375, 0.5), (0.6125, 0.8))
MIN_FRAMES = 10  # a point with fewer clean frames is rejected and must be redone
Z_MAX = 3.5      # MAD z-score above which a frame is dropped
RAW_COLS = ("t", *FEATURE_NAMES, *EXTRA_NAMES)  # t = seconds since the target appeared


@dataclass
class ErrorReport:
    median_px: float
    p90_px: float
    median_pct: float  # % of the screen diagonal
    p90_pct: float
    n_points: int

    def __str__(self) -> str:
        return (f"error on {self.n_points} unseen points: median {self.median_px:.0f}px "
                f"({self.median_pct:.1f}% of diagonal), p90 {self.p90_px:.0f}px")


def make_targets(screen_size, seed: int = 0):
    """Return (train_points_px, validation_points_px); train order is shuffled (no anticipation)."""
    w, h = screen_size
    xs = np.linspace(MARGIN, 1 - MARGIN, GRID[0])
    ys = np.linspace(MARGIN, 1 - MARGIN, GRID[1])
    train = np.array([(x, y) for y in ys for x in xs])
    np.random.default_rng(seed).shuffle(train)
    scale = np.array([w, h], float)
    return train * scale, np.array(VALIDATION_POINTS) * scale


def kept_mask(frames: np.ndarray, z_max: float = Z_MAX) -> np.ndarray:
    """Which of the (n, d) frames are close to their median (MAD z-score averaged over features)."""
    frames = np.asarray(frames, float)
    med = np.median(frames, axis=0)
    mad = np.median(np.abs(frames - med), axis=0) * 1.4826 + 1e-9
    return (np.abs(frames - med) / mad).mean(axis=1) < z_max


def aggregate_frames(frames: np.ndarray, z_max: float = Z_MAX) -> np.ndarray | None:
    """Robust summary of the (n, d) feature vectors captured while looking at one target.

    Drops frames far from the median (saccades, undetected blinks), returns the median of the
    rest, or None if too few frames survive.
    """
    frames = np.asarray(frames, float)
    kept = frames[kept_mask(frames, z_max)]
    return np.median(kept, axis=0) if len(kept) >= MIN_FRAMES else None


class CalibrationSession:
    """Collects one aggregated feature vector per target, then fits and validates a model."""

    def __init__(self, screen_size, seed: int = 0):
        self.screen_size = tuple(screen_size)
        self.train_targets, self.val_targets = make_targets(screen_size, seed)
        self.X_train: list[np.ndarray] = []
        self.X_val: list[np.ndarray] = []
        self.attempts: list[tuple[int, bool, np.ndarray, int]] = []  # (target, accepted, raw, no_face)

    @property
    def targets(self) -> np.ndarray:
        """All targets in display order: training points, then validation points."""
        return np.vstack([self.train_targets, self.val_targets])

    def add_point(self, frames: np.ndarray, raw: np.ndarray | None = None, no_face: int = 0) -> bool:
        """Register the frames captured for the next target. False = too noisy, redo that point.

        `raw` (optional): every frame seen during the attempt, one RAW_COLS row each, kept for
        offline analysis; `no_face`: frames of the attempt where no face was found.
        """
        vec = aggregate_frames(frames)
        if raw is not None:
            self.attempts.append((self.n_done, vec is not None, np.asarray(raw, float), no_face))
        if vec is None:
            return False
        (self.X_train if len(self.X_train) < len(self.train_targets) else self.X_val).append(vec)
        return True

    @property
    def n_done(self) -> int:
        return len(self.X_train) + len(self.X_val)

    @property
    def complete(self) -> bool:
        return self.n_done == len(self.targets)

    def fit(self) -> tuple[GazeModel, ErrorReport]:
        assert self.complete, "calibration incomplete"
        X, Y = np.array(self.X_train), self.train_targets
        model = GazeModel(self.screen_size).fit(X, Y, groups=np.arange(len(X)))
        err = np.linalg.norm(model.predict(np.array(self.X_val)) - self.val_targets, axis=1)
        diag = float(np.hypot(*self.screen_size))
        return model, ErrorReport(
            float(np.median(err)), float(np.percentile(err, 90)),
            float(np.median(err) / diag * 100), float(np.percentile(err, 90) / diag * 100), len(err),
        )

    def save_raw(self, path, **meta) -> None:
        """Keep the samples to re-tune features/models offline (no webcam needed).

        Aggregated points (X_train, X_val, targets) plus, if recorded, every frame of every attempt
        (raw, raw_target, raw_accepted, att_*). `meta`: scalars such as posture or settle_s.
        """
        arrays = dict(X_train=self.X_train, X_val=self.X_val, train_targets=self.train_targets,
                      val_targets=self.val_targets, screen_size=self.screen_size, **meta)
        if self.attempts:
            arrays.update(
                raw=np.vstack([a[2] for a in self.attempts]), raw_cols=np.array(RAW_COLS),
                raw_target=np.concatenate([np.full(len(a[2]), a[0]) for a in self.attempts]),
                raw_accepted=np.concatenate([np.full(len(a[2]), a[1]) for a in self.attempts]),
                att_target=np.array([a[0] for a in self.attempts]),
                att_accepted=np.array([a[1] for a in self.attempts]),
                att_no_face=np.array([a[3] for a in self.attempts]),
            )
        np.savez(path, **arrays)


# ===================================================================== continuous (pursuit) calibration
DURATION_S = 90.0
LEAD_IN_S = 1.5         # the dot waits at its start position, so the eye is on it before it moves
PATH_AMP = 0.45         # path spans 5 %..95 % of the screen, like the grid margin
PATH_FX, PATH_RATIO = 0.035, 1.618  # Hz of the x oscillation; y/x frequency ratio (golden: fills the screen)
LAGS_S = tuple(float(x) for x in np.arange(0.0, 0.451, 0.05))  # candidate eye-behind-dot delays
BLOCKS = 8              # contiguous time blocks for blocked cross-validation
PURGE_S = 1.0           # frames this close to a held-out block are dropped from training
CONT_COLS = ("t", "target_x", "target_y", *FEATURE_NAMES, *EXTRA_NAMES)
_F0, _F1, _EAR = 3, 3 + len(FEATURE_NAMES), 3 + len(FEATURE_NAMES) + EXTRA_NAMES.index("ear")


class PursuitPath:
    """Smooth, space-filling path of the target: x and y oscillate at incommensurable frequencies.

    Starts at a screen corner with zero speed (the dot never jumps), stays there LEAD_IN_S, then
    moves at ~350 px/s on average (max ~500). Analytic, so the target at any past time is exact.
    """

    def __init__(self, screen_size, fx: float, fy: float, sx: int, sy: int):
        self.screen_size, self.fx, self.fy, self.sx, self.sy = tuple(screen_size), fx, fy, sx, sy

    @classmethod
    def random(cls, screen_size, seed: int = 0) -> PursuitPath:
        rng = np.random.default_rng(seed)
        fx = PATH_FX * (1 + rng.uniform(-0.05, 0.05))
        fy = fx * PATH_RATIO * (1 + rng.uniform(-0.03, 0.03))
        sx, sy = rng.choice([-1, 1], 2)
        return cls(screen_size, fx, fy, int(sx), int(sy))

    def target_at(self, t) -> np.ndarray:
        """(..., 2) target position in pixels at time(s) t (seconds since the recording started)."""
        tm = np.clip(np.asarray(t, float) - LEAD_IN_S, 0, None)
        w, h = self.screen_size
        x = w * (0.5 + self.sx * PATH_AMP * np.cos(2 * np.pi * self.fx * tm))
        y = h * (0.5 + self.sy * PATH_AMP * np.cos(2 * np.pi * self.fy * tm))
        return np.stack([x, y], axis=-1)

    @property
    def params(self) -> np.ndarray:
        return np.array([self.fx, self.fy, self.sx, self.sy], float)

    @classmethod
    def from_params(cls, screen_size, p) -> PursuitPath:
        return cls(screen_size, float(p[0]), float(p[1]), int(p[2]), int(p[3]))


def glitch_mask(F: np.ndarray, z_max: float = Z_MAX) -> np.ndarray:
    """Frames that agree with their temporal neighbours: drops isolated landmark glitches without
    touching slow, real movement. Each frame is compared with the median of the 4 frames around
    it (itself excluded: a median filter that includes the centre returns it too often, which
    would shrink the noise scale and reject healthy frames)."""
    pad = np.pad(F, ((2, 2), (0, 0)), mode="edge")
    around = np.stack([pad[0:-4], pad[1:-3], pad[3:-1], pad[4:]])
    d = np.abs(F - np.median(around, axis=0))
    return (d / (np.median(d, axis=0) * 1.4826 + 1e-9)).mean(axis=1) < z_max


def usable_frames(R: np.ndarray) -> np.ndarray:
    """Mask of the CONT_COLS rows the model may learn from: after the lead-in, eyes open, no glitch."""
    return (R[:, 0] >= LEAD_IN_S) & (R[:, _EAR] >= EAR_BLINK_THRESHOLD) & glitch_mask(R[:, _F0:_F1])


def time_block_folds(t: np.ndarray, n_blocks: int = BLOCKS, purge_s: float = PURGE_S) -> list:
    """Blocked CV folds: contiguous time blocks held out one at a time. Neighbouring frames are
    near-duplicates, so training frames within `purge_s` of the held-out block are removed."""
    edges = np.linspace(t.min(), t.max() + 1e-9, n_blocks + 1)
    block = np.digitize(t, edges[1:-1])
    folds = []
    for b in range(n_blocks):
        test = np.flatnonzero(block == b)
        far = (t < edges[b] - purge_s) | (t > edges[b + 1] + purge_s)
        if len(test):
            folds.append((np.flatnonzero((block != b) & far), test))
    return folds


def space_block_folds(xy: np.ndarray, screen_size, grid=(3, 3), purge_px: float = 100.0) -> list:
    """Blocked CV folds by screen region: one cell held out, training frames within `purge_px`
    of it removed. Harder than time blocks: tests positions the model has barely seen."""
    w, h = screen_size
    cx = np.minimum((xy[:, 0] / w * grid[0]).astype(int), grid[0] - 1)
    cy = np.minimum((xy[:, 1] / h * grid[1]).astype(int), grid[1] - 1)
    cell, folds = cy * grid[0] + cx, []
    for c in range(grid[0] * grid[1]):
        test = np.flatnonzero(cell == c)
        if not len(test):
            continue
        x0, x1 = c % grid[0] * w / grid[0], (c % grid[0] + 1) * w / grid[0]
        y0, y1 = c // grid[0] * h / grid[1], (c // grid[0] + 1) * h / grid[1]
        dist = np.hypot(np.maximum.reduce([x0 - xy[:, 0], xy[:, 0] - x1, np.zeros(len(xy))]),
                        np.maximum.reduce([y0 - xy[:, 1], xy[:, 1] - y1, np.zeros(len(xy))]))
        folds.append((np.flatnonzero(dist > purge_px), test))
    return folds


def fit_continuous(path: PursuitPath, R: np.ndarray, screen_size, lags=LAGS_S):
    """Fit on (n, CONT_COLS) records of one pursuit run.

    The eye trails the dot, so the label of a frame is where the dot was `lag` seconds earlier.
    The lag minimising the blocked-CV error is kept. Returns (model, lag, {lag: cv_error_px}).
    """
    R = R[usable_frames(R)]
    t, X, scale = R[:, 0], R[:, _F0:_F1], np.array(screen_size, float)
    folds = time_block_folds(t)
    curve = {}
    for lag in lags:
        Y = path.target_at(t - lag)
        pred = cross_val_predict(build_pipeline(1.0), X, Y / scale, cv=folds) * scale
        curve[lag] = float(np.linalg.norm(pred - Y, axis=1).mean())
    lag = min(curve, key=curve.get)
    model = GazeModel(screen_size).fit(X, path.target_at(t - lag), folds=folds)
    return model, lag, curve


class ContinuousCalibration:
    """Pursuit calibration: record frames while the eyes follow a moving dot, then a few fixation
    points that were not part of the training and measure the error in the regime of use."""

    def __init__(self, screen_size, duration_s: float = DURATION_S, seed: int = 0):
        self.screen_size, self.duration_s = tuple(screen_size), duration_s
        self.path = PursuitPath.random(screen_size, seed)
        self.val_targets = np.array(VALIDATION_POINTS) * np.array(screen_size, float)
        self.records: list[list[float]] = []
        self.X_val: list[np.ndarray] = []
        self.no_face = 0
        self.lag_s: float | None = None

    def add_frame(self, t: float, features) -> None:
        """`features`: gazetrack.features.Features of the frame seen at time t."""
        self.records.append([t, *self.path.target_at(t), *features.vector, *features.extra])

    def add_validation(self, frames: np.ndarray) -> bool:
        """Fixation frames for the next validation point. False = too noisy, redo that point."""
        vec = aggregate_frames(frames)
        if vec is not None:
            self.X_val.append(vec)
        return vec is not None

    @property
    def complete(self) -> bool:
        return len(self.X_val) == len(self.val_targets)

    def fit(self) -> tuple[GazeModel, ErrorReport, dict]:
        assert self.complete, "validation points missing"
        R = np.array(self.records)
        model, self.lag_s, curve = fit_continuous(self.path, R, self.screen_size)
        err = np.linalg.norm(model.predict(np.array(self.X_val)) - self.val_targets, axis=1)
        diag = float(np.hypot(*self.screen_size))
        report = ErrorReport(float(np.median(err)), float(np.percentile(err, 90)),
                             float(np.median(err) / diag * 100), float(np.percentile(err, 90) / diag * 100), len(err))
        return model, report, {"lag_s": self.lag_s, "lag_curve": curve, "n_frames": int(usable_frames(R).sum())}

    def save_raw(self, path, **meta) -> None:
        np.savez(path, cont_rec=np.array(self.records), cont_cols=np.array(CONT_COLS),
                 path_params=self.path.params, val_X=self.X_val, val_targets=self.val_targets,
                 screen_size=self.screen_size, duration_s=self.duration_s, lead_in_s=LEAD_IN_S,
                 no_face=self.no_face, lag_s=np.nan if self.lag_s is None else self.lag_s, **meta)
