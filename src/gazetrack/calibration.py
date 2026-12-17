"""Calibration logic (no UI): targets, robust per-point feature aggregation, fit and validation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gazetrack.features import EXTRA_NAMES, FEATURE_NAMES
from gazetrack.model import GazeModel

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
