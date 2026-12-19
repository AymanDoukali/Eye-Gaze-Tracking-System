"""Training samples of the sessions already recorded in data/, to add to a new calibration."""
from __future__ import annotations

import glob

import numpy as np

from gazetrack.calibration import usable_frames
from gazetrack.config import DATA_DIR
from gazetrack.report import load_session
from gazetrack.session import is_schema3, labelled_frames, load_session3


def load_history(screen_size, data_dir=DATA_DIR):
    """(X, Y_px) of every earlier session on the same screen, or None if there is none.

    Continuous sessions give their usable frames labelled at the lag they were fitted with; discrete
    ones give the frames the model used (or their aggregated points when no frames were kept)."""
    X, Y = [], []
    for path in sorted(glob.glob(str(data_dir / "calibration-*.npz"))):
        if is_schema3(path):  # every usable frame of an accepted trial, validation points included
            s3 = load_session3(path)
            if np.allclose(s3["S"], screen_size):
                lf = labelled_frames(s3)
                X.append(lf["X"][lf["usable"]]), Y.append(lf["Y"][lf["usable"]])
            continue
        s = load_session(path)
        if not np.allclose(s["S"], screen_size):
            continue
        if s["mode"] == "continuous":
            R = s["R"][usable_frames(s["R"])]
            lag = float(np.load(path)["lag_s"])  # lag_s is NaN only for a session saved before its fit
            X.append(R[:, 3:9]), Y.append(s["path"].target_at(R[:, 0] - (0.0 if np.isnan(lag) else lag)))
        elif s["raw"] is not None:
            for y, f in zip(s["Y"], s["raw"]["kept"], strict=True):
                X.append(f[:, :6]), Y.append(np.tile(y, (len(f), 1)))
        else:
            X.append(s["X"]), Y.append(s["Y"])
    return (np.vstack(X), np.vstack(Y)) if X else None
