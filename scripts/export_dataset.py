"""Export every recorded session of data/ to two readable CSV files (one person, one screen per model).

data/dataset_frames.csv : one row per camera frame (sessions with frames).
data/dataset_points.csv : one row per calibration/validation point (aggregated vectors, all sessions).
Usage: uv run python scripts/export_dataset.py"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from gazetrack.calibration import usable_frames
from gazetrack.config import DATA_DIR
from gazetrack.report import load_session
from gazetrack.session import is_schema3, labelled_frames, load_session3

FEATS = ["iris_u_right", "iris_v_right", "iris_u_left", "iris_v_left", "head_fwd_x", "head_fwd_y"]
EXTRAS = ["head_roll", "head_tx", "head_ty", "head_tz", "eye_w_right_px", "eye_w_left_px", "ear"]
frames, points = [], []
for path in sorted(glob.glob(str(DATA_DIR / "calibration-*.npz"))):
    if is_schema3(path):  # one row per processed frame, labels from labelled_frames, all trials kept (status says why not used)
        s3 = load_session3(path)
        lf = labelled_frames(s3)
        df = pd.DataFrame(np.c_[lf["X"], lf["extra"]], columns=FEATS + EXTRAS)
        df.insert(0, "t", lf["t"])
        df["target_x"], df["target_y"] = lf["Y"].T
        for c in ("kind", "split", "trial", "usable"):
            df[c] = lf[c]
        frames.append(df.assign(session=s3["name"], mode="schema3-" + str(s3["meta"].get("mode")), posture=s3["meta"].get("status"),
                                screen_w=s3["S"][0], screen_h=s3["S"][1]))
        val = lf["usable"] & (lf["split"] == "val")  # one aggregated point per validation trial
        ids = np.unique(lf["trial"][val])
        p = pd.DataFrame([np.median(lf["X"][val & (lf["trial"] == i)], axis=0) for i in ids], columns=FEATS)
        p["target_x"], p["target_y"] = np.array([lf["Y"][val & (lf["trial"] == i)][0] for i in ids]).reshape(-1, 2).T
        points.append(p.assign(session=s3["name"], mode="schema3-" + str(s3["meta"].get("mode")), posture=s3["meta"].get("status"),
                               screen_w=s3["S"][0], screen_h=s3["S"][1], kind="validation"))
        continue
    s, d = load_session(path), np.load(path)
    common = {"session": s["name"], "mode": s["mode"], "posture": s["posture"], "screen_w": s["S"][0], "screen_h": s["S"][1]}
    if s["mode"] == "continuous":
        R, lag = s["R"], float(d["lag_s"])
        lag = 0.0 if np.isnan(lag) else lag
        df = pd.DataFrame(R[:, 3:], columns=FEATS + EXTRAS)
        df.insert(0, "t", R[:, 0])
        df["target_x"], df["target_y"] = s["path"].target_at(R[:, 0] - lag).T  # target the eye was looking at
        df["usable"] = usable_frames(R)
        frames.append(df.assign(**common, lag_s=lag, cam_fps=s["cam_fps"]))
        kind = "validation"
        X, Y = s["val_X"], s["val_Y"]
    elif s["raw"] is not None:
        cols = [c for c in s["raw"]["cols"]]
        df = pd.DataFrame(d["raw"], columns=cols)
        df["target_x"], df["target_y"] = s["Y"][d["raw_target"]].T
        df["point"] = d["raw_target"]
        df["usable"] = d["raw_accepted"]
        frames.append(df.assign(**common))
        X, Y, kind = s["X"], s["Y"], "calibration+validation"
    else:
        X, Y, kind = s["X"], s["Y"], "calibration+validation"
    p = pd.DataFrame(X[:, :6], columns=FEATS)
    p["target_x"], p["target_y"] = Y.T
    points.append(p.assign(**common, kind=kind))

frames = pd.concat(frames, ignore_index=True)
points = pd.concat(points, ignore_index=True)
frames.to_csv(DATA_DIR / "dataset_frames.csv", index=False, float_format="%.6g")
points.to_csv(DATA_DIR / "dataset_points.csv", index=False, float_format="%.6g")
print(f"{len(frames)} frames ({int(frames.usable.sum())} utilisables) de {frames.session.nunique()} sessions -> dataset_frames.csv")
print(f"{len(points)} points de {points.session.nunique()} sessions -> dataset_points.csv")
print(frames.groupby("session").agg(mode=("mode", "first"), frames=("t", "size"), utilisables=("usable", "sum")))
