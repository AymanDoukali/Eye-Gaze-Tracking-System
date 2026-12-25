"""Calibration session, schema 3: raw recording first, labels computed afterwards.

One `.npz` per session (+ the `.avi` of every captured frame, see recording.py):
  cap_*    one row per captured frame (idx, t, driver_ms, written)        (from VideoRecorder)
  frm_*    one row per processed frame: t, face, landmarks, pose, blendshapes, features, extras
  stim_*   one row per image displayed: t, step, trial, x, y of the target
  trial_*  one row per trial: id, step, kind, split, target, attempt, times, status, reasons
  evt_*    pauses, face lost, step changes, keys
  meta_json  screen, camera, software fingerprint, per-step summaries, status ("complet" | "incomplet")
All times are seconds on the `time.perf_counter` clock. Labels are never stored: `labelled_frames`."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from gazetrack.calibration import ErrorReport, glitch_mask
from gazetrack.config import BLINK_RHO, LAG_PRIOR_S, MODEL_KIND, PURGE_S
from gazetrack.features import EXTRA_NAMES, FEATURE_NAMES, blink_mask
from gazetrack.model import GazeModel

SCHEMA = 3
SWEEP_KINDS = ("pursuit", "head_pointing", "free_gaze")  # trials where the target moves: labelled lag_s behind it
TRIAL_NUM = ("id", "step", "tx", "ty", "attempt", "t_appear", "t_move", "t_win0", "t_win1")
TRIAL_STR = ("kind", "split", "status", "reasons")  # kind: fixation|head|pursuit|drift|prep; split: train|val
_NF, _NE = len(FEATURE_NAMES), len(EXTRA_NAMES)
_EAR = _NF + EXTRA_NAMES.index("ear")  # column of the EAR in frm_feat (features then extras)


class SessionRecorder:
    """Collects a session in memory; `save` rewrites the file atomically (call it after every step,
    and in a `finally`, with status "incomplet")."""

    def __init__(self, path, screen_size, meta: dict | None = None):
        self.path = Path(path)
        self.meta = {"schema": SCHEMA, "screen_size": list(screen_size), "status": "incomplet", **(meta or {})}
        self._frm: list[tuple] = []
        self._stim: list[tuple] = []
        self._trials: list[dict] = []
        self._evt: list[tuple] = []
        self.cap = np.zeros((0, 4))  # filled from VideoRecorder.close()
        self.extra: dict = {}  # more arrays to store beside the schema (the live dataset keeps the model variables)

    def add_frame(self, t: float, idx: int, feats) -> None:
        """`feats`: tracker.observe() result, None if no face."""
        if feats is None:
            self._frm.append((t, idx, 0, None, None, None, None, None))
            return
        f = feats.raw
        nan = np.nan
        self._frm.append((t, idx, 1, f.points.astype(np.float32), f.pose.astype(np.float32),
                          f.blendshapes if f.blendshapes is not None else np.full(52, nan, np.float32),
                          feats.vector, feats.extra))

    def add_stim(self, t: float, step: int, trial: int, x: float, y: float) -> None:
        self._stim.append((t, step, trial, x, y))

    def add_trial(self, **row) -> None:
        self._trials.append(row)

    def add_event(self, t: float, name: str, detail: str = "") -> None:
        self._evt.append((t, name, detail))

    def _arrays(self) -> dict:
        n = len(self._frm)
        nan = np.nan
        a = {
            "frm_t": np.array([r[0] for r in self._frm], float), "frm_idx": np.array([r[1] for r in self._frm], int),
            "frm_face": np.array([r[2] for r in self._frm], bool),
            "frm_points": np.array([r[3] if r[2] else np.full((478, 3), nan, np.float32) for r in self._frm],
                                   np.float32).reshape(n, 478, 3),
            "frm_pose": np.array([r[4] if r[2] else np.full((4, 4), nan, np.float32) for r in self._frm],
                                 np.float32).reshape(n, 4, 4),
            "frm_blend": np.array([r[5] if r[2] else np.full(52, nan, np.float32) for r in self._frm],
                                  np.float32).reshape(n, 52),
            "frm_feat": np.array([np.r_[r[6], r[7]] if r[2] else np.full(_NF + _NE, nan) for r in self._frm],
                                 float).reshape(n, _NF + _NE),
            "cap": self.cap,
            "stim": np.array(self._stim, float).reshape(-1, 5),  # t, step, trial, x, y
            "evt_t": np.array([r[0] for r in self._evt], float),
            "evt_name": np.array([r[1] for r in self._evt], str), "evt_detail": np.array([r[2] for r in self._evt], str),
        }
        for k in TRIAL_NUM:
            a[f"trial_{k}"] = np.array([r.get(k, nan) for r in self._trials], float)
        for k in TRIAL_STR:
            a[f"trial_{k}"] = np.array([str(r.get(k, "")) for r in self._trials], str)
        return a

    def as_session(self) -> dict:
        """The session as `load_session3` would return it, without going through the file."""
        s = self._arrays()
        s.update(meta=dict(self.meta), S=np.array(self.meta["screen_size"], float), name=self.path.stem.removeprefix("calibration-"))
        return s

    def save(self, status: str | None = None, **meta) -> None:
        self.meta.update(meta)
        if status:
            self.meta["status"] = status
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, schema=SCHEMA, meta_json=json.dumps(self.meta, default=str), **self._arrays(), **self.extra)
        os.replace(tmp, self.path)


def is_schema3(path) -> bool:
    with np.load(path, allow_pickle=False) as d:
        return "schema" in d.files and int(d["schema"]) == SCHEMA


def load_session3(path) -> dict:
    """The arrays of a schema-3 file, the meta as a dict under "meta", and the name of the session."""
    with np.load(path, allow_pickle=False) as d:
        s = {k: d[k] for k in d.files if k not in ("meta_json", "schema")}
        s["meta"] = json.loads(str(d["meta_json"]))
    s["name"] = Path(path).stem.removeprefix("calibration-")
    s["S"] = np.array(s["meta"]["screen_size"], float)
    return s


def labelled_frames(s: dict, lag_s: float = LAG_PRIOR_S, rho: float | None = None, glitch: bool = True) -> dict:
    """Frames with their labels, computed from the raw recording.

    Fixation, validation, head and drift frames are labelled with the target of their trial (the window
    after the eye landed); pursuit frames with the target `lag_s` earlier. A frame is `usable` when it is
    in the window of an accepted trial, has a face, is outside the blink mask and is no glitch.
    `rho` (default: the session's) and `glitch` change only which frames are `usable`: they are the recipe knobs of the
    training experiments (rho = -1 and glitch = False keep every frame of an accepted trial).
    Returns t, X (n, 6), extra, Y (n, 2) px, kind, trial (-1 outside any trial), split, usable."""
    t, F = s["frm_t"], s["frm_feat"]
    n = len(t)
    trial = np.full(n, -1)
    kind, split = np.full(n, "", "<U16"), np.full(n, "", "<U8")
    ok = np.zeros(n, bool)
    st = s["stim"]
    Y = np.full((n, 2), np.nan)
    for i in range(len(s["trial_id"])):
        inside = (t >= s["trial_t_win0"][i]) & (t <= s["trial_t_win1"][i])
        trial[inside], kind[inside], split[inside] = i, s["trial_kind"][i], s["trial_split"][i]
        ok[inside] = s["trial_status"][i] == "ok"
        shift = lag_s if s["trial_kind"][i] in SWEEP_KINDS else 0.0
        if len(st) and inside.any():
            Y[inside, 0] = np.interp(t[inside] - shift, st[:, 0], st[:, 3])
            Y[inside, 1] = np.interp(t[inside] - shift, st[:, 0], st[:, 4])
    face = s["frm_face"]
    usable = ok & face
    if face.sum() > 6:  # blink and glitch rules need the series of the frames that have a face
        sub = np.flatnonzero(face)
        clean = ~blink_mask(t[sub], F[sub, _EAR], s["meta"].get("rho", BLINK_RHO) if rho is None else rho)
        if glitch:
            clean &= glitch_mask(F[sub, :_NF])
        usable[sub] &= clean
    return {"t": t, "X": F[:, :_NF], "extra": F[:, _NF:], "Y": Y, "kind": kind, "trial": trial, "split": split,
            "usable": usable}


def grouped_folds(group, t, k: int = 8, purge_s: float = PURGE_S, seed: int = 0) -> list:
    """k blocked CV folds whose test sets hold whole groups (a trial, or a block of the pursuit); frames
    of the training side within `purge_s` of a test frame are dropped (near-duplicates in time)."""
    ids = np.unique(group)
    order = np.random.default_rng(seed).permutation(len(ids))
    folds = []
    for f in range(min(k, len(ids))):
        test = np.flatnonzero(np.isin(group, ids[order[f::k]]))
        tt = np.sort(t[test])
        j = np.clip(np.searchsorted(tt, t), 1, len(tt) - 1)
        gap = np.minimum(np.abs(t - tt[j - 1]), np.abs(t - tt[j]))
        folds.append((np.flatnonzero((gap >= purge_s) & ~np.isin(np.arange(len(t)), test)), test))
    return folds


def split_error_px(s: dict, model: GazeModel, split: str):
    """Error of the final model on the trials of one `split` ("drift": the validation targets seen again at the
    end, far above the validation error = the posture changed; "val_free": validation with the head free).
    Returns (median px, rows (x, y, error px) per trial)."""
    lf = labelled_frames(s)
    rows = []
    for i in np.unique(lf["trial"]):
        m = (lf["trial"] == i) & lf["usable"] & (lf["split"] == split)
        if i >= 0 and m.any():
            rows.append((*lf["Y"][m][0], float(np.hypot(*(np.median(model.predict(lf["X"][m]), axis=0) - lf["Y"][m][0])))))
    return (float(np.median([r[2] for r in rows])) if rows else float("nan")), rows


def fit_session(s: dict, kind: str = MODEL_KIND, history=None, block_s: float = 8.0):
    """Model fitted on the train frames of a session (+ earlier sessions) and its error on the validation
    trials, which the model never saw. Returns (model, ErrorReport, per-trial rows (x, y, error px))."""
    lf, S = labelled_frames(s), s["S"]
    train, val = lf["usable"] & (lf["split"] == "train"), lf["usable"] & (lf["split"] == "val")
    t = lf["t"][train]
    group = lf["trial"][train].copy()
    for j, kind_ in enumerate(SWEEP_KINDS):  # each long sweep trial is cut into time blocks
        pur = lf["kind"][train] == kind_
        if pur.any():
            group[pur] = 100000 * (j + 1) + ((t[pur] - t[pur].min()) // block_s).astype(int)
    model = GazeModel(tuple(int(v) for v in S), kind).fit(
        lf["X"][train], lf["Y"][train], folds=grouped_folds(group, t), history=history, ear=lf["extra"][train][:, -1])
    rows = []
    for i in np.unique(lf["trial"][val]):
        m = val & (lf["trial"] == i)
        xy = lf["Y"][m][0]
        rows.append((*xy, float(np.hypot(*(np.median(model.predict(lf["X"][m]), axis=0) - xy)))))
    err = np.array([r[2] for r in rows]) if rows else np.array([np.nan])
    diag = float(np.hypot(*S))
    rep = ErrorReport(float(np.median(err)), float(np.percentile(err, 90)), 100 * float(np.median(err)) / diag,
                      100 * float(np.percentile(err, 90)) / diag, len(rows))
    return model, rep, rows
