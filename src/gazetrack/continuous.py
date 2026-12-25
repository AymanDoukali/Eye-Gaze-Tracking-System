"""Continuous learning while the demo runs, no camera or window here.

The calibration trains the BASE model, which never changes. Every live label (a refresh dot, a correction by click) goes to its own
dataset, data/<user>/continuous/<calibration stamp>/<time>.npz (schema 3, plus `var_*`: the variables of each frame), apart from the
calibrations so that nothing ever trains a base model on it. The trained model is saved as numbered checkpoints in
data/<user>/checkpoints/<calibration stamp>-<configurations>/: ckpt-000 is the base, each later one is rebuilt from the base and the
labels, and none is overwritten."""
from __future__ import annotations

import os
from collections import deque
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from gazetrack.protocol import FixationGate
from gazetrack.session import SessionRecorder, load_session3

CHECKPOINT_EVERY = 6     # new labels: one refresh
CLICK_FROM_S, CLICK_TO_S = 0.6, 0.1  # frames before a click taken as "looking at it": an assumption, no measured value
CLICK_MIN_FRAMES = 4
CLICK_SPREAD_PX = 100.0  # median distance of the estimates to their median: above it the gaze was moving
DOT_FRAMES = 10          # frames kept per refresh dot (each one costs a network pass)


def _columns(frames) -> dict:
    """[(t, idx, feats, values)] -> {variable: array} of the values."""
    return {n: np.array([f[3][n] for f in frames]) for n in frames[0][3]}


def click_frames(model, recent, t_click: float):
    """(frames, "") of the frames before a click, or (None, reason). `recent`: (t, idx, feats, values) of the open-eye frames."""
    frames = [f for f in recent if t_click - CLICK_FROM_S <= f[0] <= t_click - CLICK_TO_S]
    if len(frames) < CLICK_MIN_FRAMES:
        return None, "pas assez d'images avant le clic"
    base = model.base_rows(_columns(frames))
    if np.median(np.hypot(*(base - np.median(base, axis=0)).T)) > CLICK_SPREAD_PX:
        return None, "regard instable avant le clic"
    return frames, ""


def learn_click(learning, recent, target, t_click: float, source: str = "click"):
    """(learned, message for the user) of one click at `target`."""
    frames, why = click_frames(learning.model, recent, t_click)
    if not frames:
        return False, f"Refuse : {why}"
    [(ok, error)] = learning.learn([(target, source, frames)])
    return ok, f"Corrige (l'erreur etait de {error:.0f} px)" if ok else f"Refuse : {error:.0f} px de l'estimation, trop loin"


class Refresh:
    """A few dots shown one by one, each accepted by the fixation gate of the calibration. Feed every camera frame to `push`;
    `accepted` collects (target xy, [(t, idx, feats, image)]). A refused dot is shown once more, then skipped."""

    def __init__(self, targets, sigma, rho: float):
        self.queue = [(t, 1) for t in targets]
        self.total = len(targets)
        self.gate = FixationGate(sigma, rho)
        self.accepted: list = []
        self._frames: deque = deque()
        self._started = False
        self._need_move = False  # the first dot: the gaze is unknown, there is no jump to see

    @property
    def done(self) -> bool:
        return not self.queue

    @property
    def target(self) -> tuple:
        return self.queue[0][0].x, self.queue[0][0].y

    @property
    def progress(self) -> float:
        return self.gate.progress

    def push(self, t: float, idx: int, feats, image) -> None:
        if not self._started:
            self.gate.start(t, need_move=self._need_move)
            self._started = True
        self._frames.append((t, idx, feats, image))
        while self._frames[0][0] < t - 2.5:  # longer than the longest window of the gate
            self._frames.popleft()
        res = self.gate.push(t, feats.vector if feats else None, feats.ear if feats else np.nan, feats is not None)
        if res is None:
            return
        target, attempt = self.queue.pop(0)
        frames = [f for f in self._frames if res.ok and res.t_win0 <= f[0] <= res.t_win1 and f[2] is not None and not f[2].blinking]
        if frames:
            self.accepted.append(((target.x, target.y), frames[::-(-len(frames) // DOT_FRAMES)]))
        retry = not frames and attempt == 1
        if retry:
            self.queue.insert(0, (target, 2))
        # as in the calibration: no jump to wait for when the dot comes back after the eye was already on it
        self._need_move = not (retry and (res.ok or set(res.reasons) <= {"dispersion", "few_valid_frames"}))
        self._started = False
        self._frames.clear()


# ---------------------------------------------------------------- the live dataset
def save_labels(folder: Path, screen, trials, meta: dict | None = None, name: str = "") -> Path:
    """One file of the live dataset. `trials`: (target xy, source, [(t, idx, feats, values)], status "ok" | "refused")."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name or f"{datetime.now():%Y%m%d-%H%M%S-%f}.npz")
    rec = SessionRecorder(path, screen, meta)
    values = []
    for k, (target, source, frames, status) in enumerate(trials):
        for t, idx, feats, v in frames:
            rec.add_frame(t, idx, feats)
            rec.add_stim(t, 0, k, *target)
            values.append(v)
        rec.add_trial(id=k, step=0, kind=source, split="live", tx=target[0], ty=target[1], status=status,
                      t_win0=frames[0][0], t_win1=frames[-1][0])
    rec.extra = {f"var_{n}": np.array([v[n] for v in values]) for n in values[0]}
    rec.save("complet")
    return path


def load_labels(folder: Path) -> list:
    """(ref "file#trial", {variable: array}, target xy) of every label kept, oldest first. Refused and cancelled ones are left out."""
    out = []
    for path in sorted(Path(folder).glob("*.npz")):
        s = load_session3(path)
        for i in np.flatnonzero(s["trial_status"] == "ok"):
            m = (s["frm_t"] >= s["trial_t_win0"][i]) & (s["frm_t"] <= s["trial_t_win1"][i])
            out.append((f"{path.name}#{i}", {k[4:]: s[k][m] for k in s if k.startswith("var_")},
                        np.array([s["trial_tx"][i], s["trial_ty"][i]])))
    return out


def cancel_label(folder: Path, ref: str) -> None:
    """Marks one label as cancelled in its file (kept, never used again)."""
    name, i = ref.split("#")
    path = Path(folder) / name
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    status = arrays["trial_status"].astype("<U16")
    status[int(i)] = "cancelled"
    arrays["trial_status"] = status
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------- learning and checkpoints
class LiveLearning:
    """`model` (a PerAxisModel fresh from its calibration) plus the live dataset and the checkpoints of that calibration."""

    def __init__(self, user_folder, calibration, model):
        stamp = Path(calibration).stem.removeprefix("calibration-")
        cx, cy = model.config_names
        self.model, self.stamp = model, stamp
        self.meta = load_session3(calibration)["meta"] if Path(calibration).exists() else {}  # sigma0, rho: what the refresh gate needs
        self.data = Path(user_folder) / "continuous" / stamp
        self.directory = Path(user_folder) / "checkpoints" / f"{stamp}-{cx}-{cy}{'-hist' if model.full_history else ''}"
        self.name, self._unsaved = "base", 0
        self.every = CHECKPOINT_EVERY
        if not self._numbers():
            self._write(0)

    def _numbers(self) -> list:
        return sorted(int(p.stem.removeprefix("ckpt-")) for p in self.directory.glob("ckpt-*.joblib"))

    def _read(self, number: int) -> dict:
        return joblib.load(self.directory / f"ckpt-{number:03d}.joblib")

    def _write(self, number: int) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        files = sorted(p.name for p in self.data.glob("*.npz")) if number else []  # the base has seen none of them
        info = {"date": datetime.now().isoformat(timespec="seconds"), "n_labels": len(self.model.labels),
                "refs": [p[4] for p in self.model.labels], "seen": files[-1] if files else "", "errors": self.model.recent_errors()}
        path = self.directory / f"ckpt-{number:03d}.joblib"
        tmp = path.with_suffix(".tmp")
        joblib.dump({"info": info, "model": self.model}, tmp)
        os.replace(tmp, path)

    def checkpoints(self) -> list:
        """[(number, info)], oldest first; 0 is the base."""
        return [(n, self._read(n)["info"]) for n in self._numbers()]

    def restore(self, number: int | None = None) -> None:
        """Rebuilds the model from the base and the live dataset: the labels of checkpoint `number` (0: none), or with None
        (default) those of the latest one plus any recorded after it."""
        self.model.clear_labels()
        self._unsaved = 0
        last = self._numbers()[-1]
        n = last if number is None else number
        info = self._read(n)["info"]
        wanted = set(info["refs"])
        for ref, values, target in load_labels(self.data):
            newer = number is None and ref.split("#")[0] > info["seen"]
            if not (ref in wanted or newer) or not self._usable(values):
                continue
            if self.model.add_label(np.median(self.model.base_rows(values), axis=0), target, ref) and newer:
                self._unsaved += 1
        self.name = f"ckpt-{n:03d}" if n else "base"

    def _usable(self, values: dict) -> bool:
        """False for a label recorded under configurations that did not compute a variable this one needs."""
        return all(n in values for a, cfg in enumerate(self.model.configs) for n in cfg.names(a))

    def learn(self, trials) -> list:
        """`trials`: (target xy, source, [(t, idx, feats, values)]). Stores them and learns the accepted ones; returns one
        (accepted, error px before learning) per trial."""
        if not trials:
            return []
        out, rows = [], []
        name = f"{datetime.now():%Y%m%d-%H%M%S-%f}.npz"
        for k, (target, source, frames) in enumerate(trials):
            base = np.median(self.model.base_rows(_columns(frames)), axis=0)
            error = float(np.hypot(*(self.model.corrected(base, live=self.model.live_ok)[0] - target)))
            ok = self.model.add_label(base, target, f"{name}#{k}")
            out.append((ok, error))
            rows.append((target, source, frames, "ok" if ok else "refused"))
        save_labels(self.data, self.model.screen_size, rows,
                    {"calibration": self.stamp, "configs": list(self.model.config_names)}, name)
        self._unsaved += sum(ok for ok, _ in out)
        if self._unsaved >= self.every:
            self.checkpoint()
        return out

    def undo(self) -> bool:
        """Cancels the latest label (in the model and in the dataset). False when there is none."""
        if not self.model.labels:
            return False
        cancel_label(self.data, self.model.labels[-1][4])
        self.model.undo_label()
        self._unsaved += 1
        return True

    def checkpoint(self) -> None:
        """Writes the next checkpoint if the model changed since the last one."""
        if not self._unsaved:
            return
        number = self._numbers()[-1] + 1
        self._write(number)
        self.name, self._unsaved = f"ckpt-{number:03d}", 0
