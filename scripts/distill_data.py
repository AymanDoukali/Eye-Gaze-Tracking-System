"""Training set of the fast student network: face crops and the teacher's (L2CS-Net, 448 px) pitch / yaw.

    uv run python scripts/distill_data.py [--step 2] [--size 192] data/ayman/calibration-<stamp>.npz ...

For each session: the usable frames (every `step`-th), their face crop at `size` px (the crop the live student sees) and the
teacher's angles in degrees, written to data/cache-training/distill-<stamp>.npz. No gaze label is stored: the student only
imitates the teacher, so any session can feed it. When scripts/dl_features.py already ran on a session its angles are reused."""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from gazetrack.config import DATA_DIR
from gazetrack.dl import face_crop, l2cs_forward, load_l2cs
from gazetrack.session import labelled_frames, load_session3

parser = argparse.ArgumentParser()
parser.add_argument("sessions", nargs="+")
parser.add_argument("--step", type=int, default=2)
parser.add_argument("--size", type=int, default=192)
args = parser.parse_args()
net = None


def flush(net, big, big_pos, pitch, yaw):
    if big:
        p, y, _ = l2cs_forward(net, np.stack(big))
        pitch[big_pos], yaw[big_pos] = p, y
        big.clear(), big_pos.clear()


for name in args.sessions:
    path = Path(name)
    s = load_session3(path)
    lf = labelled_frames(s)
    rows = np.flatnonzero(lf["usable"])[::args.step]
    cap = s["cap"]
    video_frame = np.cumsum(cap[:, 3] == 1) - 1  # the k-th written capture row is the k-th video frame
    row_of_idx = {int(i): r for r, i in enumerate(cap[:, 0])}
    k_of_row = np.array([video_frame[row_of_idx[int(s["frm_idx"][r])]] for r in rows])
    order = np.argsort(k_of_row)
    cache = DATA_DIR / "cache-training" / f"l2cs-{s['name']}.npz"
    known = None
    if cache.exists():  # teacher angles already computed on (a superset of) these rows
        z = np.load(cache)
        pos = np.searchsorted(z["rows"], rows)
        if (pos < len(z["rows"])).all() and (z["rows"][pos] == rows).all():
            known = (z["pitch"][pos], z["yaw"][pos])
    if known is None and net is None:
        net = load_l2cs()
    crops = np.zeros((len(rows), args.size, args.size, 3), np.uint8)
    pitch, yaw = (np.zeros(len(rows), np.float32), np.zeros(len(rows), np.float32)) if known is None else known
    video = cv2.VideoCapture(str(path.with_suffix(".avi")))
    big, big_pos, k, t0 = [], [], -1, time.time()

    for n, i in enumerate(order):
        while k < k_of_row[i]:
            assert video.grab(), f"video ends at frame {k}"
            k += 1
        ok, frame = video.retrieve()
        assert ok
        crops[i] = face_crop(frame, s["frm_points"][rows[i]], args.size)
        if known is None:
            big.append(face_crop(frame, s["frm_points"][rows[i]])), big_pos.append(i)
            if len(big) == 16:
                flush(net, big, big_pos, pitch, yaw)
        if n % 320 == 0:
            print(f"{s['name']}: {n + 1}/{len(rows)} frames, {time.time() - t0:.0f} s", flush=True)
    flush(net, big, big_pos, pitch, yaw)
    out = DATA_DIR / "cache-training" / f"distill-{s['name']}.npz"
    np.savez(out, rows=rows, crops=crops, pitch=pitch, yaw=yaw, split=lf["split"][rows])
    print(f"{s['name']}: {len(rows)} frames -> {out} ({time.time() - t0:.0f} s)", flush=True)
