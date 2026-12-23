"""Training set of the UniGaze student: the ETH-XGaze-normalised 224 px face and the teacher's (UniGaze-B) outputs.

    uv run python scripts/distill_unigaze_data.py [--step 2] data/ayman/calibration-<stamp>.npz ...

For each session: the usable frames (every `step`-th), their normalised face crop (what the live student sees), the teacher's
angles of the normalised camera (radians) and its 768-d embedding, written to data/cache-training/distill-unigaze-<stamp>.npz.
No gaze label is stored: the student only imitates the teacher, so any session can feed it (never the session the regression
is evaluated on, 194956, nor 214011). ~0.3 s per frame (the teacher)."""
import argparse
import time
from pathlib import Path

import numpy as np

from gazetrack.config import CAMERA_HFOV_DEG, CAMERA_SIZE, DATA_DIR
from gazetrack.dl import load_unigaze, normalize_face, session_frames, unigaze_forward
from gazetrack.session import labelled_frames, load_session3

parser = argparse.ArgumentParser()
parser.add_argument("sessions", nargs="+")
parser.add_argument("--step", type=int, default=2)
args = parser.parse_args()
assert not any(x in n for n in args.sessions for x in ("194956", "214011")), "194956 is the evaluation session, 214011 is excluded"
f_px = CAMERA_SIZE[0] / 2 / np.tan(np.radians(CAMERA_HFOV_DEG) / 2)
net = load_unigaze()

for name in args.sessions:
    path = Path(name)
    s = load_session3(path)
    out = DATA_DIR / "cache-training" / f"distill-unigaze-{s['name']}.npz"
    if out.exists():
        print(f"{s['name']}: already done", flush=True)
        continue
    rows = np.flatnonzero(labelled_frames(s)["usable"])[::args.step]
    n = len(rows)
    crops, Rs = np.zeros((n, 224, 224, 3), np.uint8), np.zeros((n, 3, 3), np.float32)
    pitch, yaw, feat = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros((n, 768), np.float16)
    batch, t0 = [], time.time()

    def flush():
        if batch:
            pos = [b[0] for b in batch]
            p, y, f = unigaze_forward(net, np.stack([crops[i] for i in pos]))
            pitch[pos], yaw[pos], feat[pos] = p, y, f.astype(np.float16)
            batch.clear()

    for k, (i, frame) in enumerate(session_frames(s, path, rows)):
        crops[i], Rs[i] = normalize_face(frame, s["frm_points"][rows[i]], s["frm_pose"][rows[i]], f_px)
        batch.append((i,))
        if len(batch) == 16:
            flush()
            if (k // 16) % 10 == 0:
                print(f"{s['name']}: {k + 1}/{n} frames, {time.time() - t0:.0f} s", flush=True)
    flush()
    np.savez(out, rows=rows, crops=crops, R=Rs, pitch=pitch, yaw=yaw, feat=feat)
    print(f"{s['name']}: {n} frames -> {out} ({time.time() - t0:.0f} s)", flush=True)
