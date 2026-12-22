"""Photometric eye measures (gazetrack.eyepatch) for the usable frames of a schema-3 session.

    uv run python scripts/eye_photo.py data/<user>/calibration-<stamp>.npz

Decodes the session's .avi and writes data/cache-training/eyephoto-<stamp>.npz: `rows` (index into the session's frm_*
arrays) and `feat` (n, 10) = PHOTO_NAMES for the right eye then for the left eye. No network, a few minutes."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from gazetrack.config import DATA_DIR, EYE_CORNERS
from gazetrack.dl import session_frames
from gazetrack.eyepatch import eye_patch, photo_features
from gazetrack.session import labelled_frames, load_session3

path = Path(sys.argv[1])
s = load_session3(path)
rows = np.flatnonzero(labelled_frames(s)["usable"] & np.isin(labelled_frames(s)["split"], ("train", "val", "val_free", "drift")))
feat, t0 = np.zeros((len(rows), 10)), time.time()
for n, (i, frame) in enumerate(session_frames(s, path, rows)):
    gray, pts = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), s["frm_points"][rows[i]]
    feat[i] = np.concatenate([photo_features(eye_patch(gray, pts[EYE_CORNERS[side][0], :2].astype(float), pts[EYE_CORNERS[side][1], :2].astype(float)))
                              for side in ("right", "left")])
    if n % 1000 == 0:
        print(f"{n + 1}/{len(rows)} frames, {time.time() - t0:.0f} s", flush=True)
out = DATA_DIR / "cache-training" / f"eyephoto-{s['name']}.npz"
out.parent.mkdir(exist_ok=True)
np.savez_compressed(out, rows=rows, feat=feat)
print(f"{len(rows)} frames -> {out} ({time.time() - t0:.0f} s)")
