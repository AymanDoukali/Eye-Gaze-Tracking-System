"""UniGaze-B angles and features for the usable frames of a schema-3 session (same rows as scripts/dl_features.py).

    uv run python scripts/unigaze_features.py data/<user>/calibration-<stamp>.npz

Two passes per frame: the ETH-XGaze-normalised face (dl.normalize_face; angles of the normalised camera `norm_*`, and the same
gaze turned back to the real camera `pitch` / `yaw`) and, as a control, the plain face crop of the L2CS pipeline (`raw_*`).
Writes data/cache-training/unigaze-<stamp>.npz (angles in radians, features (n, 768) float16)."""
import sys
import time
from pathlib import Path

import numpy as np

from gazetrack.config import CAMERA_HFOV_DEG, CAMERA_SIZE, DATA_DIR
from gazetrack.dl import UNIGAZE_SIZE, denormalize_gaze, face_crop, load_unigaze, normalize_face, session_frames, unigaze_forward
from gazetrack.session import labelled_frames, load_session3

path = Path(sys.argv[1])
s = load_session3(path)
lf = labelled_frames(s)
rows = np.flatnonzero(lf["usable"] & np.isin(lf["split"], ("train", "val", "val_free", "drift")))
f_px = CAMERA_SIZE[0] / 2 / np.tan(np.radians(CAMERA_HFOV_DEG) / 2)
net = load_unigaze()
n = len(rows)
out = {k: np.zeros(n, np.float32) for k in ("norm_pitch", "norm_yaw", "pitch", "yaw", "raw_pitch", "raw_yaw")}
feat, raw_feat = np.zeros((n, 768), np.float16), np.zeros((n, 768), np.float16)
batch, t0 = [], time.time()


def flush():
    if not batch:
        return
    pos = [b[0] for b in batch]
    p, y, f = unigaze_forward(net, np.stack([b[1] for b in batch]))
    out["norm_pitch"][pos], out["norm_yaw"][pos], feat[pos] = p, y, f.astype(np.float16)
    out["pitch"][pos], out["yaw"][pos] = np.stack([denormalize_gaze(p[k], y[k], batch[k][3]) for k in range(len(batch))]).T
    p, y, f = unigaze_forward(net, np.stack([b[2] for b in batch]))
    out["raw_pitch"][pos], out["raw_yaw"][pos], raw_feat[pos] = p, y, f.astype(np.float16)
    batch.clear()


for k, (i, frame) in enumerate(session_frames(s, path, rows)):
    crop, R = normalize_face(frame, s["frm_points"][rows[i]], s["frm_pose"][rows[i]], f_px)
    batch.append((i, crop, face_crop(frame, s["frm_points"][rows[i]], UNIGAZE_SIZE), R))
    if len(batch) == 16:
        flush()
        if (k // 16) % 10 == 0:
            print(f"{k + 1}/{n} frames, {time.time() - t0:.0f} s", flush=True)
flush()
dest = DATA_DIR / "cache-training" / f"unigaze-{s['name']}.npz"
dest.parent.mkdir(exist_ok=True)
np.savez_compressed(dest, rows=rows, feat=feat, raw_feat=raw_feat, **out)
print(f"{n} frames -> {dest} ({time.time() - t0:.0f} s)")
