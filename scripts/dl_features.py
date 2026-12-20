"""Frozen L2CS-Net features for the usable frames of a schema-3 session (training split and hold-out trials).

    uv run python scripts/dl_features.py data/<user>/calibration-<stamp>.npz

Decodes the session's .avi, cuts the face with the stored landmarks (448 px: the size the network was trained at) and writes
data/cache-training/l2cs-<stamp>.npz: `rows` (index into the session's frm_* arrays), pitch, yaw (degrees), feat (n, 2048) float16."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from gazetrack.config import DATA_DIR
from gazetrack.dl import face_crop, l2cs_forward, load_l2cs
from gazetrack.session import labelled_frames, load_session3

path = Path(sys.argv[1])
s = load_session3(path)
lf = labelled_frames(s)
rows = np.flatnonzero(lf["usable"] & np.isin(lf["split"], ("train", "val", "val_free", "drift")))
cap = s["cap"]
video_frame = np.cumsum(cap[:, 3] == 1) - 1  # the k-th written capture row is the k-th video frame
row_of_idx = {int(i): r for r, i in enumerate(cap[:, 0])}
k_of_row = np.array([video_frame[row_of_idx[int(s["frm_idx"][r])]] for r in rows])
order = np.argsort(k_of_row)
net = load_l2cs()
video = cv2.VideoCapture(str(path.with_suffix(".avi")))
pitch, yaw, feat = (np.zeros(len(rows), np.float32), np.zeros(len(rows), np.float32), np.zeros((len(rows), 2048), np.float16))
batch, batch_pos, k, t0 = [], [], -1, time.time()


def flush():
    if batch:
        p, y, f = l2cs_forward(net, np.stack(batch))
        pitch[batch_pos], yaw[batch_pos], feat[batch_pos] = p, y, f.astype(np.float16)
        batch.clear(), batch_pos.clear()


for n, i in enumerate(order):
    while k < k_of_row[i]:
        ok = video.grab()
        k += 1
        assert ok, f"video ends at frame {k}"
    ok, frame = video.retrieve()
    assert ok
    batch.append(face_crop(frame, s["frm_points"][rows[i]])), batch_pos.append(i)
    if len(batch) == 16:
        flush()
        if (n // 16) % 20 == 0:
            print(f"{n + 1}/{len(rows)} frames, {time.time() - t0:.0f} s", flush=True)
flush()
out = DATA_DIR / "cache-training" / f"l2cs-{s['name']}.npz"
out.parent.mkdir(exist_ok=True)
np.savez_compressed(out, rows=rows, pitch=pitch, yaw=yaw, feat=feat)
print(f"{len(rows)} frames -> {out} ({time.time() - t0:.0f} s)")
