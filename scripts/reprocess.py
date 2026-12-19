"""Run MediaPipe again on every frame of a schema-3 session video (reproducible, regular 30 fps).

    uv run python scripts/reprocess.py data/calibration-<stamp>.npz [--crops]

Writes calibration-<stamp>.full.npz next to it: t, landmarks (n, 478, 3), pose (n, 4, 4), blendshapes (n, 52), face (n,)
and, with --crops, eye patches (n, 2, 36, 60) and the face (n, 112, 112) as grey images, aligned row for row.
The live landmarks stay in the session file; this is for new models (CNN, other landmarks) trained on the full video."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from gazetrack.config import EYE_CORNERS
from gazetrack.landmarks import FaceLandmarker
from gazetrack.session import load_session3


def eye_patch(gray, p, side, out=(60, 36)):
    """Eye rectangle cut and rotated along the corner axis, scaled to `out` (w, h)."""
    a, b = (p[i, :2] for i in EYE_CORNERS[side])
    c, width = (a + b) / 2, np.linalg.norm(b - a)
    angle = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
    scale = out[0] / (1.6 * width)
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), angle, scale)
    M[:, 2] += (out[0] / 2 - c[0], out[1] / 2 - c[1])
    return cv2.warpAffine(gray, M, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--crops", action="store_true")
    args = ap.parse_args()
    path = Path(args.session)
    s = load_session3(path)
    t = s["cap"][s["cap"][:, 3] == 1, 1]  # capture time of each video frame (the k-th written frame = k-th video frame)
    cap = cv2.VideoCapture(str(path.with_suffix(".avi")))
    lm = FaceLandmarker()
    n = len(t)
    pts, pose, blend, face = (np.full(sh, np.nan, np.float32) for sh in ((n, 478, 3), (n, 4, 4), (n, 52), (n,)))
    eyes, faces = np.zeros((n, 2, 36, 60), np.uint8), np.zeros((n, 112, 112), np.uint8)
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"video ends at frame {k} of {n}: the .avi does not match the session")
        f = lm.detect(frame, float(t[k]))
        if f is None:
            face[k] = 0
            continue
        face[k], pts[k], pose[k] = 1, f.points, f.pose
        if f.blendshapes is not None:
            blend[k] = f.blendshapes
        if args.crops:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            eyes[k] = [eye_patch(gray, f.points, "right"), eye_patch(gray, f.points, "left")]
            x0, y0 = f.points[:, :2].min(axis=0).astype(int)
            x1, y1 = f.points[:, :2].max(axis=0).astype(int)
            crop = gray[max(y0, 0):y1, max(x0, 0):x1]
            faces[k] = cv2.resize(crop, (112, 112)) if crop.size else 0
    lm.close()
    out = path.with_suffix(".full.npz")
    extra = {"eyes": eyes, "face_crop": faces} if args.crops else {}
    np.savez_compressed(out, t=t, face=face.astype(bool), landmarks=pts, pose=pose, blendshapes=blend, **extra)
    print(f"{int(np.nansum(face))}/{n} frames with a face -> {out}")


if __name__ == "__main__":
    main()
