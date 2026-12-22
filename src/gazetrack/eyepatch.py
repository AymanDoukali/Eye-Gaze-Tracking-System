"""Photometric measures of the eye taken on the video frame, not on MediaPipe's regressed landmarks.

The eye is rectified by its two corners (roll and scale removed: the patch is 64 px per eye width), then the dark mass
(iris, plus the lid shadow when the lid covers it) is measured with INTEGRALS over the patch, which are sub-pixel by
construction. Only the corners come from MediaPipe, and they are rigid points. Units: eye widths from the corners'
midpoint, u along the corners (+ = image right), v perpendicular (+ = image down)."""
from __future__ import annotations

import cv2
import numpy as np

PHOTO_NAMES = ("cx", "cy", "area", "top", "bot")  # per eye
WIDTH = 64      # patch pixels per eye width
SPAN = 1.5      # patch width in eye widths
HALF_H = 24     # patch half height, px
WIN_U, WIN_V = 0.45, 0.30  # measurement window half sizes, eye widths


def eye_patch(gray: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """Rectified float32 patch (2 * HALF_H, SPAN * WIDTH) of the eye whose corners are pa, pb (px, image left to right)."""
    w = float(np.linalg.norm(pb - pa))
    ex = (pb - pa) / w
    ey = np.array([-ex[1], ex[0]])
    s = WIDTH / w
    M = np.array([[ex[0], ex[1]], [ey[0], ey[1]]]) * s
    size = (int(SPAN * WIDTH), 2 * HALF_H)
    M = np.c_[M, np.array(size, float) / 2 - M @ ((pa + pb) / 2)]
    return cv2.warpAffine(gray, M, size, flags=cv2.INTER_CUBIC).astype(np.float32)


def photo_features(patch: np.ndarray) -> np.ndarray:
    """(cx, cy, area, top, bot) of the dark mass in the window, in eye widths (area in squared eye widths).

    Weights = how much darker than the Otsu threshold each pixel is. cx, cy: centroid; area: integral of the weights
    over the threshold; top / bot: where the vertical profile crosses half of its maximum, interpolated, seen from the
    top (the lid edge, or the iris top when uncovered) and from the bottom (the iris bottom, which a lid over the top does
    not move while the widest row stays visible). shortcut: one global threshold per eye and frame, a
    glare inside the iris counts as less dark; an eye that is nearly shut gives a noisy top."""
    h, w = patch.shape
    u0, v0 = int(round(w / 2 - WIN_U * WIDTH)), int(round(h / 2 - WIN_V * WIDTH))
    win = cv2.GaussianBlur(patch, (0, 0), 1.0)[max(v0, 0):int(round(h / 2 + WIN_V * WIDTH)), u0:int(round(w / 2 + WIN_U * WIDTH))]
    g8 = np.clip(win, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    wt = np.maximum(thr - win, 0.0) / max(thr, 1.0)
    uu = (np.arange(win.shape[1]) + u0 - w / 2 + 0.5) / WIDTH
    vv = (np.arange(win.shape[0]) + max(v0, 0) - h / 2 + 0.5) / WIDTH
    pv, pu = wt.sum(1), wt.sum(0)
    mass = pv.sum() + 1e-9
    ps = np.convolve(pv, np.ones(3) / 3, mode="same")
    half, k = 0.5 * ps.max(), int(ps.argmax())
    above = np.flatnonzero(ps[: k + 1] < half)   # last row above the maximum that is under half of it
    below = np.flatnonzero(ps[k:] < half)        # first row below the maximum that is under half of it
    def cross(i, j):  # level `half` between rows i (under) and j (over), linear
        return float(vv[i] + (half - ps[i]) / (ps[j] - ps[i] + 1e-12) * (vv[j] - vv[i]))
    top = cross(above[-1], above[-1] + 1) if len(above) else float(vv[0])
    bot = cross(k + below[0], k + below[0] - 1) if len(below) else float(vv[-1])
    return np.array([(pu * uu).sum() / mass, (pv * vv).sum() / mass, mass / WIDTH ** 2, top, bot])
