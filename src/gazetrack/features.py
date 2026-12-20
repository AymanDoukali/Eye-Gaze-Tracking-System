"""Pure functions turning FaceMesh landmarks + head pose into a gaze feature vector."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from gazetrack.config import (
    BLINK_FALLBACK_EAR,
    BLINK_FAR_FROM_S,
    BLINK_FAR_TO_S,
    BLINK_GAP_S,
    BLINK_MIN_SAMPLES,
    BLINK_PAD_AFTER_S,
    BLINK_PAD_BEFORE_S,
    BLINK_PRE_POST_S,
    BLINK_RATIO,
    BLINK_RHO,
    BLINK_WINDOW_S,
    EYE_CORNERS,
    EYE_EAR,
    IRIS_CENTER,
    IRIS_RING,
)

FEATURE_NAMES = (
    "iris_u_right", "iris_v_right", "iris_u_left", "iris_v_left", "head_fwd_x", "head_fwd_y",
)
# Per-axis feature sets chosen by the feature engineering (docs/feature-engineering.md): x = 6 + F3, y = 6 + B1 + B4.
X_NAMES = (*FEATURE_NAMES, "tan_gaze_x", "tan_gaze_y")
Y_NAMES = (*FEATURE_NAMES, "ear", "ear_R", "ear_L", "iris_to_upper", "iris_to_lower")
R_IRIS_MM, R_GLOBE_MM = 11.7, 12.0  # iris diameter (the same in everyone) and eyeball radius: eye angle = arcsin(iris shift / globe radius)
# Logged with every calibration frame for offline analysis, never fed to the model.
EXTRA_NAMES = ("head_roll", "head_tx", "head_ty", "head_tz", "eye_w_right_px", "eye_w_left_px", "ear")


@dataclass
class Features:
    vector: np.ndarray  # (6,) input of the gaze model
    ear: float          # mean eye aspect ratio, used for blink rejection only
    extra: np.ndarray = field(default_factory=lambda: np.zeros(len(EXTRA_NAMES)))  # see EXTRA_NAMES

    blinking: bool = False  # set by the tracker
    raw: object = None      # the landmarks.Face this came from, set by the tracker


class BlinkDetector:
    """Blink = EAR under BLINK_RATIO x the median EAR of the last BLINK_WINDOW_S seconds.

    A fixed threshold takes a downward gaze (lids lower, EAR 0.30 -> 0.24) for a closed eye; a real
    blink falls under 0.4 x the usual value. Until BLINK_MIN_SAMPLES frames are seen, a fixed
    threshold applies. shortcut: eyes held shut longer than the window become the new baseline."""

    def __init__(self):
        self._history: deque = deque()

    def __call__(self, t: float, ear: float) -> bool:
        self._history.append((t, ear))
        while self._history[0][0] < t - BLINK_WINDOW_S:
            self._history.popleft()
        if len(self._history) < BLINK_MIN_SAMPLES:
            return ear < BLINK_FALLBACK_EAR
        return ear < BLINK_RATIO * float(np.median([e for _, e in self._history]))


def blink_flags(t, ear) -> np.ndarray:
    """Replays a recorded (time, EAR) sequence through the same detector as the live tracker."""
    detector = BlinkDetector()
    return np.array([detector(a, b) for a, b in zip(t, ear, strict=True)], dtype=bool)


def blink_mask(t, ear, rho: float = BLINK_RHO) -> np.ndarray:
    """Frames to drop around blinks, from a recorded (time, EAR) sequence (offline: it looks ahead).

    A blink is an event, a dip with open eyes on BOTH sides in time; looking down is a lasting step
    (the lids lower, EAR 0.30 -> 0.22), so the reference is the LOWER of the median EAR before and
    after: a step down lowers the reference and nothing is flagged. A frame is a blink core when
    EAR < rho x reference; the mask extends BLINK_PAD_BEFORE_S before and BLINK_PAD_AFTER_S after each
    core, because the iris landmarks are corrupted while the lid moves, well outside the closed frames.
    NaN EAR (no face) is ignored. shortcut: no partial-blink class, no duration split."""
    t, ear = np.asarray(t, float), np.asarray(ear, float)
    core = np.zeros(len(t), bool)

    def reference(ti, near, far):  # median EAR of the window [ti+near, ti+far] (both signed), None if too few samples
        lo, hi = sorted((ti + near, ti + far))
        seg = ear[np.searchsorted(t, lo, "left"):np.searchsorted(t, hi, "right")]
        seg = seg[~np.isnan(seg)]
        return np.median(seg) if len(seg) >= 2 else None

    for i, ti in enumerate(t):
        # near windows catch blinks; far windows (still before AND after) catch closures longer than the near windows
        for gap, span in ((BLINK_GAP_S, BLINK_PRE_POST_S), (BLINK_FAR_FROM_S, BLINK_FAR_TO_S)):
            refs = [r for r in (reference(ti, -gap, -span), reference(ti, gap, span)) if r is not None]
            if refs and ear[i] < rho * min(refs):
                core[i] = True
                break
    return pad_blink_cores(t, core)


def pad_blink_cores(t, core) -> np.ndarray:
    """Extends the closed-eye frames `core` BLINK_PAD_BEFORE_S earlier and BLINK_PAD_AFTER_S later."""
    t = np.asarray(t, float)
    tc = t[core]
    if not len(tc):
        return np.asarray(core, bool).copy()
    j = np.searchsorted(tc, t - BLINK_PAD_AFTER_S, "left")  # first core not older than the "after" pad
    return (j < len(tc)) & (tc[np.minimum(j, len(tc) - 1)] <= t + BLINK_PAD_BEFORE_S)


def eye_aspect_ratio(p: np.ndarray) -> float:
    """p: (6, 2) points ordered corner, upper, upper, corner, lower, lower."""
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(vertical / (2.0 * np.linalg.norm(p[0] - p[3])))


def iris_position(left_corner: np.ndarray, right_corner: np.ndarray, iris: np.ndarray):
    """Iris centre in the eye's own frame: u along the corner axis (+ = image right),
    v perpendicular (+ = image down), both in units of eye width. Invariant to scale, roll
    and translation of the eye."""
    axis = right_corner - left_corner
    width = np.linalg.norm(axis)
    ex = axis / width
    ey = np.array([-ex[1], ex[0]])
    d = iris - (left_corner + right_corner) / 2
    return float(d @ ex / width), float(d @ ey / width)


def head_pose_features(pose: np.ndarray) -> np.ndarray:
    """Two wrap-free pose features from MediaPipe's 4x4 face transform: x and y components of the
    head's forward axis (~yaw, ~pitch). Roll and translation were tried and did not improve the
    validation error on recorded sessions (see git history, step 7)."""
    return pose[:2, 2].copy()


def _along(P: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return ((P - origin) * direction).sum(-1)


def axis_features(points: np.ndarray, pose: np.ndarray, ear: np.ndarray) -> dict[str, np.ndarray]:
    """Variables of X_NAMES / Y_NAMES that the 6-feature vector does not hold, for N frames at once.

    points (N, 478, >=2) pixels; pose (N, 4, 4); ear (N,) the mean EAR already logged with the frame.
    Returns ear_R, ear_L (EAR per eye), iris_to_upper / iris_to_lower (iris to the lids, in eye widths,
    mean of the two eyes) and tan_gaze_x / tan_gaze_y (tan of head angle + eye angle, F3).
    Frame by frame: a row never depends on another, so it works live as well as offline."""
    xy = np.asarray(points, float)[:, :, :2]
    R = np.asarray(pose, float)[:, :3, :3]
    out: dict[str, np.ndarray] = {"ear": np.asarray(ear, float)}
    to_upper, to_lower, u_d, v_d = [], [], [], []
    for side in ("right", "left"):
        a, b = EYE_CORNERS[side]
        axis = xy[:, b] - xy[:, a]
        width = np.linalg.norm(axis, axis=1)
        ex = axis / width[:, None]
        ey = np.stack([-ex[:, 1], ex[:, 0]], axis=1)
        mid = (xy[:, a] + xy[:, b]) / 2
        e = list(EYE_EAR[side])
        v_up, v_lo = _along(xy[:, e[1:3]].mean(1), mid, ey), _along(xy[:, e[4:6]].mean(1), mid, ey)
        iris = xy[:, IRIS_CENTER[side]]
        u_i, v_i = _along(iris, mid, ex), _along(iris, mid, ey)
        ring = xy[:, list(IRIS_RING[side])] - mid[:, None]
        diameter = np.ptp((ring * ex[:, None]).sum(-1), axis=1)  # horizontal extent of the iris contour, px
        q = xy[:, e]
        out["ear_R" if side == "right" else "ear_L"] = (np.linalg.norm(q[:, 1] - q[:, 5], axis=1)
                                                        + np.linalg.norm(q[:, 2] - q[:, 4], axis=1)) / (2 * np.linalg.norm(q[:, 0] - q[:, 3], axis=1))
        to_upper.append((v_i - v_up) / width), to_lower.append((v_lo - v_i) / width)
        u_d.append(u_i / diameter), v_d.append(v_i / diameter)
    out["iris_to_upper"], out["iris_to_lower"] = np.mean(to_upper, axis=0), np.mean(to_lower, axis=0)
    ratio = R_IRIS_MM / R_GLOBE_MM
    alpha = np.arcsin(np.clip(np.mean(u_d, axis=0) * ratio, -0.95, 0.95))  # eye angle in the head, + = image right
    beta = np.arcsin(np.clip(np.mean(v_d, axis=0) * ratio, -0.95, 0.95))   # + = image down
    yaw = np.arctan2(R[:, 0, 2], R[:, 2, 2])
    pitch = np.arctan2(R[:, 1, 2], np.hypot(R[:, 0, 2], R[:, 2, 2]))
    out["tan_gaze_x"], out["tan_gaze_y"] = np.tan(yaw + alpha), np.tan(pitch - beta)
    return out


def extract_features(points: np.ndarray, pose: np.ndarray) -> Features:
    """points: (478, >=2) landmarks in pixels (square pixels). pose: (4, 4)."""
    xy = points[:, :2].astype(float)
    uv, ears = [], []
    for side in ("right", "left"):
        a, b = EYE_CORNERS[side]
        uv.extend(iris_position(xy[a], xy[b], xy[IRIS_CENTER[side]]))
        ears.append(eye_aspect_ratio(xy[list(EYE_EAR[side])]))
    ear = float(np.mean(ears))
    widths = [np.linalg.norm(xy[b] - xy[a]) for a, b in (EYE_CORNERS["right"], EYE_CORNERS["left"])]
    extra = np.array([pose[1, 0], *pose[:3, 3], *widths, ear])  # pose[1, 0]: old roll proxy
    return Features(np.concatenate([uv, head_pose_features(pose)]), ear, extra)
