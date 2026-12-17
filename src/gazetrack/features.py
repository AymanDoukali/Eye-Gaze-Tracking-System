"""Pure functions turning FaceMesh landmarks + head pose into a gaze feature vector."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gazetrack.config import EAR_BLINK_THRESHOLD, EYE_CORNERS, EYE_EAR, IRIS_CENTER

FEATURE_NAMES = (
    "iris_u_right", "iris_v_right", "iris_u_left", "iris_v_left", "head_fwd_x", "head_fwd_y",
)
# Logged with every calibration frame for offline analysis, never fed to the model.
EXTRA_NAMES = ("head_roll", "head_tx", "head_ty", "head_tz", "eye_w_right_px", "eye_w_left_px", "ear")


@dataclass
class Features:
    vector: np.ndarray  # (6,) input of the gaze model
    ear: float          # mean eye aspect ratio, used for blink rejection only
    extra: np.ndarray = field(default_factory=lambda: np.zeros(len(EXTRA_NAMES)))  # see EXTRA_NAMES

    @property
    def blinking(self) -> bool:
        return self.ear < EAR_BLINK_THRESHOLD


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
