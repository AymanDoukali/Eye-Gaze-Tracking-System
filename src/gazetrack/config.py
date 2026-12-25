"""Settings of the package, read from config.yaml (repo root, or the file in $GAZETRACK_CONFIG).

The values are exposed as module constants so the rest of the code imports them by name."""
import os
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(os.environ.get("GAZETRACK_CONFIG", ROOT / "config.yaml"))
_c = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _tuple(x):
    return tuple(_tuple(v) for v in x) if isinstance(x, list) else x


DATA_DIR = ROOT / _c["paths"]["data_dir"]
MODEL_TASK_PATH = ROOT / _c["paths"]["model_task"]
MODEL_TASK_URL = _c["paths"]["model_url"]
MLFLOW_URI = f"sqlite:///{ROOT / _c['paths']['mlflow_db']}"
MLFLOW_EXPERIMENT = _c["mlflow"]["experiment"]

CAMERA_SIZE = _tuple(_c["camera"]["size"])
MIN_CAMERA_FPS = _c["camera"]["min_fps"]
CAMERA_OFFSET_MM = _tuple(_c["camera"]["offset_mm"])
CAMERA_HFOV_DEG = _c["camera"]["hfov_deg"]
CAMERA_TUNE = _tuple(_c["camera"]["tune"])

EYE_CORNERS = {k: _tuple(v) for k, v in _c["landmarks"]["eye_corners"].items()}
IRIS_CENTER = dict(_c["landmarks"]["iris_center"])
IRIS_RING = {k: _tuple(v) for k, v in _c["landmarks"]["iris_ring"].items()}
EYE_EAR = {k: _tuple(v) for k, v in _c["landmarks"]["eye_ear"].items()}

BLINK_RATIO = _c["blink"]["ratio"]
BLINK_WINDOW_S = _c["blink"]["window_s"]
BLINK_MIN_SAMPLES = _c["blink"]["min_samples"]
BLINK_FALLBACK_EAR = _c["blink"]["fallback_ear"]
BLINK_RHO = _c["blink"]["rho_default"]
BLINK_PRE_POST_S = _c["blink"]["pre_post_s"]
BLINK_GAP_S = _c["blink"]["gap_s"]
BLINK_FAR_FROM_S = _c["blink"]["far_from_s"]
BLINK_FAR_TO_S = _c["blink"]["far_to_s"]
BLINK_PAD_BEFORE_S = _c["blink"]["pad_before_s"]
BLINK_PAD_AFTER_S = _c["blink"]["pad_after_s"]

PROTO = _c["protocol"]  # read by name in gazetrack.protocol
LAG_PRIOR_S = PROTO["lag_prior_s"]

FILTER_KIND = _c["filter"]["kind"]
FILTER_THRESHOLD = _c["filter"]["threshold"]
FILTER_MEMORY = _c["filter"]["memory"]
FILTER_NOISE_PX = _tuple(_c["filter"]["noise_px"])
FILTER_MIN_CUTOFF = _c["filter"]["min_cutoff"]
FILTER_BETA = _c["filter"]["beta"]

ALPHAS = _tuple(_c["model"]["alphas"])
MODEL_KIND = _c["model"]["continuous_kind"]
MLP_HIDDEN = _tuple(_c["model"]["mlp_hidden"])
MLP_ALPHA = _c["model"]["mlp_alpha"]
USE_HISTORY = _c["model"]["use_history"]
ELLIPSE_QUANTILE = _c["model"]["ellipse_quantile"]

GRID = _tuple(_c["calibration"]["grid"])
MARGIN = _c["calibration"]["margin"]
VALIDATION_POINTS = _tuple(_c["calibration"]["validation_points"])
MIN_FRAMES = _c["calibration"]["min_frames"]
Z_MAX = _c["calibration"]["z_max"]

_k = _c["continuous"]
DURATION_S = _k["duration_s"]
LEAD_IN_S = _k["lead_in_s"]
PATH_AMP = _k["path_amp"]
PATH_FX = _k["path_fx"]
PATH_RATIO = _k["path_ratio"]
LAGS_S = tuple(float(x) for x in np.arange(_k["lags_s"]["start"], _k["lags_s"]["stop"] + 1e-9, _k["lags_s"]["step"]))
BLOCKS = _k["blocks"]
PURGE_S = _k["purge_s"]

_d = _c["demo"]
WINDOW_NAME = _d["window"]
WARN_PCT = _d["warn_pct"]

SMOOTHING_WINDOWS = _tuple(_c["report"]["smoothing_windows"])
EDGE = _c["report"]["edge"]
