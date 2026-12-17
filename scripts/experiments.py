"""Compare feature sets on recorded calibration sessions, one MLflow run per (session, variant).

    uv run python scripts/experiments.py
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

Metric = leave-one-point-out error over all 25 targets of a session (px), best (degree, alpha).
Sessions recorded with the old 10-feature layout are cut to the 6 first columns (same meaning).
"""
import glob
from itertools import product

import mlflow
import numpy as np
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from gazetrack.config import MLFLOW_EXPERIMENT, MLFLOW_URI, ROOT
from gazetrack.model import ALPHAS, DEGREES, build_pipeline

N_FEATURES = 6  # iris u,v right, u,v left, head forward x,y
VARIANTS = {
    "iris": lambda X: X[:, :4],
    "iris+head": lambda X: X[:, :6],
    "iris_avg+head": lambda X: np.c_[(X[:, 0] + X[:, 2]) / 2, (X[:, 1] + X[:, 3]) / 2, X[:, 4:6]],
}


def loo_errors(X, Y, screen, degree, alpha):
    pred = cross_val_predict(build_pipeline(degree, alpha), X, Y / screen, cv=LeaveOneOut())
    return np.linalg.norm((pred - Y / screen) * screen, axis=1)


def main():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    for path in sorted(glob.glob(str(ROOT / "data" / "calibration-*.npz"))):
        d = np.load(path)
        X = np.vstack([d["X_train"], d["X_val"]])[:, :N_FEATURES]
        Y = np.vstack([d["train_targets"], d["val_targets"]])
        screen = np.array(d["screen_size"], float)
        session = path.split("calibration-")[-1].removesuffix(".npz")
        for name, select in VARIANTS.items():
            Xv = select(X)
            err, degree, alpha = min(
                ((loo_errors(Xv, Y, screen, g, a), g, a) for g, a in product(DEGREES, ALPHAS)),
                key=lambda r: np.median(r[0]),
            )
            with mlflow.start_run(run_name=f"{session}/{name}", tags={"source": "offline"}):
                mlflow.log_params({"session": session, "features": name, "n_features": Xv.shape[1],
                                   "degree": degree, "alpha": alpha, "n_points": len(Xv)})
                mlflow.log_metrics({"loo_median_px": float(np.median(err)),
                                    "loo_mean_px": float(err.mean()),
                                    "loo_p90_px": float(np.percentile(err, 90))})
            print(f"{session} {name:14s} median {np.median(err):4.0f}px mean {err.mean():4.0f}px "
                  f"(deg {degree}, alpha {alpha})", flush=True)


if __name__ == "__main__":
    main()
