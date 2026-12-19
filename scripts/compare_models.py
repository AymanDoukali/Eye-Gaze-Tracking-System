"""Train, tune and compare gaze models on every recorded calibration (data/calibration-*.npz).

Models
  ridge                 current model: standardised features -> Ridge
  ridge_oeil_virtuel    Ridge on (mean of both irises, head): one "virtual eye"
  tete_plus_yeux_mlp    additive ensemble: Ridge on the head + MLP fusing both eyes into a
                        virtual eye; the head points at a region, the eyes move inside it
  mlp                   MLP on all 6 features
  gp                    Gaussian process, kernel linear + RBF (ARD) + noise; predicts an uncertainty
  xy_ridge, xy_mlp      two independent models, one for x and one for y, each tuned on its own axis
  xy_*_diag             same, with x fed only the horizontal features (iris u, head x) and y only the
                        vertical ones (iris v, head y)

Evaluations. Hyper-parameters are always tuned by an inner purged group CV on the training data
only (nested): no test sample ever influences a choice.
  A  new session   train on the other sessions, test on this one (no calibration)
  B1 calibration   held-out time blocks of a session, trained on its other blocks
  B2 + history     same, with every other session added to the training data
  F  fixations     the 5 fixation points of continuous sessions (regime of use), trained on the
                   whole pursuit (F1) or on the pursuit + every other session (F2)
  C  new posture   pooled data, train on one half of the head yaw range, test on the other half
Distribution: error ellipse = covariance of the out-of-fold residuals (GP: its own predictive std);
we report how often the truth falls inside the 50 % and 90 % ellipses, and the 90 % ellipse area.

    uv run python scripts/compare_models.py              # every model (~15-30 min on 8 cores)
    uv run python scripts/compare_models.py ridge gp     # chosen models
    uv run python scripts/compare_models.py xy_ridge xy_mlp ridge mlp   # x/y separate models vs joint ones
"""
import glob
import os
import sys
import time
import warnings
from collections import Counter
from datetime import datetime

os.environ["PYTHONWARNINGS"] = "ignore"  # joblib workers do not inherit warning filters
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, ParameterGrid, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from gazetrack.config import BLOCKS, DATA_DIR, MLFLOW_EXPERIMENT, MLFLOW_URI, PURGE_S
from gazetrack.report import _cont_data, load_session
from gazetrack.session import SWEEP_KINDS, is_schema3, labelled_frames, load_session3

Q50, Q90 = -2 * np.log(0.5), -2 * np.log(0.1)  # chi-square(2 dof) quantiles of the 50 % / 90 % ellipses


# ---------------------------------------------------------------- models
def virtual_eye(X):
    return np.c_[(X[:, 0] + X[:, 2]) / 2, (X[:, 1] + X[:, 3]) / 2, X[:, 4:6]]


class HeadEyeAdditive(RegressorMixin, BaseEstimator):
    """gaze = ridge(head) + mlp(both irises), fitted by backfitting."""

    def __init__(self, hidden=(16,), alpha=1.0, head_alpha=1.0, n_iter=4):
        self.hidden, self.alpha, self.head_alpha, self.n_iter = hidden, alpha, head_alpha, n_iter

    def fit(self, X, Y):
        self.sc_ = StandardScaler().fit(X)
        Z = self.sc_.transform(X)
        self.head_ = Ridge(alpha=self.head_alpha)
        self.eyes_ = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, solver="lbfgs", max_iter=1000, random_state=0)
        eye_part = np.zeros_like(Y)
        for _ in range(self.n_iter):
            self.head_.fit(Z[:, 4:], Y - eye_part)
            self.eyes_.fit(Z[:, :4], Y - self.head_.predict(Z[:, 4:]))
            eye_part = self.eyes_.predict(Z[:, :4])
        return self

    def predict(self, X):
        Z = self.sc_.transform(X)
        return self.head_.predict(Z[:, 4:]) + self.eyes_.predict(Z[:, :4])


class SubsampledGP(RegressorMixin, BaseEstimator):
    """GP regression; kernel hyper-parameters by marginal likelihood (its own optimisation)."""

    def __init__(self, max_points=800):
        self.max_points = max_points

    def fit(self, X, Y):
        self.sc_ = StandardScaler().fit(X)
        keep = slice(None, None, max(1, len(X) // self.max_points))  # neighbouring frames are near-duplicates
        kernel = ConstantKernel() * RBF(np.ones(X.shape[1]), (1e-2, 1e3)) + DotProduct(1.0) + WhiteKernel(1e-2)
        self.gp_ = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)
        self.gp_.fit(self.sc_.transform(X)[keep], Y[keep])
        return self

    def predict(self, X, return_std=False):
        return self.gp_.predict(self.sc_.transform(X), return_std=return_std)


class PerAxis(RegressorMixin, BaseEstimator):
    """One independent model per screen axis, each on its own feature columns."""

    def __init__(self, est_x=None, est_y=None, cols_x=None, cols_y=None):
        self.est_x, self.est_y, self.cols_x, self.cols_y = est_x, est_y, cols_x, cols_y

    def fit(self, X, Y):
        self.fx_ = clone(self.est_x).fit(X[:, self.cols_x], Y[:, 0])
        self.fy_ = clone(self.est_y).fit(X[:, self.cols_y], Y[:, 1])
        return self

    def predict(self, X):
        return np.c_[self.fx_.predict(X[:, self.cols_x]), self.fy_.predict(X[:, self.cols_y])]


ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
RIDGE_1D = (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS})
MLP_1D = (make_pipeline(StandardScaler(), MLPRegressor(solver="lbfgs", max_iter=1000, random_state=0)),
          {"mlpregressor__hidden_layer_sizes": [(8,), (32,)], "mlpregressor__alpha": [1.0, 10.0, 100.0]})
ALL, X_ONLY, Y_ONLY = [0, 1, 2, 3, 4, 5], [0, 2, 4], [1, 3, 5]  # features: iris u,v right, u,v left, head x,y


def per_axis(kind, cols_x, cols_y):
    """A model entry whose x and y models are tuned separately (own hyper-parameters, own features)."""
    return {"x": (*kind, cols_x), "y": (*kind, cols_y)}


MODELS = {
    "ridge": (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS}),
    "ridge_oeil_virtuel": (make_pipeline(FunctionTransformer(virtual_eye), StandardScaler(), Ridge()),
                           {"ridge__alpha": ALPHAS}),
    "tete_plus_yeux_mlp": (HeadEyeAdditive(), {"hidden": [(8,), (16,)], "alpha": [1.0, 10.0, 100.0]}),
    "mlp": (make_pipeline(StandardScaler(), MLPRegressor(solver="lbfgs", max_iter=1000, random_state=0)),
            {"mlpregressor__hidden_layer_sizes": [(8,), (32,), (32, 16)], "mlpregressor__alpha": [0.1, 10.0, 100.0]}),
    "gp": (SubsampledGP(), {}),
    # x and y predicted by two independent models, each tuned on its own axis
    "xy_ridge": per_axis(RIDGE_1D, ALL, ALL),
    "xy_ridge_diag": per_axis(RIDGE_1D, X_ONLY, Y_ONLY),  # x only from horizontal features, y from vertical
    "xy_mlp": per_axis(MLP_1D, ALL, ALL),
    "xy_mlp_diag": per_axis(MLP_1D, X_ONLY, Y_ONLY),
}


# ---------------------------------------------------------------- data
def load_all():
    """Every sample of every session: features, target (px), session, group (point or time block), time."""
    X, Y, sess, grp, t, names, fix = [], [], [], [], [], [], {}
    screens = set()
    for k, path in enumerate(sorted(glob.glob(str(DATA_DIR / "calibration-*.npz")))):
        s = load_session3(path) if is_schema3(path) else load_session(path)
        screens.add(tuple(s["S"]))
        names.append(s["name"])
        if is_schema3(path):  # train frames of accepted trials; the validation trials are the "fixations" of F
            lf = labelled_frames(s)
            tr, va = lf["usable"] & (lf["split"] == "train"), lf["usable"] & (lf["split"] == "val")
            tt, g = lf["t"][tr], lf["trial"][tr].copy()
            for j, kind_ in enumerate(SWEEP_KINDS):
                pur = lf["kind"][tr] == kind_
                if pur.any():
                    g[pur] = 100000 * (j + 1) + ((tt[pur] - tt[pur].min()) // 8).astype(int)
            X.append(lf["X"][tr]), Y.append(lf["Y"][tr]), t.append(tt), grp.append(g)
            ids = np.unique(lf["trial"][va])
            fix[k] = (np.array([np.median(lf["X"][va & (lf["trial"] == i)], axis=0) for i in ids]),
                      np.array([lf["Y"][va & (lf["trial"] == i)][0] for i in ids]))
        elif s["mode"] == "continuous":
            tt, Xf, Yf = _cont_data(s)
            edges = np.linspace(tt.min(), tt.max() + 1e-9, BLOCKS + 1)
            X.append(Xf[:, :6]), Y.append(Yf), t.append(tt), grp.append(np.digitize(tt, edges[1:-1]))
            fix[k] = (s["val_X"][:, :6], s["val_Y"])
        elif s["raw"] is not None:  # discrete session with frames: the frames the model used
            kept = s["raw"]["kept"]
            X.append(np.vstack([f[:, :6] for f in kept]))
            Y.append(np.vstack([np.tile(s["Y"][i], (len(f), 1)) for i, f in enumerate(kept)]))
            grp.append(np.concatenate([np.full(len(f), i) for i, f in enumerate(kept)]))
            t.append(np.full(len(grp[-1]), np.nan))
        else:  # old discrete session: one aggregated sample per point
            X.append(s["X"]), Y.append(s["Y"]), grp.append(np.arange(len(s["Y"]))), t.append(np.full(len(s["Y"]), np.nan))
        sess.append(np.full(len(X[-1]), k))
    assert len(screens) == 1, f"sessions recorded on different screens: {screens}"
    cat = np.concatenate
    return cat(X), cat(Y), cat(sess), cat(grp), cat(t), names, fix, np.array(screens.pop(), float)


X, Y, SESS, GRP, T, NAMES, FIX, S = load_all()
YN = Y / S  # models learn normalised targets; errors are reported in pixels


def purged_folds(idx, n_splits, seed=0):
    """Folds over the samples `idx` (positions returned relative to idx): whole groups are held out;
    training frames of the same continuous session within PURGE_S of a held-out group are dropped."""
    s, g, t = SESS[idx], GRP[idx], T[idx]
    keys = np.unique(np.c_[s, g], axis=0)
    keys = keys[np.random.default_rng(seed).permutation(len(keys))]
    out = []
    for f in range(min(n_splits, len(keys))):
        test, train = np.zeros(len(idx), bool), np.ones(len(idx), bool)
        for ks, kg in keys[f::n_splits]:
            m = (s == ks) & (g == kg)
            test |= m
            if not np.isnan(t[m]).all():
                train &= ~((s == ks) & (t >= t[m].min() - PURGE_S) & (t <= t[m].max() + PURGE_S))
        train &= ~test
        assert train.any() and not (train & test).any()
        out.append((np.flatnonzero(train), np.flatnonzero(test)))
    return out


def px_err(yt, yp):
    return np.linalg.norm((yt - yp) * S, axis=1)


SCORER = make_scorer(lambda yt, yp: px_err(yt, yp).mean(), greater_is_better=False)


def tune_axes(spec, idx, folds):
    """One search per screen axis, each scored on that axis alone. Returns (PerAxis estimator, params)."""
    searches = [GridSearchCV(base, grid, cv=folds, n_jobs=-1,
                             scoring=make_scorer(lambda yt, yp, j=j: np.abs(yt - yp).mean() * S[j],
                                                 greater_is_better=False)).fit(X[idx][:, cols], YN[idx][:, j])
                for j, (base, grid, cols) in enumerate(spec.values())]
    est = PerAxis(searches[0].best_estimator_, searches[1].best_estimator_, spec["x"][2], spec["y"][2])
    return est.fit(X[idx], YN[idx]), {"x": searches[0].best_params_, "y": searches[1].best_params_}


def tune(name, idx, with_cov=True):
    """Best model of family `name` for training samples idx (inner purged 5-fold CV), refitted on idx.
    Returns (estimator, params, residual covariance in px or None)."""
    spec = MODELS[name]
    folds = purged_folds(idx, 5)
    if isinstance(spec, dict):
        est, params = tune_axes(spec, idx, folds)
    elif len(ParameterGrid(spec[1])) > 1:
        search = GridSearchCV(spec[0], spec[1], scoring=SCORER, cv=folds, n_jobs=-1).fit(X[idx], YN[idx])
        est, params = search.best_estimator_, search.best_params_
    else:
        est, params = clone(spec[0]).fit(X[idx], YN[idx]), {}
    cov = None
    if with_cov and name != "gp":
        oof = cross_val_predict(clone(est), X[idx], YN[idx], cv=folds, n_jobs=-1)
        cov = np.cov(((oof - YN[idx]) * S).T)
    return est, params, cov


def coverage(est, cov, Xte, Yte):
    """Share of test points inside the 50 % / 90 % ellipses, and the 90 % ellipse area (% of screen)."""
    if cov is None:  # GP: per-point predictive std, axes independent
        pred, std = est.predict(Xte, return_std=True)
        var = (std * S) ** 2
        r = (pred - Yte / S) * S
        d2 = (r**2 / var).sum(axis=1)
        area = np.median(np.pi * Q90 * np.sqrt(var.prod(axis=1)))
    else:
        r = (est.predict(Xte) - Yte / S) * S
        d2 = np.einsum("ij,jk,ik->i", r, np.linalg.inv(cov), r)
        area = np.pi * Q90 * np.sqrt(np.linalg.det(cov))
    return float((d2 <= Q50).mean()), float((d2 <= Q90).mean()), float(area / S.prod() * 100)


# ---------------------------------------------------------------- evaluations
def evaluate(name):
    res = {"A": {}, "B1": {}, "B2": {}, "F1": [], "F2": [], "C": [], "cov": [], "params": []}
    sessions = np.unique(SESS)
    for k in sessions:  # A: new session
        tr, te = np.flatnonzero(SESS != k), np.flatnonzero(SESS == k)
        est, params, _ = tune(name, tr, with_cov=False)
        res["A"][k] = px_err(YN[te], est.predict(X[te]))
        res["params"].append(params)
    for k in sessions:  # B: calibration blocks of sessions with frames
        own = np.flatnonzero(SESS == k)
        if len(own) < 100:
            continue
        others = np.flatnonzero(SESS != k)
        e1, e2 = [], []
        for tr, te in purged_folds(own, 4, seed=1):
            for train, out in ((own[tr], e1), (np.r_[others, own[tr]], e2)):
                est, params, cov = tune(name, train, with_cov=out is e2)
                out.append(px_err(YN[own[te]], est.predict(X[own[te]])))
                res["params"].append(params)
            res["cov"].append(coverage(est, cov, X[own[te]], Y[own[te]]))
        res["B1"][k], res["B2"][k] = np.concatenate(e1), np.concatenate(e2)
    for k, (Xf, Yf) in FIX.items():  # F: fixation points, never trained on
        for train, key in ((np.flatnonzero(SESS == k), "F1"), (np.arange(len(X)), "F2")):
            est, params, _ = tune(name, train, with_cov=False)
            res[key].append(px_err(Yf / S, est.predict(Xf)))
            res["params"].append(params)
    lo = X[:, 4] < np.median(X[:, 4])  # C: unseen head yaw range
    for tr, te in ((lo, ~lo), (~lo, lo)):
        est, params, _ = tune(name, np.flatnonzero(tr), with_cov=False)
        res["C"].append(float(np.median(px_err(YN[te], est.predict(X[te])))))
        res["params"].append(params)
    return res


def summary(res):
    med = lambda d: float(np.mean([np.median(v) for v in d.values()]))
    cov = np.array(res["cov"])
    return {"A_new_session_px": med(res["A"]), "B1_calib_px": med(res["B1"]), "B2_calib_history_px": med(res["B2"]),
            "F1_fix_px": float(np.median(np.concatenate(res["F1"]))),
            "F2_fix_history_px": float(np.median(np.concatenate(res["F2"]))),
            "C_new_posture_px": float(np.mean(res["C"])),
            "cover50": float(cov[:, 0].mean()), "cover90": float(cov[:, 1].mean()), "area90_pct": float(cov[:, 2].mean())}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{len(X)} samples, sessions: " + ", ".join(f"{n} ({(SESS == k).sum()})" for k, n in enumerate(NAMES)), flush=True)
    results, sums = {}, {}
    for name in sys.argv[1:] or MODELS:
        t0 = time.time()
        results[name] = evaluate(name)
        sums[name] = summary(results[name])
        print(f"{name:20s} " + " ".join(f"{k}={v:.0f}" if k.endswith("px") else f"{k}={v:.2f}"
                                        for k, v in sums[name].items()) + f"  ({time.time() - t0:.0f} s)", flush=True)

    md = [f"# Comparaison de modèles — {datetime.now():%Y-%m-%d %H:%M}", "",
          (f"{len(X)} échantillons, {len(NAMES)} sessions, écran {S[0]:.0f}×{S[1]:.0f} px. "
          "Hyperparamètres réglés par validation croisée imbriquée (groupes purgés) : aucune donnée de test "
          "n'influence un choix. Erreurs en px (médianes ; sessions à poids égal)."), "",
          "## Synthèse", "",
          table(["Modèle", "A nouvelle session", "B1 calibration", "B2 calibration + historique", "F1 fixations",
                 "F2 fixations + historique", "C posture inédite", "Couverture 50 % / 90 %", "Ellipse 90 % (% écran)"],
                [[n, *(f"{s[k]:.0f}" for k in ("A_new_session_px", "B1_calib_px", "B2_calib_history_px", "F1_fix_px",
                                                 "F2_fix_history_px", "C_new_posture_px")),
                  f"{s['cover50'] * 100:.0f} % / {s['cover90'] * 100:.0f} %", f"{s['area90_pct']:.1f}"]
                 for n, s in sums.items()]), "",
          "- **A** : entraînement sur les autres sessions, test sur celle-ci, sans calibration.",
          ("- **B1 / B2** : blocs de temps retenus d'une session (4 plis purgés), entraînement sur ses autres blocs, "
          "seuls (B1) ou avec toutes les autres sessions (B2)."),
          ("- **F1 / F2** : les 5 points de fixation des sessions continues (régime d'usage), entraînement sur la "
          "poursuite seule (F1) ou avec l'historique (F2)."),
          "- **C** : données regroupées, entraînement sur une moitié de la plage de rotation de la tête, test sur l'autre.",
          ("- **Couverture** : part des points tombant dans l'ellipse d'erreur à 50 % et à 90 % (idéal : 50 % et 90 %) "
          "en B2 ; ellipse = covariance des résidus hors pli (GP : son écart-type prédictif)."), "",
          "## A — nouvelle session, détail", ""]
    md.append(table(["Modèle", *NAMES], [[n, *(f"{np.median(r['A'][k]):.0f}" for k in range(len(NAMES)))]
                                         for n, r in results.items()]))
    keys = sorted(next(iter(results.values()))["B1"])
    md += ["", "## B — calibration, détail (B1 / B2)", "",
           table(["Modèle", *(NAMES[k] for k in keys)],
                 [[n, *(f"{np.median(r['B1'][k]):.0f} / {np.median(r['B2'][k]):.0f}" for k in keys)]
                  for n, r in results.items()]),
           "", "## Hyperparamètres choisis (fréquence sur tous les plis)", ""]
    for n, r in results.items():
        top = Counter(str(p) for p in r["params"]).most_common(3)
        md.append(f"- **{n}** : " + ("; ".join(f"{p} ×{c}" for p, c in top) if r["params"][0] else "noyau optimisé par vraisemblance"))
    out = DATA_DIR / f"models-{datetime.now():%Y%m%d-%H%M%S}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), f"\nSaved {out}", sep="\n")

    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        for n, s in sums.items():
            with mlflow.start_run(run_name=f"compare/{n}", tags={"source": "compare_models", "model": n}):
                mlflow.log_params({"model": n, "sessions": len(NAMES), "samples": len(X)})
                mlflow.log_metrics(s)
                mlflow.log_artifact(str(out))
    except Exception as exc:  # noqa: BLE001 - tracking is optional
        print(f"MLflow logging skipped: {exc}")


if __name__ == "__main__":
    main()
