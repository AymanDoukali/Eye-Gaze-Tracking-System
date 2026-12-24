"""Replay of the live corrections on recorded calibrations: do labels given while the demo runs lower the error?

    uv run python scripts/replay_corrections.py            # the three development sessions, ~1 min

Two situations, each scored on targets that never served (median 2D error per target, px):
  stale  the model of another day, 3 refreshes of 6 dots taken from the target day (= 3 checkpoints)
  fresh  the calibration of the day (minus the dots and the test targets), 1 refresh of 6 dots
Variants: live map with a prior of 40 or 80 px, and `ridge`: the regressors retrained on calibration + labels (x10) at each checkpoint.
Rule, fixed before the first run: `ridge` is adopted only if it beats the map alone on the 3 stale days; the chain adopted must gain on
the 3 stale days and cost no more than 3 px on a fresh calibration.
Read on 2026-12-25 (--reps 24), days 194956 / 230614 / 211650:
  stale, 3 refreshes   104/108/115 -> 75/79/71 with the map (prior 40). `ridge` 65/75/73: not better on every day, not adopted.
  fresh, 1 refresh     regressors alone 68/83/64, both maps 74/72/62: better on average, but +6 on 194956 (the rule said 3).
                       Without the calibration map 72/79/65: it does not meet the rule either, so the calibration map stays.
"""
import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "2")  # one process per session: they must not fight for the cores

import numpy as np
import pandas as pd

from gazetrack import axis_model
from gazetrack.axis_model import CONFIGS, PerAxisModel
from gazetrack.bench import Dataset, attach_unistudent, load_dataset, ridge
from gazetrack.config import DATA_DIR, PURGE_S
from gazetrack.protocol import refresh_targets
from gazetrack.regressors import ResidualMap
from gazetrack.session import grouped_folds

SESSIONS = ("20261220-194956", "20261223-230614", "20261224-211650")
CFG = "unistudent"
PER_REFRESH, WEIGHT = 6, 10.0


def load(stamp, user):
    path = DATA_DIR / user / f"calibration-{stamp}.npz"
    ds = load_dataset(path)
    attach_unistudent(ds, path)
    return ds


def rows(ds, m):
    return Dataset({k: v[m] for k, v in ds.feat.items()}, ds.y[m], ds.t[m], ds.group[m], ds.kind[m], ds.screen)


def score(pred, ds):
    error = pd.DataFrame(np.clip(pred, 0, ds.screen - 1) - ds.y).groupby(ds.group).median().to_numpy()
    return float(np.median(np.hypot(*error.T)))


def per_group(pred, ds, ids):
    """(base, target) of each label: medians over its frames."""
    return [(np.median(pred[ds.group == g], axis=0), ds.y[ds.group == g][0]) for g in ids]


def retrained(cal, lab, test):
    """Regressors on calibration + labels (weight x10), both maps from out-of-fold residuals. Returns the predictions on `test`."""
    group, t = np.r_[cal.group, lab.group + 10**7], np.r_[cal.t, lab.t + 1e6]
    Y, w = np.vstack([cal.y, lab.y]), np.r_[np.ones(len(cal.t)), np.full(len(lab.t), WEIGHT)]
    oof, out = np.zeros(Y.shape), np.zeros(test.y.shape)
    for a in (0, 1):
        names = CONFIGS[CFG].names(a)
        X = np.vstack([cal.X(names), lab.X(names)])

        def fit(i, X=X, a=a):
            return ridge(1.0).fit(X[i], Y[i, a], ridge__sample_weight=w[i] / w[i].mean())
        for tr, te in grouped_folds(group, t, k=8, purge_s=PURGE_S):
            oof[te, a] = fit(tr).predict(X[te])
        out[:, a] = fit(np.arange(len(Y))).predict(test.X(names))
    m = pd.DataFrame(np.c_[oof, Y - oof]).groupby(group).median()
    new = m.index.to_numpy() >= 10**7
    m = m.to_numpy()
    cal_map = ResidualMap(cal.screen, m[~new, :2], m[~new, 2:])
    live = ResidualMap(cal.screen, m[new, :2], m[new, 2:] - cal_map(m[new, :2]))
    return out + cal_map(out) + live(out)


def replay(target, user, reps):
    warnings.simplefilter("ignore")
    data = {s: load(s, user) for s in SESSIONS}
    D, rng, out = data[target], np.random.default_rng(0), []
    fix = np.unique(D.group[D.kind == "fixation"])
    where = {g: D.y[D.group == g][0] for g in fix}

    def refreshes(model, pool, n, weak, seed):
        """n x 6 dots of the pool, chosen as the demo does (`weak`) or only far from each other. The model learns nothing here."""
        left, sets = list(pool), []
        for i in range(n):
            seen = np.array(model.seen)
            if not weak:
                seen[:, 2] = 1.0
            dots = refresh_targets(D.screen, seen, PER_REFRESH, seed + i, [where[g] for g in left])
            ids = [next(g for g in left if np.allclose(where[g], (d.x, d.y))) for d in dots]
            sets.append(ids)
            left = [g for g in left if g not in ids]
        return sets

    def learn(model, test, base_all, sets, case, name, prior):
        axis_model.LIVE_PRIOR_PX = prior
        model.clear_labels()
        bt = model.base_rows(test.feat)
        out.append((target, case, name, 0, score(model.corrected(bt), test)))
        for k, ids in enumerate(sets, 1):
            for b, y in per_group(base_all, D, ids):
                model.add_label(b, y)
            out.append((target, case, name, k, score(model.corrected(bt), test)))

    for o in SESSIONS:  # stale
        if o == target:
            continue
        model = PerAxisModel(D.screen, CFG, CFG).fit_dataset(data[o])
        base_all = model.base_rows(D.feat)
        for r in range(reps):
            pool = rng.choice(fix, 3 * PER_REFRESH, replace=False)
            test = rows(D, ~np.isin(D.group, pool))
            sets = refreshes(model, pool, 3, True, r)
            learn(model, test, base_all, sets, "stale", "map 40", 40.0)
            learn(model, test, base_all, sets, "stale", "map 80", 80.0)
            learn(model, test, base_all, refreshes(model, pool, 3, False, r), "stale", "map 40, spread only", 40.0)
            keep, model.cal_map = model.cal_map, ResidualMap(D.screen, [], [])
            learn(model, test, base_all, sets, "stale", "live map only", 40.0)
            model.cal_map = keep
            for k in (1, 2, 3):
                lab = rows(D, np.isin(D.group, np.concatenate(sets[:k])))
                out.append((target, "stale", "ridge", k, score(retrained(data[o], lab, test), test)))
    ids = np.unique(D.group)
    for r in range(reps):  # fresh
        pool = rng.choice(fix, PER_REFRESH, replace=False)
        test_ids = rng.choice(np.setdiff1d(ids, pool), 12, replace=False)
        test, cal = rows(D, np.isin(D.group, test_ids)), rows(D, ~np.isin(D.group, np.r_[test_ids, pool]))
        model = PerAxisModel(D.screen, CFG, CFG).fit_dataset(cal)
        out.append((target, "fresh", "regressors alone", 0, score(model.base_rows(test.feat), test)))
        for name, prior in (("map 40", 40.0), ("map 80", 80.0)):
            learn(model, test, model.base_rows(D.feat), [list(pool)], "fresh", name, prior)
        model.cal_map = ResidualMap(D.screen, [], [])
        learn(model, test, model.base_rows(D.feat), [list(pool)], "fresh", "live map only", 40.0)
        out.append((target, "fresh", "ridge", 1, score(retrained(cal, rows(D, np.isin(D.group, pool)), test), test)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="ayman")
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    with ProcessPoolExecutor(3) as pool:
        out = [row for part in pool.map(replay, SESSIONS, [args.user] * 3, [args.reps] * 3) for row in part]
    t = pd.DataFrame(out, columns=["day", "case", "variant", "refreshes", "px"])
    print(t.pivot_table(index=["case", "variant", "refreshes"], columns="day", values="px").round(0).to_string())


if __name__ == "__main__":
    main()
