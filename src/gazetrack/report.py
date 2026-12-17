"""Numeric report on recorded calibration sessions: model error, input noise, cross-session transfer.

`build_report(paths)` analyses the LAST session (sorted by name) and compares it with the earlier
ones. Sessions recorded before frames were kept (no `raw` key) still get the model sections.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gazetrack.calibration import kept_mask
from gazetrack.config import EAR_BLINK_THRESHOLD
from gazetrack.features import FEATURE_NAMES
from gazetrack.model import ALPHAS, GazeModel, build_pipeline

# Columns of the per-point matrix Xfull: the 6 model features, then EXTRA_NAMES.
SETS = {
    "actuel : iris + avant xy (6)": [0, 1, 2, 3, 4, 5],
    "+ roll": [0, 1, 2, 3, 4, 5, 6],
    "+ translation (tx ty tz)": [0, 1, 2, 3, 4, 5, 7, 8, 9],
    "+ roll + translation": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "iris seul (4)": [0, 1, 2, 3],
    "œil droit + tête (4)": [0, 1, 4, 5],
    "œil gauche + tête (4)": [2, 3, 4, 5],
    "tête seule (2)": [4, 5],
}
SMOOTHING_WINDOWS = (1, 3, 5, 8)  # a window needs >= 3 windows' worth of frames to be measured
EDGE = 0.12  # a target closer than this fraction of the screen to an edge is an "edge" point


# ---------------------------------------------------------------- loading
def load_session(path) -> dict:
    d = np.load(path, allow_pickle=False)
    s = {
        "name": Path(path).stem.removeprefix("calibration-"),
        "S": np.array(d["screen_size"], float),
        "X": np.vstack([d["X_train"], d["X_val"]])[:, :6],  # old sessions had 10 columns
        "Y": np.vstack([d["train_targets"], d["val_targets"]]),
        "posture": str(d["posture"]) if "posture" in d else "non renseignée",
        "settle": float(d["settle_s"]) if "settle_s" in d else 0.7,
        "cam_fps": float(d["cam_fps"]) if "cam_fps" in d else float("nan"),
        "raw": None,
    }
    if "raw" in d:
        cols = list(d["raw_cols"])
        rec, tgt, acc = d["raw"], d["raw_target"], d["raw_accepted"]
        ear_col = cols.index("ear")
        frames, kept = [], []
        for i in range(len(s["Y"])):
            fr = rec[(tgt == i) & acc]
            post = fr[(fr[:, 0] > s["settle"]) & (fr[:, ear_col] >= EAR_BLINK_THRESHOLD)]
            keep = kept_mask(post[:, 1:7]) if len(post) else np.zeros(0, bool)
            frames.append(fr)           # all frames of the accepted attempt, with t
            kept.append(post[keep][:, 1:])  # frames the model really used: 6 features + 7 extras
        s["raw"] = {"frames": frames, "kept": kept, "cols": cols, "ear_col": ear_col,
                    "n_post": [int(((f[:, 0] > s["settle"])).sum()) for f in frames],
                    "att_accepted": d["att_accepted"], "att_no_face": d["att_no_face"]}
        s["Xfull"] = np.array([np.median(k, axis=0) for k in kept])
    return s


# ---------------------------------------------------------------- model helpers
def _fit_predict(Xtr, Ytr, Xte, S, alpha):
    return build_pipeline(alpha).fit(Xtr, Ytr / S).predict(Xte) * S


def _loo(X, Y, S, alpha):
    """Per-point leave-one-out predictions (px) from per-point vectors."""
    n = len(X)
    return np.array([_fit_predict(np.delete(X, i, 0), np.delete(Y, i, 0), X[i:i + 1], S, alpha)[0]
                     for i in range(n)])


def _norm(P, Y):
    return np.linalg.norm(P - Y, axis=1)


def _stats(e):
    return float(np.median(e)), float(np.mean(e)), float(np.percentile(e, 90))


def _best_alpha(X, Y, S):
    return min(ALPHAS, key=lambda a: np.median(_norm(_loo(X, Y, S, a), Y)))


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _px(x):
    return f"{x:.0f}"


# ---------------------------------------------------------------- report
def build_report(paths) -> tuple[str, dict]:
    """Return (markdown, metrics) for the last session of `paths`."""
    sessions = [load_session(p) for p in sorted(paths, key=lambda p: Path(p).name)]
    cur, previous = sessions[-1], sessions[:-1]
    X, Y, S = cur["X"], cur["Y"], cur["S"]
    diag = float(np.hypot(*S))
    m: dict = {}
    md = [f"# Rapport de calibration {cur['name']}", ""]

    alpha = _best_alpha(X, Y, S)
    P = _loo(X, Y, S, alpha)
    e = _norm(P, Y)
    m["alpha"] = alpha
    m["loo_median_px"], m["loo_mean_px"], m["loo_p90_px"] = _stats(e)

    # 1 -- session
    md += ["## 1. Session", ""]
    rows = [["Écran", f"{S[0]:.0f}×{S[1]:.0f} px (diagonale {diag:.0f} px)"],
            ["Posture", cur["posture"]], ["Points", len(Y)],
            ["Cadence de la caméra mesurée avant la calibration",
             "non mesurée" if np.isnan(cur["cam_fps"]) else f"{cur['cam_fps']:.0f} images/s"]]
    r = cur["raw"]
    if r:
        t_all = np.concatenate([f[:, 0] for f in r["frames"]])
        n_kept = [len(k) for k in r["kept"]]
        n_post = np.array(r["n_post"])
        n_blink = sum(int((f[(f[:, 0] > cur["settle"]), r["ear_col"]] < EAR_BLINK_THRESHOLD).sum())
                      for f in r["frames"])
        dts = np.concatenate([np.diff(f[:, 0]) for f in r["frames"] if len(f) > 1])
        m["fps"] = float(1 / np.median(dts))
        m["blink_pct"] = 100 * n_blink / max(n_post.sum(), 1)
        m["mad_reject_pct"] = 100 * (1 - sum(n_kept) / max(n_post.sum() - n_blink, 1))
        rows += [["Frames enregistrées", f"{len(t_all)} (FPS médian {m['fps']:.0f})"],
                 ["Tentatives", f"{len(r['att_accepted'])} dont {int((~r['att_accepted']).sum())} refusée(s)"],
                 ["Frames sans visage", int(r["att_no_face"].sum())],
                 ["Frames gardées par point (min / médiane / max)",
                  f"{min(n_kept)} / {int(np.median(n_kept))} / {max(n_kept)}"],
                 ["Clignements (après stabilisation)", f"{m['blink_pct']:.1f} %"],
                 ["Rejetées par le filtre MAD", f"{m['mad_reject_pct']:.1f} %"]]
    md += [_table(["", ""], rows), ""]

    # 2 -- model error
    md += ["## 2. Erreur du modèle", ""]
    model = GazeModel(tuple(S)).fit(X[:20], Y[:20], np.arange(20))
    dv = _norm(model.predict(X[20:]), Y[20:])
    m["demo_median_px"], m["demo_p90_px"] = float(np.median(dv)), float(np.percentile(dv, 90))
    edge = (np.minimum(Y[:, 0], S[0] - Y[:, 0]) < EDGE * S[0]) | (np.minimum(Y[:, 1], S[1] - Y[:, 1]) < EDGE * S[1])
    m["edge_mean_px"], m["inner_mean_px"] = float(e[edge].mean()), float(e[~edge].mean())
    rows = [
        ["Comme dans la démo (20 points → 5 inconnus)", _px(np.median(dv)), _px(dv.mean()), _px(np.percentile(dv, 90)),
         f"{np.median(dv) / diag * 100:.1f} %"],
        [f"Un point à la fois sur {len(Y)} (alpha {alpha})", _px(m["loo_median_px"]), _px(m["loo_mean_px"]),
         _px(m["loo_p90_px"]), f"{m['loo_median_px'] / diag * 100:.1f} %"],
    ]
    if r:
        Pf = np.array([_fit_predict(np.vstack([r["kept"][j][:, :6] for j in range(len(Y)) if j != i]),
                                    np.vstack([np.tile(Y[j], (len(r["kept"][j]), 1)) for j in range(len(Y)) if j != i]),
                                    X[i:i + 1], S, alpha)[0] for i in range(len(Y))])
        ef = _norm(Pf, Y)
        m["frame_loo_median_px"], m["frame_loo_mean_px"], _ = _stats(ef)
        rows.append(["Idem, entraîné sur toutes les frames (pas sur les médianes)", _px(m["frame_loo_median_px"]),
                     _px(m["frame_loo_mean_px"]), _px(np.percentile(ef, 90)),
                     f"{m['frame_loo_median_px'] / diag * 100:.1f} %"])
    md += [_table(["Évaluation", "Médiane px", "Moyenne px", "p90 px", "Médiane / diagonale"], rows), "",
           (f"Erreur moyenne : axe x {np.abs(P[:, 0] - Y[:, 0]).mean():.0f} px, "
            f"axe y {np.abs(P[:, 1] - Y[:, 1]).mean():.0f} px ; "
            f"points de bord ({int(edge.sum())}) {m['edge_mean_px']:.0f} px, "
            f"points intérieurs ({int((~edge).sum())}) {m['inner_mean_px']:.0f} px."), ""]

    # 3 -- feature sets
    md += ["## 3. Jeux de features (un point à la fois, médiane et moyenne en px)", ""]
    Xf = cur.get("Xfull", X)
    rows = []
    for name, cols in SETS.items():
        if max(cols) >= Xf.shape[1]:
            continue
        ef_ = _norm(_loo(Xf[:, cols], Y, S, alpha), Y)
        rows.append([name, _px(np.median(ef_)), _px(ef_.mean())])
        m[f"set_{len(rows)}_median_px"] = float(np.median(ef_))
    md += [_table(["Features", "Médiane", "Moyenne"], rows), ""]
    if not r:
        md += ["_Session sans frames brutes : roll, translation et bruit indisponibles._", ""]

    if r:
        md += _noise_sections(cur, alpha, m)

    md += _transfer_section(cur, previous, m)
    md += ["## Réserves", "",
           "- Une session, une personne : les écarts de quelques dizaines de px entre variantes sont fragiles.",
           f"- alpha ({alpha}) est choisi sur les mêmes points que l'évaluation : légèrement optimiste.",
           "- Les points de bord sont plus durs à cause de l'extrapolation du « un point à la fois »."]
    return "\n".join(md), m


def _noise_sections(cur, alpha, m):
    r, X, Y, S = cur["raw"], cur["X"], cur["Y"], cur["S"]
    kept, n = r["kept"], len(cur["Y"])
    md = ["## 4. Bruit des entrées du modèle", ""]
    between = X.std(axis=0)
    within = np.mean([k[:, :6].std(axis=0) for k in kept], axis=0)
    rows = [[FEATURE_NAMES[j], f"{between[j]:.4f}", f"{within[j]:.4f}", f"{between[j] / within[j]:.1f}"]
            for j in range(6)]
    m["snr_min"] = float((between / within).min())
    md += [_table(["Feature", "Écart entre points (signal)", "Bruit dans un point", "Signal / bruit"], rows), "",
           "Signal / bruit < 3 : la feature varie à peine plus que son bruit, le modèle ne peut pas s'y fier.", ""]

    xf = cur["Xfull"]
    ew = np.median(xf[:, 10]), np.median(xf[:, 11])
    m["eye_w_right_px"], m["eye_w_left_px"] = float(ew[0]), float(ew[1])
    jit_iris = within[[0, 2]] * np.array(ew)  # horizontal iris jitter in image px (right, left)
    span_px = np.array([np.ptp(X[:, 0]) * ew[0], np.ptp(X[:, 2]) * ew[1]])
    m["iris_jitter_px_right"], m["iris_jitter_px_left"] = float(jit_iris[0]), float(jit_iris[1])
    md += ["**Résolution du signal** (image caméra)", "",
           _table(["", "Œil droit", "Œil gauche"],
                  [["Largeur de l'œil (px image)", _px(ew[0]), _px(ew[1])],
                   ["Déplacement horizontal de l'iris sur tout l'écran (px image)", f"{span_px[0]:.1f}", f"{span_px[1]:.1f}"],
                   ["Gigue horizontale de l'iris dans un point (px image)", f"{jit_iris[0]:.2f}", f"{jit_iris[1]:.2f}"],
                   ["Pixels d'écran par pixel d'iris", _px(S[0] / span_px[0]), _px(S[0] / span_px[1])]]), "",
           "Dernière ligne : un pixel de gigue sur l'iris vaut autant de pixels d'écran.", ""]

    # output precision: jitter and bias of LOO predictions on kept frames
    jit, bias, ferr, series = [], [], [], []
    for i in range(n):
        mdl = build_pipeline(alpha).fit(np.delete(X, i, 0), np.delete(Y, i, 0) / S)
        Pi = mdl.predict(kept[i][:, :6]) * S
        series.append(Pi)
        c = Pi.mean(axis=0)
        jit.append(np.sqrt(((Pi - c) ** 2).sum(axis=1).mean()))
        bias.append(np.linalg.norm(c - Y[i]))
        ferr.append(np.linalg.norm(Pi - Y[i], axis=1).mean())
    m["jitter_px"], m["bias_px"], m["frame_err_px"] = float(np.mean(jit)), float(np.mean(bias)), float(np.mean(ferr))
    md += ["## 5. Précision de sortie : gigue contre biais", "",
           _table(["", "px (moyenne sur les points)"],
                  [["Gigue : dispersion des frames autour de leur moyenne (bruit)", _px(m["jitter_px"])],
                   ["Biais : distance moyenne de la prédiction à la cible (erreur systématique)", _px(m["bias_px"])],
                   ["Erreur moyenne par frame (sans lissage)", _px(m["frame_err_px"])]]), "",
           "Le lissage temporel réduit la gigue, jamais le biais. Moyenne glissante sur k frames :", ""]
    rows = []
    for k in SMOOTHING_WINDOWS:
        vals = []
        for Pi in series:
            if len(Pi) >= 3 * k:
                ma = np.array([np.convolve(Pi[:, d], np.ones(k) / k, "valid") for d in (0, 1)]).T
                vals.append(np.sqrt(((ma - ma.mean(axis=0)) ** 2).sum(axis=1).mean()))
        if vals:
            rows.append([k, f"{(k - 1) / 2 / m['fps'] * 1000:.0f} ms", _px(np.mean(vals)), _px(m["jitter_px"] / np.sqrt(k))])
            m[f"jitter_k{k}_px"] = float(np.mean(vals))
    md += [_table(["k frames", "Retard moyen ajouté", "Gigue mesurée px", "Gigue si bruit blanc px"], rows), "",
           ("La gigue mesurée dépasse nettement celle d'un bruit blanc : le bruit est corrélé d'une frame "
            "à l'autre, la moyenne aide moins que prévu." if rows and float(rows[-1][2]) > 1.15 * float(rows[-1][3])
            else "La gigue mesurée suit celle d'un bruit blanc : la moyenne aide comme prévu."), ""]

    # settling time
    md += ["## 6. Temps de stabilisation du regard", ""]
    bins = np.arange(0, cur["settle"] + 0.81, 0.2)
    devs = [[] for _ in bins[:-1]]
    for i in range(n):
        fr = r["frames"][i]
        ref = np.median(kept[i][:, :6], axis=0)
        ok = fr[:, r["ear_col"]] >= EAR_BLINK_THRESHOLD
        d = (np.abs(fr[ok][:, 1:7] - ref) / between).mean(axis=1)
        b = np.digitize(fr[ok][:, 0], bins) - 1
        for j in range(len(devs)):
            devs[j] += list(d[b == j])
    md += [_table(["Temps depuis l'apparition du point", "Frames", "Écart à la valeur finale (en écarts-types du signal)"],
                  [[f"{bins[j]:.1f} – {bins[j + 1]:.1f} s" + (" (non utilisé)" if bins[j + 1] <= cur["settle"] + 1e-9 else ""),
                    len(devs[j]), f"{np.median(devs[j]):.3f}" if devs[j] else "-"] for j in range(len(devs))]), "",
           (f"Les frames avant {cur['settle']:.1f} s ne servent pas à l'entraînement. "
            "Si l'écart est encore élevé juste après, la stabilisation est trop courte."), ""]

    # head motion
    md += ["## 7. Mouvement de la tête pendant la calibration", ""]
    names = ["head_fwd_x", "head_fwd_y", "head_roll", "head_tx", "head_ty", "head_tz"]
    cols = [4, 5, 6, 7, 8, 9]
    rows = [[nm, f"{np.ptp(xf[:, c]):.3f}", f"{np.mean([k[:, c].std() for k in kept]):.3f}"] for nm, c in zip(names, cols)]
    md += [_table(["", "Étendue entre les points", "Mouvement dans un point"], rows), "",
           "tx, ty, tz sont en cm (repère de la caméra).", ""]
    return md


def _transfer_section(cur, previous, m):
    X, Y, S = cur["X"], cur["Y"], cur["S"]
    prev = [p for p in previous if np.allclose(p["S"], S)]
    md = ["## 8. Transfert entre sessions (alpha 1)", ""]
    if not prev:
        return md + ["_Pas de session précédente sur le même écran._", ""]
    rows = []
    for p in prev:
        e = _norm(_fit_predict(p["X"], p["Y"], X, S, 1.0), Y)
        rows.append([f"entraîné sur {p['name']} ({p['posture']}) → testé sur cette session", *map(_px, _stats(e)[:2])])
    Xp, Yp = np.vstack([p["X"] for p in prev]), np.vstack([p["Y"] for p in prev])
    e_all = _norm(_fit_predict(Xp, Yp, X, S, 1.0), Y)
    rows.append(["toutes les sessions précédentes → cette session", *map(_px, _stats(e_all)[:2])])
    adapt = np.array([_fit_predict(np.vstack([Xp, np.delete(X, i, 0)]), np.vstack([Yp, np.delete(Y, i, 0)]),
                                   X[i:i + 1], S, 1.0)[0] for i in range(len(X))])
    e_ad = _norm(adapt, Y)
    e_self = _norm(_loo(X, Y, S, 1.0), Y)
    rows += [["précédentes + les autres points de cette session (un point à la fois)", *map(_px, _stats(e_ad)[:2])],
             ["cette session seule (un point à la fois)", *map(_px, _stats(e_self)[:2])]]
    m["transfer_prev_median_px"], m["adapt_median_px"], m["self_median_px"] = (
        float(np.median(e_all)), float(np.median(e_ad)), float(np.median(e_self)))
    return md + [_table(["Entraînement → test", "Médiane px", "Moyenne px"], rows), "",
                 "Écart entre la 1ʳᵉ et la dernière ligne : ce que coûte un changement de posture sans recalibrer.", ""]
