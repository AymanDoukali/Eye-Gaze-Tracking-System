"""Numeric report on recorded calibration sessions: model error, input noise, cross-session transfer.

`build_report(paths)` analyses the LAST session (sorted by name) and compares it with the earlier
ones. Sessions recorded before frames were kept (no `raw` key) still get the model sections.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

from gazetrack.calibration import (
    PursuitPath,
    fit_continuous,
    glitch_mask,
    kept_mask,
    space_block_folds,
    time_block_folds,
    usable_frames,
)
from gazetrack.config import ALPHAS, BLINK_FALLBACK_EAR, EDGE, LEAD_IN_S, SMOOTHING_WINDOWS
from gazetrack.features import FEATURE_NAMES, blink_mask
from gazetrack.model import GazeModel, build_pipeline
from gazetrack.session import is_schema3, labelled_frames, load_session3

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


# ---------------------------------------------------------------- loading
def load_session(path) -> dict:
    d = np.load(path, allow_pickle=False)
    if "cont_rec" in d:  # continuous (pursuit) session
        S = np.array(d["screen_size"], float)
        return {"mode": "continuous", "name": Path(path).stem.removeprefix("calibration-"), "S": S,
                "posture": str(d["posture"]) if "posture" in d else "non renseignée",
                "cam_fps": float(d["cam_fps"]) if "cam_fps" in d else float("nan"),
                "R": d["cont_rec"], "path": PursuitPath.from_params(S, d["path_params"]),
                "val_X": d["val_X"], "val_Y": d["val_targets"], "no_face": int(d["no_face"]),
                "duration": float(d["duration_s"])}
    s = {"mode": "points",
         
        "name": Path(path).stem.removeprefix("calibration-"),
        "S": np.array(d["screen_size"], float),
        "X": np.vstack([d["X_train"], d["X_val"]])[:, :6],  # old sessions had 10 columns
        "Y": np.vstack([d["train_targets"], d["val_targets"]]),
        "posture": str(d["posture"]) if "posture" in d else "non renseignée",
        "settle": float(d["settle_s"]) if "settle_s" in d else 0.7,
        "cam_fps": float(d["cam_fps"]) if "cam_fps" in d else float("nan"),
        "raw": None
    }
    if "raw" in d:
        cols = list(d["raw_cols"])
        rec, tgt, acc = d["raw"], d["raw_target"], d["raw_accepted"]
        ear_col = cols.index("ear")
        frames, kept = [], []
        for i in range(len(s["Y"])):
            fr = rec[(tgt == i) & acc]
            post = fr[(fr[:, 0] > s["settle"]) & (fr[:, ear_col] >= BLINK_FALLBACK_EAR)]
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


# ---------------------------------------------------------------- schema-3 report
def _session3_report(paths) -> tuple[str, dict]:
    """Collection quality of the last schema-3 session, and the conditions covered by all of them."""
    s = load_session3(paths[-1])
    m, lf = s["meta"], labelled_frames(s)
    kinds, status, reasons = s["trial_kind"], s["trial_status"], s["trial_reasons"]
    t, face = s["frm_t"], s["frm_face"]
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    rows = [[k, int(((kinds == k) & (status == "ok")).sum()), int(((kinds == k) & (status != "ok")).sum()),
             ", ".join(sorted({r for r, kk, st in zip(reasons, kinds, status, strict=True) if kk == k and st != "ok" and r}))]
            for k in dict.fromkeys(kinds)]
    pur = m.get("pursuit", {})
    lag = pur.get("lag_diag", {})
    free = m.get("free_head_median_px")
    md = [f"# Session {s['name']} (schema 3, {m.get('status')})", "",
          (f"Mode {m.get('mode')} - {dur:.0f} s - {len(t)} frames traitees ({face.mean():.0%} avec visage) - "
          f"{len(s['cap'])} captees, {int(len(s['cap']) - s['cap'][:, 3].sum()) if len(s['cap']) else 0} non ecrites en video - "
          f"camera {m.get('camera_fps_measured', float('nan')):.0f} i/s - correction : {m.get('correction', '?')}"), "",
          "## Essais", "", _table(["Type", "Acceptes", "Autres", "Raisons"], rows), "",
          f"Frames utilisables : {int(lf['usable'].sum())} / {len(t)}", "",
          "## Qualite", "",
          (f"- erreur de validation : mediane {m.get('val_median_px', float('nan')):.0f} px, "
           f"p90 {m.get('val_p90_px', float('nan')):.0f} px sur {m.get('n_val', 0)} points"),
          (f"- derive : erreur {m.get('drift_px', float('nan')):.0f} px sur les points de controle (alerte au-dela de "
           f"2 x l'erreur de validation) ; decalage de l'iris {m.get('drift_sigma0', float('nan')):.1f} sigma0"),
          f"- seuil de clignement rho = {m.get('rho', float('nan')):.2f}, marge {m.get('rho_margin', float('nan')):.2f}",
          (f"- poursuite : {pur.get('pursuit_lost_frac', float('nan')):.0%} de frames perdues ; retard mesure "
           f"{lag.get('lag_s', float('nan')) * 1000:.0f} ms (dispersion entre blocs {lag.get('iqr_s', float('nan')) * 1000:.0f} ms, "
           "diagnostic seulement : les etiquettes utilisent le retard de reference)"),
          (f"- tete libre : erreur {free:.0f} px sur {m.get('free_head_n', 0)} points ; pointage au nez : "
           f"{m.get('head_pointing', {}).get('lost_frac', float('nan')):.0%} frames hors du point, "
           f"{m.get('head_pointing', {}).get('iris_moved_frac', float('nan')):.0%} avec les yeux bouges ; naturel : "
           f"{m.get('free_gaze', {}).get('lost_frac', float('nan')):.0%} hors du point" if free is not None else
           "- tete libre : non mesuree"), ""]
    cover = []
    for p in paths:
        q = load_session3(p)["meta"]
        cover.append([Path(p).stem.removeprefix("calibration-"), q.get("mode"), q.get("correction", "?"),
                      f"{q.get('camera_fps_measured', float('nan')):.0f}", f"{q.get('val_median_px', float('nan')):.0f}",
                      f"{q.get('drift_px', float('nan')):.0f}"])
    md += ["## Conditions couvertes (sessions du profil)", "",
           _table(["Session", "Mode", "Correction", "i/s", "Erreur val. (px)", "Derive (px)"], cover)]
    return "\n".join(md), {"val_median_px": m.get("val_median_px", float("nan")), "usable_frames": int(lf["usable"].sum())}


# ---------------------------------------------------------------- report
def build_report(paths) -> tuple[str, dict]:
    """Return (markdown, metrics) for the last session of `paths`."""
    paths = sorted(paths, key=lambda p: Path(p).name)
    if is_schema3(paths[-1]):
        return _session3_report([p for p in paths if is_schema3(p)])
    sessions = [load_session(p) for p in sorted(paths, key=lambda p: Path(p).name)]
    cur, previous = sessions[-1], sessions[:-1]
    if cur["mode"] == "continuous":
        return _continuous_report(cur, [p for p in previous if p["mode"] == "continuous"])
    previous = [p for p in previous if p["mode"] == "points"]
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
        n_blink = sum(int((f[(f[:, 0] > cur["settle"]), r["ear_col"]] < BLINK_FALLBACK_EAR).sum())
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
        ok = fr[:, r["ear_col"]] >= BLINK_FALLBACK_EAR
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
    prev = [p for p in previous if p["mode"] == "points" and np.allclose(p["S"], S)]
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


# ---------------------------------------------------------------- continuous (pursuit) sessions
def _cont_data(s):
    """Usable frames of a continuous session: times, the 13 per-frame columns (features, extras), labels at the chosen lag."""
    U = s["R"][usable_frames(s["R"])]
    lag = fit_continuous(s["path"], s["R"], s["S"])[1]
    return U[:, 0], U[:, 3:16], s["path"].target_at(U[:, 0] - lag)


def _posture_section(Xfull, Y, S, alpha, e_time, m, tfolds, prev) -> list[str]:
    """Is the model reading the head instead of the eyes? Head and eyes both follow the dot, so
    the data cannot tell their contributions apart, and a new head/eye combination is extrapolation."""
    X = Xfull[:, :6]
    err = lambda pred, y: np.linalg.norm(pred - y, axis=1)
    fit = lambda a, b: build_pipeline(alpha).fit(a, b / S)
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    m["corr_head_x"], m["corr_head_y"] = corr(X[:, 4], Y[:, 0]), corr(X[:, 5], Y[:, 1])
    m["head_from_iris_r2"] = float(LinearRegression().fit(X[:, :4], X[:, 4:6]).score(X[:, :4], X[:, 4:6]))
    model = fit(X, Y)
    effect = model[-1].coef_ * S[:, None] / model[0].scale_[None, :] * X.std(axis=0)  # px per 1 sd of feature
    names = ["iris u œil droit", "iris v œil droit", "iris u œil gauche", "iris v œil gauche", "tête avant x", "tête avant y"]
    md = ["## 8. Postures : la tête ou les yeux ?", "",
          ("Pour un même point de l'écran il existe plusieurs postures (tête tournée et yeux droits, ou l'inverse). "
          "Si, pendant la calibration, la tête suit toujours le point, le modèle apprend « la tête dit où est le point » "
          "et ne sait pas ce que valent les yeux seuls."), "",
          _table(["Feature", "Corrélation avec x cible", "Corrélation avec y cible", "Effet sur x (px par écart-type)",
                  "Effet sur y (px par écart-type)"],
                 [[n, f"{corr(X[:, i], Y[:, 0]):+.2f}", f"{corr(X[:, i], Y[:, 1]):+.2f}",
                   f"{effect[0, i]:+.0f}", f"{effect[1, i]:+.0f}"] for i, n in enumerate(names)]), "",
          (f"Part de la tête expliquée par l'iris (R²) : **{m['head_from_iris_r2']:.2f}**. Proche de 1 : tête et yeux "
          "bougent ensemble, leurs rôles sont indiscernables ; proche de 0 : postures variées, rôles identifiables."), ""]
    rows, unseen = [], {"x": [], "y": []}
    for j, nm in ((4, "tête avant x"), (5, "tête avant y")):
        lo = X[:, j] < np.median(X[:, j])
        for tr, te, lab in ((lo, ~lo, "moitié basse → haute"), (~lo, lo, "moitié haute → basse")):
            e = err(fit(X[tr], Y[tr]).predict(X[te]) * S, Y[te])
            rows.append([f"Entraînement sur {nm}, {lab}", _px(np.median(e)), _px(e.mean())])
            unseen["x" if j == 4 else "y"].append(float(np.median(e)))
    m["posture_unseen_x_median_px"], m["posture_unseen_y_median_px"] = (float(np.mean(v)) for v in unseen.values())
    md += [("**Posture inédite** : entraînement sur une moitié de la plage de la tête, test sur l'autre "
           f"(à comparer à {_px(np.median(e_time))} px en blocs temporels, où le test reste dans la plage vue)."), "",
           _table(["Découpage", "Médiane px", "Moyenne px"], rows), ""]
    if prev:
        rows = []
        for ps in prev:
            _, Xp, Yp = _cont_data(ps)
            te_only = err(fit(Xp[:, :6], Yp).predict(X) * S, Y)
            pooled = np.concatenate([err(fit(np.vstack([Xp[:, :6], X[tr]]), np.vstack([Yp, Y[tr]])).predict(X[te]) * S, Y[te])
                                     for tr, te in tfolds])
            rows.append([ps["name"], _px(np.median(te_only)), _px(np.median(pooled))])
            m["transfer_cont_median_px"], m["pooled_median_px"] = float(np.median(te_only)), float(np.median(pooled))
        md += [("**Sessions continues précédentes** (même écran) : entraînement sur la session précédente seule, "
               "et sur la précédente plus les blocs d'apprentissage de celle-ci (test sur les blocs retenus)."), "",
               _table(["Session précédente", "Seule : médiane px", "Regroupée : médiane px"], rows), ""]
    return md


def _continuous_report(cur, previous=()) -> tuple[str, dict]:
    S, R, path = cur["S"], cur["R"], cur["path"]
    diag = float(np.hypot(*S))
    m: dict = {}
    ok = usable_frames(R)
    U = R[ok]
    t, Xfull = U[:, 0], U[:, 3:16]  # Xfull columns = SETS columns (features, then extras)
    model, lag, curve = fit_continuous(path, R, S)
    Y = path.target_at(t - lag)
    alpha = model.alpha
    cv = lambda cols, folds: cross_val_predict(
        build_pipeline(alpha), Xfull[:, cols], Y / S, cv=folds) * S
    tfolds, sfolds = time_block_folds(t), space_block_folds(Y, S)
    P = cv(list(range(6)), tfolds)
    e_time = _norm(P, Y)
    e_space = _norm(cv(list(range(6)), sfolds), Y)
    e_val = _norm(model.predict(cur["val_X"]), cur["val_Y"])
    m.update(lag_ms=lag * 1000, alpha=alpha)
    m["val_median_px"], m["val_mean_px"], m["val_p90_px"] = _stats(e_val)
    m["block_time_median_px"], m["block_time_mean_px"], m["block_time_p90_px"] = _stats(e_time)
    m["block_space_median_px"], m["block_space_mean_px"], m["block_space_p90_px"] = _stats(e_space)

    md = [f"# Rapport de calibration continue {cur['name']}", "", "## 1. Session", ""]
    blink = blink_mask(R[:, 0], R[:, 15])[R[:, 0] >= LEAD_IN_S]
    glitch = ~glitch_mask(R[:, 3:9])[R[:, 0] >= LEAD_IN_S] & ~blink
    dts = np.diff(R[:, 0])
    m["fps"] = float(1 / np.median(dts[dts < 1]))
    m.update(used_frames=int(ok.sum()), blink_pct=100 * blink.mean(), glitch_pct=100 * glitch.mean())
    speed = np.linalg.norm(np.diff(path.target_at(np.arange(LEAD_IN_S, cur["duration"], 1 / 30)), axis=0), axis=1) * 30
    cam = "non mesurée" if np.isnan(cur["cam_fps"]) else f"{cur['cam_fps']:.0f} images/s"
    md += [_table(["", ""], [
        ["Écran", f"{S[0]:.0f}×{S[1]:.0f} px (diagonale {diag:.0f} px)"], ["Posture", cur["posture"]],
        ["Mode", f"continu : {cur['duration']:.0f} s, vitesse moyenne du point {speed.mean():.0f} px/s (max {speed.max():.0f})"],
        ["Cadence de la caméra avant / pendant la calibration", f"{cam} / {m['fps']:.0f} images/s"],
        ["Frames enregistrées / sans visage", f"{len(R)} / {cur['no_face']}"],
        ["Clignements / frames parasites rejetées", f"{m['blink_pct']:.1f} % / {m['glitch_pct']:.1f} %"],
        ["Frames utilisées pour l'apprentissage", int(ok.sum())]]), ""]

    md += ["## 2. Erreur du modèle", "", _table(["Évaluation", "Médiane px", "Moyenne px", "p90 px", "Médiane / diagonale"], [
        [f"Points fixes de validation ({len(e_val)} points, jamais vus, régime de fixation)", *map(_px, _stats(e_val)),
         f"{np.median(e_val) / diag * 100:.1f} %"],
        [f"Blocs temporels ({len(tfolds)} blocs, tampon 1 s) : mêmes positions, autres moments", *map(_px, _stats(e_time)),
         f"{np.median(e_time) / diag * 100:.1f} %"],
        ["Blocs spatiaux 3×3 (tampon 100 px) : régions retenues", *map(_px, _stats(e_space)),
         f"{np.median(e_space) / diag * 100:.1f} %"]]), "",
           f"alpha {alpha}, retard de poursuite estimé **{lag * 1000:.0f} ms**.", ""]
    rows = [[f"{t[te].min():.0f}–{t[te].max():.0f} s", _px(np.median(e_time[te])), _px(e_time[te].mean())] for _, te in tfolds]
    md += ["**Erreur selon le moment** (une dérive de posture ou la fatigue y apparaissent)", "",
           _table(["Bloc", "Médiane px", "Moyenne px"], rows), ""]
    cell = np.minimum((Y[:, 1] / S[1] * 3).astype(int), 2) * 3 + np.minimum((Y[:, 0] / S[0] * 3).astype(int), 2)
    grid = [[_px(np.median(e_space[cell == r * 3 + c])) if (cell == r * 3 + c).any() else "-" for c in range(3)] for r in range(3)]
    md += ["**Erreur selon la région de l'écran** (blocs spatiaux, médiane px ; haut-gauche à bas-droite)", "",
           _table(["", "gauche", "centre", "droite"], [[n, *g] for n, g in zip(["haut", "milieu", "bas"], grid)]), ""]

    md += ["## 3. Retard de poursuite", "",
           _table(["Retard (ms)", "Erreur moyenne par blocs (px)", ""],
                  [[f"{k * 1000:.0f}", _px(v), "← retenu" if k == lag else ""] for k, v in curve.items()]), "",
           ("L'œil suit le point avec un retard : l'étiquette d'une frame est la position du point il y a `retard` secondes. "
            "Un minimum net valide la mesure ; une courbe plate signale que le retard est mal défini."), ""]

    md += ["## 4. Jeux de features (blocs temporels, au retard retenu)", ""]
    rows = []
    for name, cols in SETS.items():
        e = _norm(cv(cols, tfolds), Y)
        rows.append([name, _px(np.median(e)), _px(e.mean())])
        m[f"set_{len(rows)}_median_px"] = float(np.median(e))
    md += [_table(["Features", "Médiane", "Moyenne"], rows), ""]

    fps = m["fps"]
    rows = []
    for k in (1, 3, 5, 8, 15):
        Pk = uniform_filter1d(P, size=k, axis=0, mode="nearest")
        e = _norm(Pk, Y)
        rows.append([k, f"{(k - 1) / 2 / fps * 1000:.0f} ms", _px(np.median(e)), _px(e.mean())])
        m[f"smooth_k{k}_mean_px"] = float(e.mean())
    P5 = uniform_filter1d(P, size=5, axis=0, mode="nearest")
    m["jitter_fast_px"] = float(np.sqrt(((P - P5) ** 2).sum(axis=1).mean()))
    m["error_slow_px"] = float(np.sqrt(((P5 - Y) ** 2).sum(axis=1).mean()))
    md += ["## 5. Gigue contre erreur lente, et lissage", "",
           _table(["", "px (rms)"], [["Gigue rapide : prédiction moins sa moyenne sur 5 frames", _px(m["jitter_fast_px"])],
                                      ["Erreur lente : moyenne sur 5 frames moins la cible", _px(m["error_slow_px"])]]), "",
           "Moyenne glissante centrée de la prédiction (borne optimiste : une vraie moyenne en direct ajoute le retard indiqué) :", "",
           _table(["k frames", "Retard moyen", "Médiane px", "Moyenne px"], rows), ""]

    inside = (Y[:, 0] >= 0) & (Y[:, 1] >= 0)
    cx6 = np.minimum((Y[:, 0] / S[0] * 6).astype(int), 5) * 4 + np.minimum((Y[:, 1] / S[1] * 4).astype(int), 3)
    visited = int(sum((cx6[inside] == c).sum() >= 5 for c in range(24)))
    share = [[f"{100 * (cell == r * 3 + c).mean():.0f} %" for c in range(3)] for r in range(3)]
    m["coverage_cells_6x4"] = visited
    md += ["## 6. Couverture de l'écran", "",
           f"{visited} cellules sur 24 (grille 6×4) visitées par au moins 5 frames utilisées.", "",
           _table(["Part des frames", "gauche", "centre", "droite"], [[n, *g] for n, g in zip(["haut", "milieu", "bas"], share)]), ""]

    names = ["head_fwd_x", "head_fwd_y", "head_roll", "head_tx", "head_ty", "head_tz"]
    rows = [[nm, f"{Xfull[:, c].std():.3f}", f"{np.percentile(Xfull[:, c], 95) - np.percentile(Xfull[:, c], 5):.3f}"]
            for nm, c in zip(names, [4, 5, 6, 7, 8, 9])]
    md += ["## 7. Mouvement de la tête", "", _table(["", "Écart-type", "Étendue 5–95 %"], rows), ""]
    md += _posture_section(Xfull, Y, S, alpha, e_time, m, tfolds, previous)
    md += ["## Réserves", "",
           "- Une session, une personne.",
           ("- Les blocs temporels testent d'autres moments aux mêmes positions : optimiste pour l'extrapolation ; "
            "les blocs spatiaux sont le cas dur ; les points fixes sont le régime d'usage (fixation)."),
           f"- alpha ({alpha}) et le retard sont choisis par validation en blocs temporels, donc légèrement optimistes pour ce critère."]
    return "\n".join(md), m
