"""The calibration session as a generator, with no camera and no window.

The driver (demo/app.py, or a simulated user in the tests) does:

    run = Runner(...).run(); view = next(run)
    while True: view = run.send(Frame(t, idx, features_or_None, key))   # draw `view` between sends

Every view is what must be on screen until the next frame. The runner records everything into a
`SessionRecorder` (saved after each step, and in a `finally`: Esc or a crash leave a readable file)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from gazetrack.config import (
    BLINK_RHO,
    CAMERA_HFOV_DEG,
    CAMERA_SIZE,
    LAG_PRIOR_S,
    MIN_CAMERA_FPS,
    MODEL_KIND,
    PROTO,
    WARN_PCT,
)
from gazetrack.features import EXTRA_NAMES
from gazetrack.protocol import (
    EYE,
    FastModel,
    FixationGate,
    HeadGauge,
    SweepPath,
    Target,
    TrialQueue,
    calibrate_rho,
    head_compensation,
    lag_diagnostic,
    pursuit_lost,
    session_plan,
)
from gazetrack.session import SessionRecorder, drift_error_px, fit_session

_EAR = EXTRA_NAMES.index("ear")
CORRECTIONS = ("aucune", "lunettes", "lentilles")
KEY_SPACE, KEY_ESC = 32, 27


@dataclass
class Frame:
    t: float            # capture time, perf_counter seconds
    idx: int
    feats: object | None  # tracker.Features (vector, extra, ear, raw) or None: no face
    key: int | None = None
    brightness: float = 120.0  # mean grey level of the image, 0-255


@dataclass
class View:
    kind: str                   # card | prep | target | pause | final
    target: tuple | None = None  # (x, y) px
    ring: float = 0.0           # 0..1 filling of the ring around the target
    cue: bool = False           # "blink now" colour of the dot
    title: str = ""
    lines: tuple = ()
    step: int = 0               # 0..4
    progress: float = 0.0       # 0..1 in the session
    gauge: object = None        # (8,) bool: head sectors reached
    checks: list = field(default_factory=list)  # prep: (label, ok, hint)


class Abort(Exception):
    pass


class SessionFailed(Exception):
    pass


def readiness(frame: Frame, fps: float) -> list:
    """The 5 lights of the preparation screen: (label, ok, hint)."""
    f = frame.feats
    w = float(np.mean(f.extra[4:6])) if f is not None else np.nan
    tx = float(f.extra[1]) if f is not None else np.nan
    return [
        ("Visage", f is not None, "Placez votre visage devant la camera"),
        ("Distance", 38 <= w <= 70, "Rapprochez-vous" if w < 38 else "Reculez un peu"),
        ("Centrage", abs(tx) < 6, "Centrez-vous devant l'ecran"),
        ("Lumiere", 70 <= frame.brightness <= 200, "Eclairez le visage, evitez le contre-jour"),
        ("Cadence", fps >= MIN_CAMERA_FPS, f"Camera lente ({fps:.0f} i/s): lumiere ou autre application ?"),
    ]


class Runner:
    def __init__(self, screen, rec: SessionRecorder, quick: bool = False, history=None, seed: int = 0,
                 rho: float | None = None, kind: str = MODEL_KIND, cm_per_px: float | None = None):
        self.screen, self.rec, self.quick, self.history, self.seed, self.kind = tuple(screen), rec, quick, history, seed, kind
        self.rho = BLINK_RHO if rho is None else rho
        self.cm_per_px = cm_per_px
        self.sigma = np.full(6, 0.01)
        self.centre_vec = None
        self.fast: FastModel | None = None
        self.gate = FixationGate(self.sigma, self.rho)
        self.band_disp = defaultdict(list)
        self.result: dict | None = None
        self._hist: list = []            # (t, vector, ear, face) of every frame
        self._step, self._frac, self._trial = 0, 0.0, -1
        self._lost_since, self._paused, self._pause_span = None, False, None
        self._pos_ratios: list = []
        self._skip_move: set = set()     # targets whose retry has no jump to look for
        self._val_vec: dict = {}
        self._fps_t: list = []
        self.recording = False  # the driver writes video frames only while this is True
        self.status = "incomplet"

    # ------------------------------------------------------------ plumbing
    def _ingest(self, frame: Frame, view: View) -> None:
        if frame.key == KEY_ESC:
            raise Abort
        f = frame.feats
        if self.recording:
            self.rec.add_frame(frame.t, frame.idx, f)
        self._hist.append((frame.t, f.vector if f else None, f.ear if f else np.nan, f is not None))
        if view.target is not None:
            self.rec.add_stim(frame.t, self._step, self._trial, *view.target)

    def _show(self, view: View):
        """Display `view`, wait for the next frame, record it. A face lost for more than 0.5 s pauses the
        session until it is back for 1 s; the caller then finds `self._paused` set and restarts its trial."""
        self.recording = view.kind in ("target", "gauge", "pause")  # not the minutes spent reading a card
        frame = yield view
        self._ingest(frame, view)
        self._fps_t = (self._fps_t + [frame.t])[-31:]
        if frame.feats is None:
            self._lost_since = self._lost_since if self._lost_since is not None else frame.t
        else:
            self._lost_since = None
        if view.kind in ("target", "gauge") and self._lost_since is not None and frame.t - self._lost_since > 0.5:
            self.rec.add_event(frame.t, "face_lost")
            ok_since, t_lost = None, self._lost_since
            while True:
                frame = yield View("pause", title="Visage perdu", lines=("Revenez face a l'ecran",), step=self._step,
                                   progress=self._frac)
                self._ingest(frame, View("pause"))
                if frame.feats is None:
                    ok_since = None
                else:
                    ok_since = frame.t if ok_since is None else ok_since
                    if frame.t - ok_since >= 1.0:
                        break
            self.rec.add_event(frame.t, "resume")
            self._lost_since, self._paused, self._pause_span = None, True, (t_lost, frame.t)
        return frame

    @property
    def fps(self) -> float:
        t = self._fps_t
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 5 and t[-1] > t[0] else 0.0

    def _card(self, step: int, title: str, lines):
        """Intro card: the user reads, presses Space."""
        self._step = step
        self.rec.add_event(self._hist[-1][0] if self._hist else 0.0, "step", str(step))
        while True:
            frame = yield from self._show(View("card", title=title, lines=tuple(lines) + ("", "Espace : continuer"),
                                               step=step, progress=self._frac))
            if frame.key == KEY_SPACE:
                return

    def _new_trial(self) -> int:
        self._trial += 1
        return self._trial

    def _window(self, t0, t1):
        h = [x for x in self._hist if t0 <= x[0] <= t1]
        return (np.array([x[0] for x in h]), np.array([x[1] if x[3] else np.full(6, np.nan) for x in h]).reshape(-1, 6),
                np.array([x[2] for x in h]), np.array([x[3] for x in h], bool))

    # ------------------------------------------------------------ the session
    def run(self):
        try:
            yield from self._prep()
            yield from self._fixations()
            self.rec.save(rho=self.rho, sigma0=self.sigma.tolist())
            yield from self._heads()
            self.rec.save()
            yield from self._pursuit()
            self.rec.save()
            yield from self._drift()
            return (yield from self._finish())
        except Abort:
            self.rec.add_event(self._hist[-1][0] if self._hist else 0.0, "abort")
            self.status = "incomplet"
        except SessionFailed as e:
            self.rec.add_event(self._hist[-1][0] if self._hist else 0.0, "failed", str(e))
            self.result = {"error": str(e)}
            yield View("final", title="Calibration impossible", lines=(str(e), "Echap : quitter"))
        finally:
            self.rec.save(self.status)

    # ---- step 0: preparation, noise floor, requested blinks
    def _prep(self):
        w, h = self.screen
        correction, t_ready, checks = 0, None, []
        while True:  # preview + the five lights
            all_ok = all(c[1] for c in checks) and bool(checks)
            late = t_ready is not None and self._hist[-1][0] - t_ready > 10
            lines = (f"Correction visuelle (L) : {CORRECTIONS[correction]}",
                     "Espace : commencer" if all_ok else ("Espace : commencer quand meme" if late else ""))
            frame = yield from self._show(View("prep", title="Preparation", lines=lines, step=0, checks=checks))
            t_ready = frame.t if t_ready is None else t_ready
            checks = readiness(frame, self.fps)
            if frame.key in (ord("l"), ord("L")):
                correction = (correction + 1) % 3
            if frame.key == KEY_SPACE and (all_ok or late):
                break
        self.rec.save(correction=CORRECTIONS[correction], camera_fps=self.fps)
        yield from self._card(0, "Calibration", ["Regardez chaque point sans bouger la tete,", "sauf quand on vous le demande."])
        # noise floor: 2.5 s on the centre
        centre = (w / 2, h / 2)
        while True:
            t0 = None
            while True:
                frame = yield from self._show(View("target", centre, step=0, lines=("Regardez le point",)))
                t0 = frame.t if t0 is None else t0
                if frame.t - t0 >= 2.5:
                    break
            _t, V, ear, face = self._window(t0 + 0.5, frame.t)
            keep = face & (ear > 0.6 * np.nanmedian(ear)) if face.any() else face
            if keep.sum() >= 20:
                break
            yield from self._card(0, "Visage non detecte", ["Placez-vous devant la camera et regardez le point."])
        d = np.diff(V[keep], axis=0)
        self.sigma = np.maximum(1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0) / np.sqrt(2), 1e-4)
        self.centre_vec = np.median(V[keep], axis=0)
        self.gate = FixationGate(self.sigma, self.rho)
        self.rec.save(sigma0=self.sigma.tolist())
        if not self.quick:
            yield from self._blink_requests(centre)

    def _blink_requests(self, centre):
        w, h = self.screen
        yield from self._card(0, "Clignements", ["Quand le point devient bleu, clignez une fois.", "3 fois au centre, 2 fois en bas."])
        for pos in (centre, centre, centre, (w / 2, 0.92 * h), (w / 2, 0.92 * h)):
            t0, cue = None, False
            while True:
                frame = yield from self._show(View("target", pos, cue=cue, step=0, lines=("Clignez quand le point devient bleu",)))
                t0 = frame.t if t0 is None else t0
                cue = frame.t - t0 >= 1.3
                if frame.t - t0 >= 2.8:
                    break
            t, _, ear, face = self._window(t0, frame.t)
            before = ear[face & (t < t0 + 1.3) & (t > t0 + 0.5)]
            after = ear[face & (t > t0 + 1.4) & (t < t0 + 2.5)]
            if len(before) > 3 and len(after) > 3:
                self._pos_ratios.append(float(np.min(after) / np.median(before)))
            self.rec.add_trial(id=self._new_trial(), step=0, kind="blink_request", split="", tx=pos[0], ty=pos[1],
                               t_appear=t0, status="ok")

    # ---- step 1: fixations
    def _fixations(self):
        plan = session_plan(self.screen, self.seed, self.quick)
        queue, anchors, self._val_vec = TrialQueue(plan), [], {}
        n_total = len(plan)
        self._skip_move = set()
        yield from self._card(1, "Etape 1 - Points", ["Regardez chaque point jusqu'a ce que l'anneau soit plein.", "Tete immobile."])
        first = True
        while queue:
            tg = queue.next()
            self._frac = 0.05 + 0.4 * (n_total - len(queue)) / n_total
            ok, res = yield from self._fixation(tg, 1, "fixation" if tg.kind == "fixation" else "validation",
                                                "train" if tg.kind == "fixation" else "val", need_move=not first and tg.id not in self._skip_move)
            first = False
            if not ok and set(res.reasons) <= {"dispersion", "few_valid_frames"}:
                self._skip_move.add(tg.id)  # the eye was on it: no jump to see on the retry
            queue.report(tg, ok)
            if ok:
                if tg.kind == "fixation":
                    if tg.anchor or self.fast is not None:
                        anchors.append((res.vec, (tg.x, tg.y)))
                        if self.fast is not None:  # more points -> smaller LOO residual -> tighter R
                            V, Y = zip(*anchors, strict=True)
                            self.fast = FastModel(self.screen).fit(np.array(V), np.array(Y))
                    self.band_disp[self._band(tg.y)].append(res.dispersion)
                else:
                    self._val_vec[(round(tg.x), round(tg.y))] = res.vec
            if tg.anchor and not queue.anchors_left and self.fast is None:
                if len(anchors) < 5:
                    raise SessionFailed("Trop peu de points d'ancrage valides: verifiez la lumiere et la posture")
                V, Y = zip(*anchors, strict=True)
                self.fast = FastModel(self.screen).fit(np.array(V), np.array(Y))
        self.rec.save(failed_targets=[(t.x, t.y, t.kind) for t in queue.failed], fast_r_px=self.fast.r_px)
        self._set_rho()

    def _band(self, y):
        return int(min(2, 3 * y / self.screen[1]))

    def _fixation(self, tg: Target, step: int, kind: str, split: str, need_move: bool = True):
        """One target until the gate decides. Returns (accepted, GateResult)."""
        while True:
            tid = self._new_trial()
            md = self.band_disp[self._band(tg.y)]
            plaus = None
            if self.fast is not None:
                def plaus(vec, tg=tg):
                    err = float(self.fast.error_px(vec, (tg.x, tg.y))[0])
                    return err <= self.fast.r_px, err
            self._paused = False
            started, t_appear = False, None
            while True:
                frame = yield from self._show(View("target", (tg.x, tg.y), ring=self.gate.progress, step=step,
                                                   progress=self._frac, lines=("Regardez le point",)))
                if self._paused:
                    break
                f = frame.feats
                if not started:
                    self.gate.start(frame.t, float(np.median(md)) if len(md) >= 3 else None, plaus, need_move)
                    started, t_appear = True, frame.t
                res = self.gate.push(frame.t, f.vector if f else None, f.ear if f else np.nan, f is not None)
                if res:
                    break
            if self._paused:  # the face was lost: start this target again
                need_move = False
                continue
            row = {"id": tid, "step": step, "kind": kind, "split": split, "tx": tg.x, "ty": tg.y, "attempt": tg.attempt, "t_appear": t_appear,
                       "t_move": res.t_move if res.t_move is not None else np.nan,
                       "t_win0": res.t_win0 if res.t_win0 is not None else np.nan,
                       "t_win1": res.t_win1 if res.t_win1 is not None else np.nan}
            if res.ok:
                self.rec.add_trial(**row, status="ok", reasons="")
            else:
                final = tg.attempt > PROTO["max_retries"]
                self.rec.add_trial(**row, status="failed" if final else "retry", reasons=",".join(res.reasons))
            return res.ok, res

    def _set_rho(self):
        """Per-person blink threshold from the requested blinks and the bottom-row fixations."""
        S = self.rec.as_session()
        neg = []
        for i in range(len(S["trial_id"])):
            if S["trial_status"][i] == "ok" and S["trial_kind"][i] == "fixation" and S["trial_ty"][i] > 0.75 * self.screen[1]:
                _t, _, ear, face = self._window(S["trial_t_win0"][i], S["trial_t_win1"][i])
                if face.sum() > 5:
                    neg.extend(ear[face] / np.median(ear[face]))
        pos = [r for r in self._pos_ratios if r < 0.8]
        if len(pos) >= 3 and len(neg) >= 20:
            self.rho, margin = calibrate_rho(pos, neg)
            self.rec.save(rho_margin=margin, rho_n_pos=len(pos), blink_margin_warning=margin < 0.25)
        self.gate.rho = self.rho

    # ---- step 2: head moves, eyes fixed
    def _heads(self):
        w, h = self.screen
        spots = [(0.5, 0.5)] if self.quick else [(0.5, 0.5), (0.5, 0.1), (0.5, 0.9), (0.1, 0.5), (0.9, 0.5)]
        yield from self._card(2, "Etape 2 - Tete", ["Gardez les yeux sur le point,", "dessinez un cercle avec le nez."])
        for k, (fx, fy) in enumerate(spots):
            self._frac = 0.45 + 0.2 * k / len(spots)
            yield from self._head_trial((fx * w, fy * h), gauge=True, max_s=8.0)
        if not self.quick:
            yield from self._card(2, "Etape 2 - Tete", ["Yeux sur le point : penchez-vous a gauche puis a droite."])
            yield from self._head_trial((w / 2, h / 2), gauge=False, max_s=5.0)
            yield from self._card(2, "Etape 2 - Tete", ["Yeux sur le point : avancez puis reculez lentement."])
            yield from self._head_trial((w / 2, h / 2), gauge=False, max_s=5.0)

    def _head_trial(self, pos, gauge: bool, max_s: float):
        tid = self._new_trial()
        self._paused = False
        t0, g = None, None
        while True:
            lit = g.lit if g else None
            frame = yield from self._show(View("gauge", pos, step=2, progress=self._frac, gauge=lit,
                                               lines=("Cercle avec le nez" if gauge else "Gardez les yeux sur le point",)))
            if self._paused:
                self._paused, t0, g = False, None, None
                continue
            t0 = frame.t if t0 is None else t0
            if gauge and g is None and frame.t - t0 >= 0.5 and frame.feats is not None:
                base = np.median([x[1][4:6] for x in self._hist if x[3] and t0 <= x[0]], axis=0)
                g = HeadGauge(base)
            if g is not None and frame.feats is not None:
                g.update(frame.feats.vector)
            if frame.t - t0 >= max_s or (g is not None and g.done and frame.t - t0 > 2.0):
                break
        _t, V, _ear, face = self._window(t0 + 0.5, frame.t)
        reasons = []
        if face.mean() < PROTO["min_valid"]:
            reasons.append("face_missing")
        corr = head_compensation(V[face]) if gauge and face.sum() > 10 else np.nan
        if gauge and face.sum() > 10 and V[face][:, 4].std() < PROTO["head_min_std"]:
            reasons.append("head_not_moved")  # no horizontal head motion: nothing to check or learn here
        elif corr > PROTO["head_corr"]:
            reasons.append("eyes_followed_head")
        self.rec.add_trial(id=tid, step=2, kind="head", split="train", tx=pos[0], ty=pos[1], attempt=1, t_appear=t0,
                           t_win0=t0 + 0.5, t_win1=frame.t, status="ok" if not reasons else "suspect",
                           reasons=",".join(reasons) + (f" corr={corr:.2f}" if not np.isnan(corr) else ""))

    # ---- step 3: pursuit
    def _pursuit(self):
        dur = 15.0 if self.quick else 40.0
        path = SweepPath(self.screen, dur, self.seed + 1)
        yield from self._card(3, "Etape 3 - Poursuite", ["Suivez le point des yeux, sans bouger la tete."])
        tid, t0, spans = self._new_trial(), None, []
        self._paused = False
        while True:
            if self._paused:  # a pause: the dot kept moving, the frames of the gap cannot be labelled
                spans.append(self._pause_span)
                self._paused = False
            t = 0.0 if t0 is None else self._hist[-1][0] - t0
            frame = yield from self._show(View("target", tuple(path.target_at(t)[0]), step=3, progress=0.65 + 0.25 * t / dur,
                                               lines=(f"Suivez le point  {max(dur - t, 0):.0f} s",)))
            t0 = frame.t if t0 is None else t0
            if frame.t - t0 >= dur:
                break
        t_end = frame.t
        self.rec.add_trial(id=tid, step=3, kind="pursuit", split="train", attempt=1, t_appear=t0, t_win0=t0 + 1.5, t_win1=t_end,
                           status="ok")
        for a, b in spans:
            self.rec.add_trial(id=self._new_trial(), step=3, kind="lost", split="", attempt=1, t_win0=a, t_win1=b + 1.0,
                               status="lost", reasons="face_lost")
        t, V, _ear, face = self._window(t0 + 1.5, t_end)
        info = {}
        if self.fast is not None and face.sum() > 30:
            pred = np.full((len(t), 2), np.nan)
            pred[face] = self.fast.predict(V[face])
            err = np.hypot(*(pred - path.target_at(t - t0 - LAG_PRIOR_S)).T)
            lost = pursuit_lost(t, err, self.fast.r_px)
            i = 0
            while i < len(t):
                if lost[i]:
                    j = i
                    while j < len(t) and lost[j]:
                        j += 1
                    self.rec.add_trial(id=self._new_trial(), step=3, kind="lost", split="", attempt=1, t_win0=t[i], t_win1=t[j - 1],
                                       status="lost", reasons="far_from_dot")
                    i = j
                else:
                    i += 1
            info["pursuit_lost_frac"] = float(lost.sum() / len(t))
            if (face & ~lost).sum() > 90:
                info["lag_diag"] = lag_diagnostic(t, pred, face & ~lost, lambda g: path.target_at(g - t0))
        self._frac = 0.9
        self.rec.save(pursuit=info, pursuit_seed=self.seed + 1)

    # ---- step 4: drift check
    def _drift(self):
        w, h = self.screen
        yield from self._card(4, "Etape 4 - Controle", ["Quelques points pour verifier la stabilite."])
        corners = [t for t in session_plan(self.screen, self.seed, self.quick) if t.kind == "validation"
                   and (t.x < 0.2 * w or t.x > 0.8 * w) and (t.y < 0.2 * h or t.y > 0.8 * h)]
        todo = [(Target(w / 2, h / 2, "validation"), self.centre_vec)]
        for tg in corners[: 2 if self.quick else 4]:
            todo.append((tg, self._val_vec.get((round(tg.x), round(tg.y)))))
        drifts = []
        for k, (tg, ref) in enumerate(todo):
            for attempt in range(1, 4):
                tg.attempt = attempt
                ok, res = yield from self._fixation(tg, 4, "drift", "drift", need_move=False)
                if ok:
                    if ref is not None:
                        drifts.append(float(np.sqrt(np.mean(((res.vec - ref)[EYE] / self.sigma[EYE]) ** 2))))
                    break
        self._frac = 0.97
        drift = float(np.median(drifts)) if drifts else float("nan")
        self.rec.save(drift_sigma0=drift, drift_values=drifts)  # iris shift in sigma0: information, the alert is in px (see _finish)

    def _notes(self, report) -> list:
        """What the user reads at the end: the error in physical units, and why to redo if it is wrong."""
        m, line = self.rec.meta, f"Erreur mediane {report.median_px:.0f} px ({report.median_pct:.1f} % de la diagonale)"
        if self.cm_per_px:
            cm = report.median_px * self.cm_per_px
            w_eye = float(np.nanmedian(self.rec.as_session()["frm_feat"][:, 10:12]))  # px in the camera image
            dist = 3.0 * (CAMERA_SIZE[0] / 2 / np.tan(np.radians(CAMERA_HFOV_DEG) / 2)) / w_eye  # cm, eye ~3 cm wide
            line += f" = {cm:.1f} cm, ~{np.degrees(np.arctan2(cm, dist)):.1f} deg"
        notes = [line]
        if report.median_pct > WARN_PCT:
            notes.append("Precision faible : R pour refaire")
        if m.get("drift_alert"):
            notes.append("La posture a change pendant la calibration")
        if m.get("blink_margin_warning"):
            notes.append("Clignements peu distincts : lumiere ou camera ?")
        if m.get("pursuit", {}).get("pursuit_lost_frac", 0) > 0.3:
            notes.append("Poursuite : le regard a souvent quitte le point")
        if m.get("failed_targets"):
            notes.append(f"{len(m['failed_targets'])} points non valides (ignores)")
        return notes if len(notes) > 1 else [*notes, "Calibration correcte"]

    # ---- end: fit and report
    def _finish(self):
        yield View("card", title="Calcul du modele...", step=4, progress=1.0)
        s = self.rec.as_session()
        model, report, rows = fit_session(s, self.kind, self.history)
        drift = drift_error_px(s, model)
        meta = {"val_median_px": report.median_px, "val_p90_px": report.p90_px, "n_val": report.n_points,
                "cv_error_px": model.cv_error_px, "n_history": model.n_history, "drift_px": drift,
                "drift_alert": bool(drift > PROTO["drift_alert_ratio"] * report.median_px)}
        self.status = "complet"
        self.rec.save(**meta)
        self.result = {"model": model, "report": report, "rows": rows, "meta": self.rec.meta, "notes": self._notes(report)}
        while True:
            frame = yield View("final", title="Calibration terminee", lines=("Espace : demarrer   R : refaire   Echap : quitter",), step=4,
                               progress=1.0)
            if frame.key == KEY_SPACE:
                self.result["action"] = "start"
                return "start"
            if frame.key in (ord("r"), ord("R")):
                self.result["action"] = "redo"
                return "redo"
            if frame.key == KEY_ESC:
                self.result["action"] = "quit"
                return "quit"


