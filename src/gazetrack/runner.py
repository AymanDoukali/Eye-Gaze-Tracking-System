"""The calibration session as a generator, with no camera and no window.

The driver (demo/app.py, or a simulated user in the tests) does:

    run = Runner(...).run(); view = next(run)
    while True: view = run.send(Frame(t, idx, features_or_None, key))   # draw `view` between sends

Every view is what must be on screen until the next frame. The runner records everything into a
`SessionRecorder` (saved after each step, and in a `finally`: Esc or a crash leave a readable file)."""
from __future__ import annotations

from collections import defaultdict, deque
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
from gazetrack.features import EXTRA_NAMES, blink_mask
from gazetrack.protocol import (
    EYE,
    FACE_OVAL,
    GUIDE_POSES,
    FastModel,
    FixationGate,
    HeadGuide,
    SweepPath,
    Target,
    TrialQueue,
    add_cover,
    calibrate_rho,
    head_compensation,
    lag_diagnostic,
    pursuit_lost,
    session_plan,
)
from gazetrack.session import SessionRecorder, fit_session, split_error_px

_EAR = EXTRA_NAMES.index("ear")
CORRECTIONS = ("aucune", "lunettes", "lentilles")
KEY_SPACE, KEY_ESC = 32, 27
FREE_VAL_CELLS = ((0.375, 0.125), (0.875, 0.375), (0.625, 0.875), (0.125, 0.625))  # mid-edge points: not the corners or centre cells of step 1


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
    guide: object = None        # step 2: (ghost outline, live outline or None, matched), screen px around the dot
    checks: list = field(default_factory=list)  # prep: (label, ok, hint)
    block: str = ""             # sweep blocks: pursuit | head_pointing | free_gaze (what the user must do)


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
        self.fast2: FastModel | None = None  # v2 (iris + head), from this session only, after the head trials
        self._fix_data: list = []            # (vector, xy) of the accepted train fixations
        self._head_frames: list = []         # (frames, xy) of the accepted head trials
        self._iris_std: float | None = None  # horizontal std of the iris in the pursuit: reference for "iris fixed"
        self._fps_t: list = []
        self._recent: deque = deque(maxlen=30)  # face outline (36 points, camera px) of the latest frames, None without a face
        self._posture_outline = None            # the outline the later steps go back to: the preparation, then the median of step 1
        self._step1_outlines: list = []         # the outline of every recorded frame of step 1
        self._cover = np.zeros((PROTO["cover_cells"],) * 2)  # usable training frames per screen cell: the sweeps fill what is missing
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
        outline = np.asarray(f.raw.points)[list(FACE_OVAL), :2] if f and f.raw is not None else None
        self._recent.append(outline)
        if outline is not None and self.recording and self._step == 1:
            self._step1_outlines.append(outline)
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

    def _neutral_outline(self, n: int = 10):
        """Median face outline of the last `n` frames (camera px), None when there is no face."""
        ov = [o for o in list(self._recent)[-n:] if o is not None]
        return np.median(ov, axis=0) if len(ov) >= n // 2 and self._lost_since is None else None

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
            if len(self._step1_outlines) >= 30:  # the head settles differently during step 1: go back to where the points were taken
                self._posture_outline = np.median(self._step1_outlines, axis=0)
            self.rec.save(rho=self.rho, sigma0=self.sigma.tolist(),
                          posture_outline=None if self._posture_outline is None else self._posture_outline.tolist())
            yield from self._posture(2)
            yield from self._heads()
            self.rec.save()
            self._build_head_model()
            yield from self._posture(3)
            yield from self._pursuit()
            self.rec.save()
            yield from self._posture(4)
            yield from self._free_head()
            self.rec.save()
            yield from self._posture(5)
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
                if frame.t - t0 >= PROTO["sigma0_s"]:
                    break
            _t, V, ear, face = self._window(t0 + 0.5, frame.t)
            keep = face & (ear > 0.6 * np.nanmedian(ear)) if face.any() else face
            if keep.sum() >= 20:
                break
            yield from self._card(0, "Visage non detecte", ["Placez-vous devant la camera et regardez le point."])
        d = np.diff(V[keep], axis=0)
        # floor: a calm 2 s gave 0.00043 (usual 0.0007-0.0016) while the window noise stays 0.0015-0.0019, so the gate was 2x too strict
        self.sigma = np.maximum(1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0) / np.sqrt(2), PROTO["sigma0_min"])
        self.centre_vec = np.median(V[keep], axis=0)
        self._posture_outline = self._neutral_outline(20)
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

    # ---- between two steps: back to the posture of step 1
    def _posture(self, step: int):
        """After the head movements (or a pause) the user sits differently, and the points of the next step would not be taken
        like the validation ones. Shown before every step from the 2nd: the preview with the face outline of step 1 on it (thick
        line) and the live one (thin); it goes on by itself once they match for posture_hold_s. After 10 s Space continues
        anyway. Only position and size of the outline are asked: the head angles follow the gaze, and this screen is looked at
        in another direction than the targets (head_y 0.163 right after a green screen, 0.096 in step 1)."""
        ref = self._posture_outline
        if ref is None:
            return
        guide = HeadGuide(ref, 0.0, 0.0, PROTO["posture_tol_pos"], PROTO["posture_tol_scale"])
        t0, live = None, None
        while True:
            late = t0 is not None and self._hist[-1][0] - t0 > 10
            hint = "OK" if guide.matched else guide.hint(live)
            frame = yield from self._show(View("prep", title=f"Avant l'etape {step} : replacez-vous comme au debut", step=step,
                                               guide=(guide.ghost, live, guide.matched), checks=[("Silhouette", guide.matched, hint)],
                                               lines=("Espace : continuer quand meme" if late else "",)))
            t0 = frame.t if t0 is None else t0
            live = self._recent[-1] if frame.feats is not None else None
            guide.update(frame.t, live)
            if guide.held >= PROTO["posture_hold_s"] or (late and frame.key == KEY_SPACE):
                break
        off = np.hypot(*(live.mean(axis=0) - guide.c0)) / guide.r0 if live is not None else np.nan
        size = HeadGuide._radius(live) / guide.r0 - 1 if live is not None else np.nan
        self.rec.add_event(frame.t, "posture", f"step={step} off={off:.2f} size={size:+.2f} wait={frame.t - t0:.1f}")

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
            self._frac = 0.05 + 0.3 * (n_total - len(queue)) / n_total
            ok, res = yield from self._fixation(tg, 1, "fixation" if tg.kind == "fixation" else "validation",
                                                "train" if tg.kind == "fixation" else "val", need_move=not first and tg.id not in self._skip_move)
            first = False
            if not ok and set(res.reasons) <= {"dispersion", "few_valid_frames"}:
                self._skip_move.add(tg.id)  # the eye was on it: no jump to see on the retry
            queue.report(tg, ok)
            if ok:
                if tg.kind == "fixation":
                    add_cover(self._cover, [(tg.x, tg.y)], self.screen, res.valid_frac * (res.t_win1 - res.t_win0) * (self.fps or 30.0))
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
        self._fix_data = anchors  # anchors + every train fixation accepted after them
        self.rec.save(failed_targets=[(t.x, t.y, t.kind) for t in queue.failed], fast_r_px=self.fast.r_px)
        self._set_rho()

    def _band(self, y):
        return int(min(2, 3 * y / self.screen[1]))

    def _fixation(self, tg: Target, step: int, kind: str, split: str, need_move: bool = True, use_v2: bool = False,
                  head_free: bool = False):
        """One target until the gate decides. Returns (accepted, GateResult). `use_v2`: plausibility with the
        iris + head model (head free), else the iris-only one.
        `head_free`: the gate also reads the head (jump and landing)."""
        checker = self.fast2 if use_v2 else self.fast
        while True:
            tid = self._new_trial()
            md = self.band_disp[self._band(tg.y)]
            plaus = None
            if checker is not None:
                def plaus(vec, tg=tg):
                    err = float(checker.error_px(vec, (tg.x, tg.y))[0])
                    return err <= checker.r_px, err
            self._paused = False
            started, t_appear = False, None
            while True:
                frame = yield from self._show(View("target", (tg.x, tg.y), ring=self.gate.progress, step=step,
                                                   progress=self._frac, lines=("Regardez le point",)))
                if self._paused:
                    break
                f = frame.feats
                if not started:
                    self.gate.start(frame.t, float(np.median(md)) if len(md) >= 3 else None, plaus, need_move, head_free)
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
        """Eyes on a fixed dot, head moved by a silhouette to follow: the user's own face outline in the posture of
        step 1 (the model, thick line) and the live outline (thin). Left, right, forward, back: the range of real use,
        slowly, so the frames stay clean (the old nose circles went 30 degrees wide and lost 56 % of their frames)."""
        w, h = self.screen
        yield from self._card(2, "Etape 2 - Tete", ["Gardez les yeux sur le point.", "Alignez votre silhouette (trait fin) sur le modele",
                                                    "(trait epais) : penchez-vous, reculez."])
        ref = self._neutral_outline()
        if ref is None:
            self.rec.add_event(self._hist[-1][0], "head_guide_skipped", "no face")
            return
        spots = [(0.5, 0.5)] if self.quick else [(0.5, 0.5), (0.5, 0.82)]
        for k, (fx, fy) in enumerate(spots):
            for i, (_name, label, dx, scale) in enumerate(GUIDE_POSES):
                self._frac = 0.35 + 0.15 * (k * len(GUIDE_POSES) + i) / (len(spots) * len(GUIDE_POSES))
                yield from self._head_trial((fx * w, fy * h), HeadGuide(ref, dx, scale), label)

    def _head_trial(self, pos, guide: HeadGuide, label: str):
        tid = self._new_trial()
        self._paused = False
        t0, live = None, None
        at = np.asarray(pos) - guide.c0  # camera px -> screen px: the neutral face centre sits on the dot
        while True:
            view = View("gauge", pos, ring=min(guide.held / PROTO["guide_hold_s"], 1.0), step=2, progress=self._frac,
                        guide=(guide.ghost + at, None if live is None else live + at, guide.matched), lines=(label, "Yeux sur le point"))
            frame = yield from self._show(view)
            if self._paused:
                self._paused, t0, live = False, None, None  # the pose stays: the user comes back to it
                continue
            t0 = frame.t if t0 is None else t0
            live = self._recent[-1] if frame.feats is not None else None
            guide.update(frame.t, live)
            if guide.done or frame.t - t0 >= PROTO["guide_max_s"]:
                break
        tw, V, ew, face = self._window(t0 + 0.5, frame.t)
        reasons = []
        if face.mean() < PROTO["min_valid"]:
            reasons.append("face_missing")
        # the iris must counter-rotate when the head turns; with a sideways lean the head hardly turns: nothing to check
        corr = head_compensation(V[face]) if face.sum() > 10 else np.nan
        if corr > PROTO["head_corr"]:
            reasons.append("eyes_followed_head")
        if not reasons:  # frames for the iris + head model: the target is constant, the head varies
            blinking = np.zeros(len(face), bool)
            if face.sum() > 6:
                blinking[face] = blink_mask(tw[face], ew[face], self.rho)
            self._head_frames.append((V[face & ~blinking][::3], pos))
            add_cover(self._cover, [pos], self.screen, float((face & ~blinking).sum()))
        self.rec.add_trial(id=tid, step=2, kind="head", split="train", tx=pos[0], ty=pos[1], attempt=1, t_appear=t0,
                           t_win0=t0 + 0.5, t_win1=frame.t, status="ok" if not reasons else "suspect",
                           reasons=",".join(reasons + ([] if guide.done else ["pose_not_reached"])) + (f" corr={corr:.2f}" if not np.isnan(corr) else ""))

    # ---- step 3: pursuit (head still), step 4: head free (iris fixed in the eye, then iris free)
    def _build_head_model(self):
        """Fast model v2 (iris + head) from THIS session only: fixation medians + the head trials, where the
        target is constant and the head varies, so the head's weight is identifiable. R from leave-one-trial-out."""
        trials = [(f, xy) for f, xy in self._head_frames if len(f) >= 5]
        if len(self._fix_data) < 5 or not trials:
            return  # no head variation recorded: the free-head blocks run unverified (meta says so)
        V = [v for v, _ in self._fix_data] + [f for f, _ in trials]
        Y = [np.tile(xy, (1, 1)) for _, xy in self._fix_data] + [np.tile(xy, (len(f), 1)) for f, xy in trials]
        # a trial is cut in 3 chunks so that leaving one out still leaves head data (the quick session has one trial)
        groups = list(range(len(self._fix_data))) + [1000 + 3 * k + 3 * i // len(f) for k, (f, _) in enumerate(trials) for i in range(len(f))]
        # R from the fixations only: the head frames have a constant target, their residuals would shrink R below the real error
        self.fast2 = FastModel(self.screen, head=True).fit(np.vstack(V), np.vstack(Y), groups, r_rows=np.arange(len(groups)) < len(self._fix_data))
        self.rec.save(fast2_r_px=self.fast2.r_px)

    def _pursuit(self):
        dur = 15.0 if self.quick else 40.0
        info, _ = yield from self._sweeps(3, "pursuit", dur, "Etape 3 - Poursuite", ["Suivez le point des yeux, sans bouger la tete."],
                                          "Suivez le point des yeux", 1, self.fast, (0.5, 0.75), lag_diag=True)
        self.rec.save(pursuit=info, pursuit_seed=self.seed + 1)

    def _free_head(self):
        """Step 4. C: head free, iris fixed in the eye (aim the dot with the nose). D: head free, iris free.
        Then 4 validation points with the head free, reported apart."""
        p = PROTO
        info_c, _ = yield from self._sweeps(4, "head_pointing", p["pointing_quick_s"] if self.quick else p["pointing_s"], "Etape 4 - Tete libre",
                                ["Gardez les yeux droits devant,", "pointez le point avec le nez."], "Pointez avec le nez, yeux droits", 2,
                                self.fast2, (0.75, 0.84), speeds=p["pointing_speeds"], rest_s=p["pointing_rest_s"])
        self.rec.save(head_pointing=info_c, fast2_used=self.fast2 is not None)
        info, _ = yield from self._sweeps(4, "free_gaze", p["free_quick_s"] if self.quick else p["free_s"], "Etape 4 - Tete libre",
                                          ["Suivez le point naturellement,", "la tete peut suivre."], "Suivez le point naturellement", 3,
                                          self.fast2, (0.84, 0.92))
        self.rec.save(free_gaze=info)
        if self.quick:
            return
        w, h = self.screen
        yield from self._card(4, "Etape 4 - Tete libre", ["Regardez ces points naturellement,", "la tete peut bouger."])
        for k, (fx, fy) in enumerate(FREE_VAL_CELLS):
            tg = Target(fx * w, fy * h, "validation")
            for attempt in range(1, 4):
                tg.attempt = attempt
                ok, _ = yield from self._fixation(tg, 4, "validation", "val_free", need_move=True, use_v2=True, head_free=True)
                if ok:
                    break
        self._frac = 0.95

    def _sweeps(self, step, kind, dur, card, lines, hud, seed_off, checker, span, speeds=None, rest_s=None, lag_diag=False):
        """A moving dot (point-to-point sweeps towards the screen cells with the fewest frames) for `dur` s. Records one trial of `kind` and, after the
        fact, 'lost' trials where the frames cannot be trusted: pause gaps, frames further than R from the dot
        (checker model), and for head_pointing the 4 s chunks where the iris moved. Returns (info, None)."""
        path = SweepPath(self.screen, dur, self.seed + seed_off, speeds, rest_s, cover=self._cover, fps=self.fps or 30.0)
        yield from self._card(step, card, lines)
        tid, t0, spans = self._new_trial(), None, []
        self._paused = False
        while True:
            if self._paused:  # a pause: the dot kept moving, the frames of the gap cannot be labelled
                spans.append(self._pause_span)
                self._paused = False
            t = 0.0 if t0 is None else self._hist[-1][0] - t0
            frame = yield from self._show(View("target", tuple(path.target_at(t)[0]), step=step, block=kind,
                                               progress=span[0] + (span[1] - span[0]) * t / dur,
                                               lines=(f"{hud}  {max(dur - t, 0):.0f} s",)))
            t0 = frame.t if t0 is None else t0
            if frame.t - t0 >= dur:
                break
        t, V, _ear, face = self._window(t0 + 1.5, frame.t)
        status, reasons = "ok", ""
        if kind == "head_pointing" and face.sum() > 30 and V[face][:, 4].std() < PROTO["head_min_std"]:
            status, reasons = "suspect", "head_not_moved"
        self.rec.add_trial(id=tid, step=step, kind=kind, split="train", attempt=1, t_appear=t0, t_win0=t0 + 1.5, t_win1=frame.t,
                           status=status, reasons=reasons)
        for a, b in spans:
            self.rec.add_trial(id=self._new_trial(), step=step, kind="lost", split="", attempt=1, t_win0=a, t_win1=b + 1.0,
                               status="lost", reasons="face_lost")
        info = {"checked": checker is not None}
        lost = np.zeros(len(t), bool)
        if checker is not None and face.sum() > 30:
            pred = np.full((len(t), 2), np.nan)
            pred[face] = checker.predict(V[face])
            lost = pursuit_lost(t, np.hypot(*(pred - path.target_at(t - t0 - LAG_PRIOR_S)).T), checker.r_px)
            self._add_lost(t, lost, step, "far_from_dot")
            info["lost_frac"] = info["pursuit_lost_frac"] = float(lost.sum() / len(t))
            if lag_diag and (face & ~lost).sum() > 90:
                info["lag_diag"] = lag_diagnostic(t, pred, face & ~lost, lambda g: path.target_at(g - t0))
        uv = np.c_[(V[:, 0] + V[:, 2]) / 2, (V[:, 1] + V[:, 3]) / 2]
        good = face & ~lost
        if kind == "pursuit" and good.sum() > 30:
            self._iris_std = float(uv[good, 0].std())  # horizontal only: the vertical iris range is ~2 px, its std is noise
        if kind == "head_pointing" and self._iris_std and good.sum() > 30:  # did the eyes really stay still?
            moved = np.zeros(len(t), bool)
            for c0 in np.arange(t[0], t[-1], 4.0):
                chunk = good & (t >= c0) & (t < c0 + 4.0)
                if chunk.sum() > 10 and uv[chunk, 0].std() > PROTO["iris_fixed_ratio"] * self._iris_std:
                    moved |= chunk
            self._add_lost(t, moved, step, "iris_moved")
            info["iris_moved_frac"] = float(moved.sum() / max(good.sum(), 1))
            good = good & ~moved
        if good.any():  # the frames kept are what the next sweep counts on
            add_cover(self._cover, path.target_at(t[good] - t0 - LAG_PRIOR_S), self.screen)
        self.rec.save(cover_frames=self._cover.round().tolist())
        return info, None

    def _add_lost(self, t, mask, step, reason):
        i = 0
        while i < len(t):
            if mask[i]:
                j = i
                while j < len(t) and mask[j]:
                    j += 1
                self.rec.add_trial(id=self._new_trial(), step=step, kind="lost", split="", attempt=1, t_win0=t[i], t_win1=t[j - 1],
                                   status="lost", reasons=reason)
                i = j
            else:
                i += 1

    # ---- step 4: drift check
    def _drift(self):
        w, h = self.screen
        yield from self._card(5, "Etape 5 - Controle", ["Quelques points pour verifier la stabilite."])
        corners = [t for t in session_plan(self.screen, self.seed, self.quick) if t.kind == "validation"
                   and (t.x < 0.2 * w or t.x > 0.8 * w) and (t.y < 0.2 * h or t.y > 0.8 * h)]
        todo = [(Target(w / 2, h / 2, "validation"), self.centre_vec)]
        for tg in corners[: 2 if self.quick else 4]:
            todo.append((tg, self._val_vec.get((round(tg.x), round(tg.y)))))
        drifts = []
        for k, (tg, ref) in enumerate(todo):
            for attempt in range(1, 4):
                tg.attempt = attempt
                ok, res = yield from self._fixation(tg, 5, "drift", "drift", need_move=False)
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
        if m.get("free_head_n"):
            notes[0] += f" ; tete libre {m['free_head_median_px']:.0f} px"
        if report.median_pct > WARN_PCT:
            notes.append("Precision faible : R pour refaire")
        if m.get("drift_alert"):
            notes.append("La posture a change pendant la calibration")
        if m.get("blink_margin_warning"):
            notes.append("Clignements peu distincts : lumiere ou camera ?")
        if m.get("pursuit", {}).get("pursuit_lost_frac", 0) > 0.3:
            notes.append("Poursuite : le regard a souvent quitte le point")
        for key, label in (("head_pointing", "Pointage au nez"), ("free_gaze", "Tete libre")):
            if m.get(key, {}).get("lost_frac", 0) > 0.3 or m.get(key, {}).get("iris_moved_frac", 0) > 0.3:
                notes.append(f"{label} : trop de frames ecartees (yeux bouges ou hors du point)")
        if m.get("failed_targets"):
            notes.append(f"{len(m['failed_targets'])} points non valides (ignores)")
        return notes if len(notes) > 1 else [*notes, "Calibration correcte"]

    # ---- end: fit and report
    def _finish(self):
        yield View("card", title="Calcul du modele...", step=5, progress=1.0)
        s = self.rec.as_session()
        model, report, rows = fit_session(s, self.kind, self.history)
        drift, _ = split_error_px(s, model, "drift")
        free, rows_free = split_error_px(s, model, "val_free")
        meta = {"val_median_px": report.median_px, "val_p90_px": report.p90_px, "n_val": report.n_points,
                "cv_error_px": model.cv_error_px, "n_history": model.n_history, "drift_px": drift, "free_head_median_px": free, "free_head_n": len(rows_free),
                "drift_alert": bool(drift > PROTO["drift_alert_ratio"] * report.median_px)}
        self.status = "complet"
        self.rec.save(**meta)
        self.result = {"model": model, "report": report, "rows": rows, "rows_free": rows_free, "meta": self.rec.meta,
                       "notes": self._notes(report)}
        while True:
            frame = yield View("final", title="Calibration terminee", lines=("Espace : demarrer   R : refaire   Echap : quitter",), step=5,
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


