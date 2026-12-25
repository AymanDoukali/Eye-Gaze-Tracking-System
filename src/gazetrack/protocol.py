"""Logic of the calibration protocol, without UI or camera: plan, fixation gate, head and pursuit checks.

Everything here is a pure function or a small state machine fed with frames, so it is tested with
simulated users. Feature vectors are the 6 of `features.FEATURE_NAMES` (iris u/v right, left, head x/y)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from gazetrack.config import BLINK_PAD_BEFORE_S, PROTO
from gazetrack.features import pad_blink_cores
from gazetrack.model import build_pipeline

EYE = slice(0, 4)  # iris columns of a feature vector
HEAD = slice(4, 6)  # head forward-axis columns


# ---------------------------------------------------------------- plan
@dataclass
class Target:
    x: float
    y: float
    kind: str            # "fixation" (train) | "validation"
    anchor: bool = False  # one of the 9 first fixations: they build the fast model that checks the others
    id: int = 0
    attempt: int = 1


def _order(points: list[Target], first: Target | None, rng, min_dist: float, prev=None) -> list[Target]:
    """Random order where consecutive targets are at least `min_dist` apart. A random walk can dead-end
    (only near targets left), so it restarts; if none of 500 tries is perfect, the best one is kept."""
    best, best_gap = None, -1.0
    for _ in range(500):
        left, out, last, gap = list(points), [], prev, np.inf
        if first is not None:
            left.remove(first)
            out.append(last := first)
        while left:
            far = [p for p in left if last is None or np.hypot(p.x - last.x, p.y - last.y) >= min_dist]
            nxt = far[rng.integers(len(far))] if far else max(left, key=lambda p: np.hypot(p.x - last.x, p.y - last.y))
            gap = min(gap, np.hypot(nxt.x - last.x, nxt.y - last.y)) if last is not None else gap
            left.remove(nxt)
            out.append(last := nxt)
        if gap >= min_dist:
            return out
        if gap > best_gap:
            best, best_gap = out, gap
    return best


def session_plan(screen_size, seed: int = 0, quick: bool = False) -> list[Target]:
    """Fixation targets in the order they are shown.

    Full: a 5x5 grid of nodes (margin 5 %, random offset <= 1/4 step: corners included) + 8 validation
    points at the centres of cells (4 near the corners, 4 near the middle). Quick: the 9 anchors + 4
    corner validation points. The 9 anchors (nodes 0, 2, 4 of each axis, centre first) come first, then
    the rest shuffled; two consecutive targets are always >= min_jump x diagonal apart: a smaller jump
    is invisible in the features (1 px of iris ~ 500 px of screen) and a stale gaze would pass."""
    p = PROTO
    w, h = screen_size
    rng = np.random.default_rng(seed)
    n, m = p["nodes"], p["margin"]
    axis = np.linspace(m, 1 - m, n)
    step = axis[1] - axis[0]
    centre = n // 2
    nodes = []
    for j in range(n):
        for i in range(n):
            quick_skip = quick and not (i % 2 == 0 and j % 2 == 0)
            if quick_skip:
                continue
            dx, dy = (0.0, 0.0) if (i, j) == (centre, centre) else rng.uniform(-p["jitter"], p["jitter"], 2) * step
            x, y = np.clip([axis[i] + dx, axis[j] + dy], m, 1 - m)
            nodes.append((i, j, Target(x * w, y * h, "fixation", anchor=i % 2 == 0 and j % 2 == 0)))
    c = p["val_cells"]
    cell = (np.arange(c) + 0.5) / c
    edge, mid = (0, c - 1), (c // 2 - 1, c // 2)
    cells = [(i, j) for j in edge for i in edge] + ([] if quick else [(i, j) for j in mid for i in mid])
    val = [Target(cell[i] * w, cell[j] * h, "validation") for i, j in cells]
    anchors = [t for _, _, t in nodes if t.anchor]
    first = next(t for i, j, t in nodes if (i, j) == (centre, centre))
    md = p["min_jump"] * np.hypot(w, h)
    head = _order(anchors, first, rng, md)
    plan = head + _order([t for _, _, t in nodes if not t.anchor] + val, None, rng, md, prev=head[-1])
    for k, t in enumerate(plan):
        t.id = k
    return plan


def local_error(screen_size, seen, points) -> np.ndarray:
    """(m,) px: the error measured around each of `points`, a mean of `seen` (n, 3: x, y px, error px) weighted by proximity."""
    scale = np.asarray(screen_size, float)
    P, S = np.asarray(points, float) / scale, np.asarray(seen, float)
    near = np.exp(-(((P[:, None] - S[None, :, :2] / scale) / 0.2) ** 2).sum(2) / 2)
    return near @ S[:, 2] / near.sum(1)


def refresh_targets(screen_size, seen, n: int = 6, seed: int = 0, candidates=None) -> list[Target]:
    """The `n` dots of a live refresh: far from each other, and first where the model is weak. `seen`: (m, 3) x, y px and error px
    of the targets already measured. `candidates` (px): default the 5x5 nodes of the calibration, shifted at random."""
    if candidates is None:
        candidates = [(t.x, t.y) for t in session_plan(screen_size, seed) if t.kind == "fixation"]
    P, scale = np.asarray(candidates, float), np.asarray(screen_size, float)
    weak = local_error(screen_size, seen, P)
    chosen = [int(weak.argmax())]
    while len(chosen) < n:
        gap = np.hypot(*((P[:, None] - P[chosen]) / scale).T).min(0)  # 0 for those already chosen
        chosen.append(int((gap * weak).argmax()))
    dots = [Target(*P[i], "fixation", id=k) for k, i in enumerate(chosen)]
    return _order(dots, None, np.random.default_rng(seed), PROTO["min_jump"] * np.hypot(*screen_size))


class TrialQueue:
    """Targets still to show. A failed anchor is redone at once (the fast model depends on it), any other
    goes to the end; after `max_retries` retries the target is given up (status failed)."""

    def __init__(self, plan: list[Target]):
        self._q = deque(plan)
        self.failed: list[Target] = []

    def __len__(self):
        return len(self._q)

    def next(self) -> Target:
        return self._q.popleft()

    @property
    def anchors_left(self) -> bool:
        return any(t.anchor for t in self._q)

    def report(self, target: Target, ok: bool) -> None:
        if ok:
            return
        if target.attempt > PROTO["max_retries"]:
            self.failed.append(target)
            return
        target.attempt += 1
        (self._q.appendleft if target.anchor else self._q.append)(target)


# ---------------------------------------------------------------- fast model
def _axis_features(V: np.ndarray, head: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Iris only by default. With the head still during the anchors its features are pure noise to a ridge, and
    when the posture then changes (head trials, pursuit) they extrapolate wildly: on a real session the median
    pursuit error was 1378 px with them, 316 px without. `head=True` once head trials exist (FastModel v2)."""
    V = np.atleast_2d(V)
    u, v = ((V[:, 0] + V[:, 2]) / 2)[:, None], ((V[:, 1] + V[:, 3]) / 2)[:, None]
    return (np.c_[u, V[:, 4]], np.c_[v, V[:, 5]]) if head else (u, v)


class FastModel:
    """Two ridge models (x <- mean iris u, y <- mean iris v) on one vector per fixation.
    Built after the 9 anchors, it only decides whether a later fixation is plausible, with radius R.
    `head=True` (v2): also the head's forward axis, fitted once the head trials made it vary.
    Fitted ONLY on the current session's data, never on the history of earlier sessions."""

    def __init__(self, screen_size, head: bool = False):
        self.screen_size = np.array(screen_size, float)
        self.head = head
        self.r_px = np.inf

    def _fit(self, V, Y):
        fx, fy = _axis_features(V, self.head)
        return build_pipeline(1.0).fit(fx, Y[:, 0]), build_pipeline(1.0).fit(fy, Y[:, 1])

    def fit(self, V, Y, groups=None, r_rows=None) -> FastModel:
        """V: (n, 6) feature vectors, Y: (n, 2) targets in px. `groups`: one id per row, the residual that sets
        R is leave-one-group-out (default: one row = one group). `r_rows`: mask of the rows whose residuals set R (default
        all): the head trials have a constant target, so their residuals are tiny and would shrink R below the real error
        of a moving dot (R 339 px flagged 59 % of a good step 4)."""
        V, Y = np.asarray(V, float), np.asarray(Y, float)
        groups = np.arange(len(V)) if groups is None else np.asarray(groups)
        self._mx, self._my = self._fit(V, Y)
        loo = np.zeros(len(V))
        for g in np.unique(groups):
            out = groups == g
            mx, my = self._fit(V[~out], Y[~out])
            fx, fy = _axis_features(V[out], self.head)
            loo[out] = np.hypot(mx.predict(fx) - Y[out, 0], my.predict(fy) - Y[out, 1])
        self.loo_px = loo
        diag = float(np.hypot(*self.screen_size))
        loo = loo if r_rows is None else loo[np.asarray(r_rows, bool)]
        self.r_px = float(np.clip(PROTO["r_loo_mult"] * np.median(loo), PROTO["r_min_frac"] * diag, PROTO["r_max_frac"] * diag))
        return self

    def predict(self, V) -> np.ndarray:
        fx, fy = _axis_features(V, self.head)
        return np.c_[self._mx.predict(fx), self._my.predict(fy)]

    def error_px(self, V, target_xy) -> np.ndarray:
        return np.hypot(*(self.predict(V) - np.asarray(target_xy, float)).T)


# ---------------------------------------------------------------- fixation gate
@dataclass
class GateResult:
    ok: bool
    reasons: list = field(default_factory=list)
    t_move: float | None = None   # the displacement was seen
    t_win0: float | None = None   # the eye landed: the window starts
    t_win1: float | None = None
    vec: np.ndarray | None = None  # median feature vector of the valid frames of the window
    dispersion: float = np.nan     # in sigma0
    valid_frac: float = np.nan
    err_px: float = np.nan         # distance of the fast-model prediction to the target


class FixationGate:
    """Decides, from the frames after a target appeared, whether the eye really sat on it.

    Appearance -> displacement seen (mean of 5 frames > displace_sigma x sigma0 away from before) ->
    landing (gaze still for landing_s) -> window of window_s -> accepted when enough frames are valid
    (face, outside the blink mask computed from the window itself: the eye does not move, so the 75th percentile of
    its EAR (robust to a long closure) is the open-eye reference at this height; the window is extended up to twice its length for that), the dispersion is small, and, for training targets
    once a fast model exists, the prediction is within R of the target. Timeout -> result not ok.
    Head free (`start(head_free=True)`): the head moving also counts as the jump (the iris compensates and moves little),
    and the eye lands only once the head is still too, otherwise the window opens while the head still turns.
    shortcut: the displacement is not checked for its direction, only its size."""

    def __init__(self, sigma: np.ndarray, rho: float):
        self.sigma = np.maximum(np.asarray(sigma, float), 1e-6)
        self.rho = rho
        self._past: deque = deque(maxlen=60)  # frames before the target appeared
        self._frames: list = []
        self._phase = "idle"

    def push(self, t: float, vec, ear: float, face: bool) -> GateResult | None:
        """Feed every frame. Returns the result once decided, None before."""
        fr = (t, np.asarray(vec, float) if face else None, ear, face)
        if self._phase == "idle":
            self._past.append(fr)
            return None
        self._frames.append(fr)
        p = PROTO
        if self._phase == "move":
            recent = [f[1] for f in self._frames[-5:] if f[3]]
            if self._base is not None and len(recent) == 5:
                d = (np.mean(recent, axis=0) - self._base) / self.sigma
                if np.sqrt(np.mean(d[EYE] ** 2)) > p["displace_sigma"] or (
                        self._head_free and np.sqrt(np.mean(d[HEAD] ** 2)) > p["head_displace_sigma"]):
                    self._t_move, self._phase, self._still0 = t, "land", None
            if self._phase == "move" and t - self._t0 > p["timeout_s"]:
                return self._end(False, ["no_displacement"])
        if self._phase == "land":
            prev = self._frames[-2] if len(self._frames) > 1 else None
            moved = (not face) or prev is None or not prev[3]
            if not moved:
                dv = (fr[1] - prev[1]) / self.sigma
                moved = np.sqrt(np.mean(dv[EYE] ** 2)) > 2.5 or (  # pure noise gives ~1.4
                    self._head_free and np.sqrt(np.mean(dv[HEAD] ** 2)) > p["head_still_sigma"])
            if moved or t - self._t0 < 0.35:  # no landing before a human reaction time (nothing seen to wait for)
                self._still0 = None
            elif self._still0 is None:
                self._still0 = prev[0]
            if self._still0 is not None and t - self._still0 >= p["landing_s"]:
                self._t_win0, self._phase = self._still0, "window"
            elif t - self._t0 > p["timeout_s"]:
                return self._end(False, ["no_landing"])
        if self._phase == "window" and t - self._t_win0 >= p["window_s"]:
            # a blink masks ~0.4 s around it: wait (up to twice the window) until enough valid frames are in
            return self._decide(final=t - self._t_win0 >= 2 * p["window_s"])
        return None

    @property
    def progress(self) -> float:
        """0..1 filling of the ring: how much of the window is recorded."""
        if self._phase != "window" or not self._frames:
            return 0.0
        return min(1.0, (self._frames[-1][0] - self._t_win0) / PROTO["window_s"])

    def start(self, t: float, median_disp: float | None = None, plausible=None, need_move: bool = True,
              head_free: bool = False) -> None:
        """The target has just appeared. `median_disp`: median dispersion (sigma0) of the fixations already
        accepted at this height. `need_move=False`: the eye is already near (no jump to detect). `plausible(vec) -> (within R, distance px)`: fast model, None before it exists.
        `head_free`: the head moves during this target (step 4). Without frames just before (after a sweep or a card)
        there is nothing to compare with: no jump is required, the landing and the checks still apply."""
        before = [f[1] for f in self._past if f[3] and t - 0.4 <= f[0] <= t]
        self._base = np.median(before, axis=0) if len(before) >= 3 else None
        need_move = need_move and self._base is not None
        self._head_free = head_free
        self._t0, self._phase, self._frames = t, "move" if need_move else "land", []
        self._median_disp, self._plausible = median_disp, plausible
        self._t_move = None if need_move else t  # no jump to see (first target, retry of an unsteady one)
        self._still0 = None
        self._t_win0 = None

    def _end(self, ok, reasons, **kw) -> GateResult:
        self._phase = "idle"
        self._past = deque(self._frames[-60:], maxlen=60)  # the next target's "before" is this fixation
        return GateResult(ok, reasons, self._t_move, self._t_win0, **kw)

    def _decide(self, final: bool) -> GateResult | None:
        p = PROTO
        t_now = self._frames[-1][0]  # the last frames cannot be judged yet: a blink may still start (pre-pad)
        win = [f for f in self._frames if self._t_win0 <= f[0] <= t_now - BLINK_PAD_BEFORE_S]
        t = np.array([f[0] for f in win])
        face = np.array([f[3] for f in win])
        ear = np.array([f[2] if f[3] else np.nan for f in win])
        core = face & (ear < self.rho * np.nanpercentile(ear, 75)) if face.any() else face
        valid = face & ~pad_blink_cores(t, core)
        frac = float(valid.mean())
        kw = {"t_win1": float(t[-1]), "valid_frac": frac}
        reasons = []
        valid_s = valid.sum() * (t[-1] - t[0]) / max(len(t) - 1, 1) if len(t) > 1 else 0.0  # seconds of valid frames
        if valid_s < p["min_valid"] * p["window_s"] or valid.sum() < 5:
            return self._end(False, ["few_valid_frames"], **kw) if final else None
        V = np.array([f[1] for f, v in zip(win, valid, strict=True) if v])
        med = np.median(V, axis=0)
        disp = float(np.mean(1.4826 * np.median(np.abs(V[:, EYE] - med[EYE]), axis=0) / self.sigma[EYE]))
        limit = max(p["disp_floor_sigma"], p["disp_ratio"] * (self._median_disp or 0.0))
        if disp > limit:
            reasons.append("dispersion")
        err = np.nan
        if self._plausible is not None:
            near, err = self._plausible(med)
            if not near:
                reasons.append("implausible")
        return self._end(not reasons, reasons, vec=med, dispersion=disp, err_px=err, **kw)


def calibrate_rho(pos_ratios, neg_ratios) -> tuple[float, float]:
    """Blink threshold of this person: EAR/open-eye-EAR of the requested blinks (positives) against the
    5th percentile of the same ratio on fixations of the bottom row (negatives: open eyes looking down).
    rho sits 65 % of the way from the positives to the negatives (spontaneous blinks are shallower than
    requested ones), clamped to 0.35-0.65. Returns (rho, margin); a margin under 0.25 is a warning."""
    pos, neg = float(np.median(pos_ratios)), float(np.percentile(neg_ratios, 5))
    return float(np.clip(pos + 0.65 * (neg - pos), 0.35, 0.65)), neg - pos


# ---------------------------------------------------------------- head trials
# MediaPipe's face-oval landmarks in drawing order: the head silhouette of the guide.
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
             150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
# (name, instruction, shift in face radii (+ = to the user's right on the mirrored screen), size ratio): the poses of step 2.
GUIDE_POSES = (("left", "Penchez-vous a gauche", -1.0, 0.0), ("right", "Penchez-vous a droite", 1.0, 0.0),
               ("forward", "Penchez-vous vers l'ecran", 0.0, 1.0), ("back", "Reculez", 0.0, -1.0))


class HeadGuide:
    """Silhouette to follow. The reference is the user's own face outline (36 landmarks, camera image px) in the posture
    of the first step; the ghost is that outline moved sideways (`dx` x the face radius x guide_shift) or scaled
    (1 + `scale` x guide_scale). `update` says whether the live outline sits on the ghost; once it has for
    guide_hold_s the pose is `done`. Position and size of the outline come from the 36 points, which are steadier than the
    head angles (0.3 % of the size over 1.5 s on a real session), so a tight tolerance is fair."""

    def __init__(self, ref, dx: float, scale: float, tol_pos: float | None = None, tol_scale: float | None = None):
        """`tol_pos`, `tol_scale`: tolerances (face radii, share of the size); default: the guide's. A sideways lean brings the
        head 2-3 % closer to the camera, so its size tolerance is wider."""
        self.ref = np.asarray(ref, float)
        self.tol_pos = PROTO["guide_tol_pos"] if tol_pos is None else tol_pos
        side = dx != 0 and scale == 0
        self.tol_scale = tol_scale if tol_scale is not None else PROTO["guide_tol_scale_side" if side else "guide_tol_scale"]
        self.c0, self.r0 = self.ref.mean(axis=0), self._radius(self.ref)
        self.shift = dx * PROTO["guide_shift"] * self.r0
        self.ratio = 1.0 + scale * PROTO["guide_scale"]
        self.matched, self.held, self.done, self._since = False, 0.0, False, None

    @staticmethod
    def _radius(oval) -> float:
        return float(np.linalg.norm(oval - oval.mean(axis=0), axis=1).mean())

    @property
    def ghost(self) -> np.ndarray:
        return self.c0 + self.ratio * (self.ref - self.c0) + [self.shift, 0.0]

    def update(self, t: float, oval) -> bool:
        """`oval`: live outline (36, 2) in the same image px, None when there is no face."""
        ok = False
        if oval is not None:
            oval = np.asarray(oval, float)
            off = np.hypot(*(oval.mean(axis=0) - self.c0 - [self.shift, 0.0])) / self.r0
            ok = off < self.tol_pos and abs(self._radius(oval) / self.r0 - self.ratio) < self.tol_scale
        self._since = (t if self._since is None else self._since) if ok else None
        self.matched, self.held = ok, 0.0 if self._since is None else t - self._since
        self.done = self.done or self.held >= PROTO["guide_hold_s"]
        return ok

    def hint(self, oval) -> str:
        """What the user must do to put the live outline on the ghost: the largest error first."""
        if oval is None:
            return "Placez votre visage devant la camera"
        oval = np.asarray(oval, float)
        size = self._radius(oval) / self.r0 / self.ratio - 1  # > 0: closer to the camera than the ghost
        d = (self.c0 + [self.shift, 0.0] - oval.mean(axis=0)) / self.r0  # where the ghost is, in face radii
        if abs(size) / self.tol_scale > np.hypot(*d) / self.tol_pos:
            return "Reculez un peu" if size > 0 else "Rapprochez-vous"
        if abs(d[0]) >= abs(d[1]):
            return "Decalez-vous vers la gauche" if d[0] < 0 else "Decalez-vous vers la droite"
        return "Placez-vous plus haut" if d[1] < 0 else "Placez-vous plus bas"


def head_compensation(V: np.ndarray) -> float:
    """Correlation between the mean iris u and the head's horizontal axis on a head trial (eyes held on a
    fixed target): the iris counter-rotates, so it is negative (-0.8 on real data when the head moves);
    above head_corr the eye followed the head. NaN when the head hardly moved. Horizontal only: the
    vertical correlation was positive whichever way the eyes behaved (lids and camera angle)."""
    V = np.asarray(V, float)
    u = (V[:, 0] + V[:, 2]) / 2
    return float(np.corrcoef(u, V[:, 4])[0, 1]) if V[:, 4].std() > PROTO["head_min_std"] and u.std() > 0 else np.nan


# ---------------------------------------------------------------- pursuit
def _cells(xy, screen_size, n: int):
    """(row, column) of the n x n screen cell of each point (rows from the top)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return (np.clip((xy[:, 1] / screen_size[1] * n).astype(int), 0, n - 1),
            np.clip((xy[:, 0] / screen_size[0] * n).astype(int), 0, n - 1))


def add_cover(cover: np.ndarray, xy, screen_size, frames: float = 1.0) -> None:
    """Count `frames` usable frames for each point of `xy` in the cells of `cover` (n x n)."""
    i, j = _cells(xy, screen_size, cover.shape[0])
    np.add.at(cover, (i, j), frames)


class SweepPath:
    """Point-to-point sweeps (cosine speed profile, rest at each end): starts and stops are sharp, which a slow
    sinusoid does not give. `target_at(t)` for t seconds since the start.

    Without `cover` the end points are random, which piles the frames up in the middle of the screen (random segments cross
    it; on a real session the centre cell had 35 times the frames of an edge cell). With `cover` ((n, n) usable frames
    already collected per screen cell, rows from the top) each end point is the best of cover_candidates random ones: the
    one whose route and destination cross the cells furthest from cover_target frames. The frames a planned segment
    will give are counted as it is planned, so the next segment goes elsewhere. `fps`: camera rate, for that count."""

    def __init__(self, screen_size, duration_s: float, seed: int = 0, speeds=None, rest_s: float | None = None,
                 cover=None, fps: float = 30.0):
        p, rng = PROTO, np.random.default_rng(seed)
        speeds, rest_s = p["sweep_speeds"] if speeds is None else speeds, p["sweep_rest_s"] if rest_s is None else rest_s
        w, h = screen_size
        cover = None if cover is None else np.array(cover, float)
        a = np.array([0.1 * w, 0.12 * h]) if cover is None else self._least_covered_start(rng, cover, screen_size)
        segs, t = [(0.0, 1.5, a, a)], 1.5
        while t < duration_s + 3:
            if cover is None:
                while True:
                    b = np.array([(0.07 + 0.86 * rng.random()) * w, (0.1 + 0.8 * rng.random()) * h])
                    if np.hypot(*(b - a)) >= p["sweep_min_px"]:
                        break
            else:
                b = self._least_covered_end(a, rng, cover, screen_size)
            d = max(1.0, np.hypot(*(b - a)) / rng.choice(speeds))
            if cover is not None and t < duration_s:  # the lead-in and the tail past the end give no frame
                e = (1 - np.cos(np.pi * np.linspace(0, 1, max(int(d * fps), 2)))) / 2
                add_cover(cover, np.vstack([a + (b - a) * e[:, None], np.tile(b, (int(rest_s * fps), 1))]), screen_size)
            segs += [(t, t + d, a, b), (t + d, t + d + rest_s, b, b)]
            t += d + rest_s
            a = b
        self.t1 = np.array([s[1] for s in segs])
        self.t0 = np.array([s[0] for s in segs])
        self.a = np.array([s[2] for s in segs])
        self.b = np.array([s[3] for s in segs])

    @staticmethod
    def _least_covered_start(rng, cover, screen_size) -> np.ndarray:
        """Centre (a little jittered) of the emptiest cell: the dot waits there during the lead-in, which gives no frame."""
        n, (w, h) = cover.shape[0], screen_size
        i, j = divmod(int(rng.choice(np.flatnonzero(cover.ravel() <= cover.min() + 1e-9))), n)
        x, y = (np.array([j, i]) + 0.5 + rng.uniform(-0.25, 0.25, 2)) / n * [w, h]
        return np.array([np.clip(x, 0.05 * w, 0.95 * w), np.clip(y, 0.06 * h, 0.94 * h)])

    @staticmethod
    def _least_covered_end(a, rng, cover, screen_size) -> np.ndarray:
        w, h = screen_size
        target = PROTO["cover_target"]
        best, score = np.array([w, h]) - a, -1.0  # (the opposite point if no candidate is far enough: impossible on a real screen)
        for _ in range(PROTO["cover_candidates"]):
            b = np.array([(0.05 + 0.9 * rng.random()) * w, (0.06 + 0.88 * rng.random()) * h])
            if np.hypot(*(b - a)) < PROTO["sweep_min_px"]:
                continue
            i, j = _cells(a + (b - a) * np.linspace(0, 1, 25)[:, None], screen_size, cover.shape[0])
            deficit = (np.maximum(target - cover[i, j], 0) / target) ** 2  # squared: a nearly empty cell weighs more than a half-full one
            if (sc := deficit.mean() + 0.5 * deficit[-1]) > score:
                best, score = b, sc
        return best

    def target_at(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float))
        i = np.minimum(np.searchsorted(self.t1, t, "right"), len(self.t1) - 1)
        k = np.clip((t - self.t0[i]) / (self.t1[i] - self.t0[i]), 0, 1)
        e = ((1 - np.cos(np.pi * k)) / 2)[:, None]
        return self.a[i] + (self.b[i] - self.a[i]) * e


def pursuit_lost(t, err_px, r_px: float, min_s: float = 0.3) -> np.ndarray:
    """Frames where the fast model is further than R from the dot for more than `min_s`: the eye was
    somewhere else. NaN errors (no face) end a run without being flagged."""
    bad = np.nan_to_num(np.asarray(err_px, float), nan=0.0) > r_px
    lost = np.zeros(len(t), bool)
    i = 0
    while i < len(t):
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < len(t) and bad[j]:
            j += 1
        if t[j - 1] - t[i] >= min_s:
            lost[i:j] = True
        i = j
    return lost


def lag_diagnostic(t, pred_xy, ok, target_fn, block_s: float = 8.0, fs: float = 30.0, max_lag_s: float = 0.5) -> dict:
    """Cross-correlation of the velocity of the predicted gaze with the dot's: lag of the best match, overall
    and per block of ~block_s. It is only a diagnostic: with a webcam the blocks disagree (`iqr_s` large),
    so labels use the fixed reference lag. Returns {lag_s, blocks_s, iqr_s}."""
    t, ok = np.asarray(t, float), np.asarray(ok, bool)
    if ok.sum() < 10:  # nothing usable (every frame flagged lost): no diagnostic, not a crash
        return {"lag_s": float("nan"), "blocks_s": [], "iqr_s": float("nan")}
    g = np.arange(t[0], t[-1], 1 / fs)
    pred = np.c_[np.interp(g, t[ok], np.asarray(pred_xy)[ok, 0]), np.interp(g, t[ok], np.asarray(pred_xy)[ok, 1])]
    near = np.array([np.abs(t[ok] - x).min() < 2 / fs * 3 for x in g]) if ok.any() else np.zeros(len(g), bool)
    k = int(0.2 * fs)  # velocity over +-0.2 s
    vp = (pred[2 * k:] - pred[:-2 * k]) / 0.4
    vt = (target_fn(g[2 * k:]) - target_fn(g[:-2 * k])) / 0.4
    good = near[2 * k:] & near[:-2 * k]
    lags = np.arange(0, int(max_lag_s * fs) + 1)

    def best(lo, hi):
        sc = []
        for L in lags:  # the eye at j follows the dot at j - L
            a, b, m = vp[lo + L:hi], vt[lo:hi - L], good[lo + L:hi] & good[lo:hi - L]
            sc.append(np.nan if m.sum() < 10 else (a[m] * b[m]).sum() / np.sqrt((a[m] ** 2).sum() * (b[m] ** 2).sum()))
        return lags[int(np.nanargmax(sc))] / fs if not np.all(np.isnan(sc)) else np.nan

    n = len(vp)
    nb = max(2, round((t[-1] - t[0]) / block_s))
    blocks = [best(b * n // nb, (b + 1) * n // nb) for b in range(nb)]
    q = np.nanpercentile(blocks, [25, 75]) if not np.all(np.isnan(blocks)) else [np.nan, np.nan]
    return {"lag_s": best(0, n), "blocks_s": blocks, "iqr_s": float(q[1] - q[0])}
