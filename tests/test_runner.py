"""The whole protocol against a simulated user: no camera, no window, virtual time."""
from collections import deque
from types import SimpleNamespace

import numpy as np

from gazetrack.protocol import FACE_OVAL
from gazetrack.runner import Frame, Runner
from gazetrack.session import SessionRecorder, labelled_frames, load_session3

SCREEN = (1920, 1080)
DT = 1 / 30


class SimUser:
    """Looks at the target 0.25 s after it moves (0.12 s behind it during the pursuit), sits on the head silhouette
    when it is shown, blinks every few seconds and when the dot turns blue. Features are a linear
    function of the gaze (iris) and head, plus noise, like the real ones. `shift`: the whole face sits this many
    camera px lower from the first step on, not during the preparation."""

    def __init__(self, seed=0, face_lost_at=None, shift=0.0):
        self.rng = np.random.default_rng(seed)
        self.g = np.array(SCREEN, float) / 2
        self.seen, self.target, self.t, self.idx = deque(maxlen=60), None, 100.0, 0
        self.blink_until, self.next_blink, self.offset = -1.0, 103.0, np.zeros(2)
        self.face_lost_at = face_lost_at
        self.head = np.zeros(2)
        self.shift = shift

    def _gaze(self, view):
        if view.target is not None:
            if self.target is None or np.hypot(*(np.array(view.target) - self.target)) > 1:
                self.offset = self.rng.normal(scale=35, size=2)
            self.target = np.array(view.target, float)
        self.seen.append((self.t, self.target))
        lag = 0.12 if view.step == 3 else 0.25
        past = [p for tt, p in self.seen if tt <= self.t - lag and p is not None]
        goal = (past[-1] if past else self.g) + (0 if view.step == 3 else self.offset)
        self.g = self.g + (goal - self.g) * (0.5 if view.step == 3 else 0.7)  # a saccade takes ~3 frames
        return self.g

    def frame(self, view) -> Frame:
        self.t += DT
        self.idx += 1
        key = 32 if view.kind in ("card", "prep", "final") and self.idx % 3 == 0 else None
        g = self._gaze(view)
        if view.kind == "gauge":
            a = 2 * np.pi * (self.t % 3.0) / 3.0
            self.head = 0.12 * np.array([np.cos(a), np.sin(a)])
        elif view.block in ("head_pointing", "free_gaze"):  # the head follows the dot: all of it (iris stays put) or half
            share = 1.0 if view.block == "head_pointing" else 0.5
            self.head = share * np.array([1.34 * (g[0] / SCREEN[0] - 0.5), 1.25 * (g[1] / SCREEN[1] - 0.5)]) + self.rng.normal(scale=0.003, size=2)
        else:
            self.head = self.rng.normal(scale=0.003, size=2)
        if view.cue and self.blink_until < self.t - 1:
            self.blink_until = self.t + 0.25
        if self.t > self.next_blink:
            self.blink_until, self.next_blink = self.t + 0.17, self.t + self.rng.uniform(2.5, 6)
        blink = self.t < self.blink_until
        if self.face_lost_at and self.face_lost_at <= self.t < self.face_lost_at + 1.5:
            return Frame(self.t, self.idx, None, key)
        gx, gy = g[0] / SCREEN[0] - 0.5, g[1] / SCREEN[1] - 0.5
        n = self.rng.normal(scale=0.0015, size=4)
        u, v = 0.067 * gx - 0.05 * self.head[0], 0.05 * gy - 0.04 * self.head[1]
        vec = np.array([u + n[0], v + n[1], u + n[2], v + n[3], *self.head])
        ear = (0.30 - 0.07 * (gy + 0.5)) * (0.12 if blink else 1.0) + self.rng.normal(scale=0.004)
        if blink:
            vec[:4] += self.rng.normal(scale=0.01, size=4)  # the iris landmarks are garbage while the lid moves
        extra = np.array([0, 0, 0, 40, 45, 45, ear])
        a = np.linspace(0, 2 * np.pi, len(FACE_OVAL), endpoint=False)
        centre = np.array([640.0, 360.0 + (self.shift if view.step >= 1 else 0.0)])
        oval = centre + 120.0 * np.c_[np.cos(a), np.sin(a)]  # the face outline, in the camera image
        if view.kind == "gauge" and view.guide is not None:  # sits on the model silhouette: screen px back to camera px
            oval = view.guide[0] - np.array(view.target) + centre
        points = np.zeros((478, 3))
        points[list(FACE_OVAL), :2] = oval + self.rng.normal(scale=0.3, size=oval.shape)
        raw = SimpleNamespace(points=points, pose=np.eye(4), blendshapes=None)
        return Frame(self.t, self.idx, SimpleNamespace(vector=vec, extra=extra, ear=ear, raw=raw), key, 120.0)


def _drive(tmp_path, quick, user):
    rec = SessionRecorder(tmp_path / "calibration-sim.npz", SCREEN)
    runner = Runner(SCREEN, rec, quick=quick, kind="ridge")
    run = runner.run()
    view, kinds = next(run), set()
    t0 = user.t
    while True:
        kinds.add(view.kind)
        try:
            view = run.send(user.frame(view))
        except StopIteration:
            break
    return runner, user.t - t0, kinds


def test_quick_session_with_a_simulated_user(tmp_path):
    runner, seconds, kinds = _drive(tmp_path, True, SimUser(0, face_lost_at=130.0))
    assert runner.result["action"] == "start" and "pause" in kinds  # the lost face paused the session, then it went on
    assert 30 < seconds < 170  # the simulated user reads each card in 0.1 s
    s = load_session3(tmp_path / "calibration-sim.npz")
    assert s["meta"]["status"] == "complet" and s["meta"]["val_median_px"] < 300
    assert s["meta"]["drift_px"] < 2 * s["meta"]["val_median_px"] + 50 and not s["meta"]["drift_alert"]  # a still user does not drift
    ok = [(k, st) for k, st in zip(s["trial_kind"], s["trial_status"], strict=True) if k in ("fixation", "validation") and st == "ok"]
    assert len(ok) >= 11  # most of the 13 targets accepted
    lf = labelled_frames(s)
    assert lf["usable"].sum() > 300 and np.isfinite(lf["Y"][lf["usable"]]).all()
    assert "evt_name" in s and "face_lost" in list(s["evt_name"])
    from gazetrack.report import build_report

    md, metrics = build_report([str(tmp_path / "calibration-sim.npz")])
    assert "## Essais" in md and metrics["usable_frames"] == lf["usable"].sum()


def test_escape_leaves_a_readable_incomplete_file(tmp_path):
    rec = SessionRecorder(tmp_path / "calibration-esc.npz", SCREEN)
    run = Runner(SCREEN, rec, quick=True).run()
    user, view = SimUser(1), next(run)
    for _ in range(300):
        view = run.send(user.frame(view))
    try:
        run.send(Frame(user.t + DT, 99, None, 27))
    except StopIteration:
        pass
    s = load_session3(tmp_path / "calibration-esc.npz")
    assert s["meta"]["status"] == "incomplet" and 0 < len(s["frm_t"]) < 300  # the cards are not recorded, Esc itself is not a frame


def test_pursuit_where_every_frame_is_far_from_the_dot_does_not_crash(tmp_path):
    """A first real session crashed here: all frames flagged lost left nothing for the lag diagnostic."""
    user = SimUser(3)
    orig = user._gaze

    def lookaway(view):  # during the pursuit the user stares at a corner
        g = orig(view)
        return np.array([50.0, 50.0]) if view.step == 3 else g

    user._gaze = lookaway
    runner, _, _ = _drive(tmp_path, True, user)
    assert runner.result["meta"]["pursuit"]["pursuit_lost_frac"] > 0.8
    assert "Poursuite : le regard a souvent quitte le point" in runner.result["notes"]


def test_nose_pointing_where_the_head_does_not_move_is_not_used(tmp_path):
    user = SimUser(6)
    orig = user.frame

    def frame(view):  # the user ignores the instruction: eyes follow the dot, head stays still
        if view.block == "head_pointing":
            view.block = ""
        return orig(view)

    user.frame = frame
    _, _, _ = _drive(tmp_path, True, user)
    s = load_session3(tmp_path / "calibration-sim.npz")
    i = list(s["trial_kind"]).index("head_pointing")
    assert s["trial_status"][i] == "suspect" and "head_not_moved" in s["trial_reasons"][i]
    assert not (labelled_frames(s)["usable"] & (labelled_frames(s)["kind"] == "head_pointing")).any()


def test_nose_pointing_keeps_the_blocks_where_only_the_vertical_iris_is_noisy(tmp_path):
    user = SimUser(8)
    orig = user.frame

    def frame(view):  # glasses and a low camera rate: the vertical iris jitters while the eyes stay still
        f = orig(view)
        if view.block == "head_pointing" and f.feats is not None:
            f.feats.vector[[1, 3]] += user.rng.normal(scale=0.01, size=2)
        return f

    user.frame = frame
    runner, _, _ = _drive(tmp_path, True, user)
    assert runner.result["meta"]["head_pointing"]["iris_moved_frac"] < 0.1


def test_a_posture_screen_comes_before_every_step_from_the_second_and_waits_for_the_user_to_sit_back(tmp_path):
    user = SimUser(9)
    orig, seen = user.frame, {}

    def frame(view):  # after the head trials the user sits 40 px off; back to place 3 s after the screen asks
        f = orig(view)
        if view.kind == "prep" and view.step == 3 and f.feats is not None:
            seen.setdefault("t0", user.t)
            if user.t - seen["t0"] < 3.0:
                f.feats.raw.points[list(FACE_OVAL), 0] += 40.0
        return f

    user.frame = frame
    _drive(tmp_path, True, user)
    s = load_session3(tmp_path / "calibration-sim.npz")
    ev = {int(d.split()[0].removeprefix("step=")): float(d.split("wait=")[1]) for n, d in zip(s["evt_name"], s["evt_detail"], strict=True) if n == "posture"}
    assert sorted(ev) == [2, 3, 4, 5]  # before each step from the second
    assert ev[3] > 3.0 and max(ev[2], ev[4], ev[5]) < ev[3]  # the one who sat wrong waited, the others went on by themselves


def test_the_fast_models_never_see_the_history(tmp_path):
    def r_px(history, name):
        rec = SessionRecorder(tmp_path / name, SCREEN)
        runner = Runner(SCREEN, rec, quick=True, kind="ridge", history=history)
        run, user = runner.run(), SimUser(7)
        view = next(run)
        try:
            while True:
                view = run.send(user.frame(view))
        except StopIteration:
            pass
        return rec.meta["fast_r_px"], rec.meta["fast2_r_px"]

    rng = np.random.default_rng(0)
    junk = (rng.normal(size=(500, 6)), rng.uniform(0, 1000, size=(500, 2)))  # nothing like this session
    assert r_px(None, "calibration-a.npz") == r_px(junk, "calibration-b.npz")


def test_the_head_step_follows_a_silhouette_and_records_every_pose(tmp_path):
    _, _, kinds = _drive(tmp_path, True, SimUser(2))
    s = load_session3(tmp_path / "calibration-sim.npz")
    heads = [i for i, k in enumerate(s["trial_kind"]) if k == "head"]
    assert "gauge" in kinds and len(heads) == 4  # left, right, forward, back
    assert all(s["trial_status"][i] == "ok" and "pose_not_reached" not in s["trial_reasons"][i] for i in heads)
    lf = labelled_frames(s)
    assert (lf["usable"] & (lf["kind"] == "head")).sum() > 20  # the frames of the poses train the model


def test_a_user_who_never_reaches_the_pose_still_gives_the_frames_but_it_is_noted(tmp_path):
    user = SimUser(9)
    orig = user.frame

    def frame(view):  # ignores the silhouette: stays in the neutral posture
        if view.kind == "gauge":
            view.guide = None
        return orig(view)

    user.frame = frame
    _drive(tmp_path, True, user)
    s = load_session3(tmp_path / "calibration-sim.npz")
    heads = [i for i, k in enumerate(s["trial_kind"]) if k == "head"]
    assert heads and all("pose_not_reached" in s["trial_reasons"][i] for i in heads)


def test_later_steps_go_back_to_the_posture_of_step_one_not_the_preparation(tmp_path):
    """Real session: the head settled differently during step 1 and the posture screens sent the user back to the preparation."""
    runner, _, _ = _drive(tmp_path, True, SimUser(9, shift=40.0))  # from step 1 on the user sits 40 px (a third of a face radius) lower
    s = load_session3(tmp_path / "calibration-sim.npz")
    assert abs(runner._posture_outline[:, 1].mean() - 400.0) < 3 and len(s["meta"]["posture_outline"]) == 36
    waits = [float(d.split("wait=")[1]) for n, d in zip(s["evt_name"], s["evt_detail"], strict=True) if n == "posture"]
    assert len(waits) == 4 and max(waits) < 5  # the user already sits as in step 1: the screens go on by themselves
