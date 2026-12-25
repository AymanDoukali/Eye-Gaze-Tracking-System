"""The live screen with a fake camera, tracker and window: clicks, refresh, undo and checkpoints."""
from dataclasses import replace

import cv2
import numpy as np

from gazetrack.axis_model import PerAxisModel
from gazetrack.continuous import LiveLearning, load_labels
from gazetrack.features import extract_features
from gazetrack.landmarks import Face
from gazetrack.tracker import GazeEstimate
from test_axis_model import SCREEN, _session
from test_demo_posture import app


class _Cam:
    def __init__(self):
        self.t = 0.0

    def read_timed(self, after=-1):
        self.t += 0.05
        return np.zeros((72, 128, 3), np.uint8), self.t, after + 1, 0.0


class _Tracker:
    """Sees the same synthetic face every frame."""
    outline = None
    filter_kind = "changepoint"

    def use_filter(self, kind):
        self.filter_kind = kind

    def __init__(self, model):
        _, pts, pose, _ = _session()
        points = np.c_[pts[7], np.zeros(len(pts[7]))]
        self.features = extract_features(points, pose[7])
        self.features.raw = Face(points, pose[7])
        self.model = model

    def observe(self, frame, t):
        return self.features

    def estimate(self, frame):
        x, y = self.model.predict_frame(self.features)[0]
        return GazeEstimate(x, y, False)


def _window(monkeypatch, script):
    """`script`: {loop turn: ("key", code) | ("move", (x, y)) | ("click", (x, y))}."""
    box = {"turn": 0, "mouse": None, "shown": [], "cursor": []}

    def wait_key(_=1):
        box["turn"] += 1
        kind, value = script.get(box["turn"], (None, None))
        if kind == "move":
            box["mouse"](cv2.EVENT_MOUSEMOVE, *value)
        if kind == "click":
            box["mouse"](cv2.EVENT_LBUTTONDOWN, *value)
        return value if kind == "key" else -1

    monkeypatch.setattr(app.cv2, "imshow", lambda *a: box["shown"].append(a[1].copy()))
    monkeypatch.setattr(app.cv2, "waitKey", wait_key)
    monkeypatch.setattr(app.cv2, "setMouseCallback", lambda win, fn: box.update(mouse=fn))
    monkeypatch.setattr(app, "set_cursor", box["cursor"].append)
    return box


def _learning(tmp_path, monkeypatch):
    model = PerAxisModel(SCREEN).fit_dataset(_session()[0])
    tracker = _Tracker(model)
    learning = LiveLearning(tmp_path, "calibration-x.npz", model)
    t = {"v": 0.0}
    monkeypatch.setattr(app.time, "perf_counter", lambda: t["v"])  # the clock of the clicks = the clock of the frames
    cam = _Cam()
    read = cam.read_timed

    def timed(after=-1):
        out = read(after)
        t["v"] = out[1]
        return out

    cam.read_timed = timed
    return model, tracker, learning, cam


def test_a_click_corrects_the_estimate_and_u_takes_it_back(tmp_path, monkeypatch):
    model, tracker, learning, cam = _learning(tmp_path, monkeypatch)
    before = model.predict_frame(tracker.features)[0]
    spot = (int(before[0]) + 100, int(before[1]))
    box = _window(monkeypatch, {20: ("move", (10, 10)), 21: ("move", spot), 22: ("click", spot), 25: ("key", 27)})
    assert app.live(cam, tracker, (1000, 600), learning=learning) is False
    assert len(model.labels) == 1 and model.predict_frame(tracker.features)[0][0] > before[0] + 30
    assert box["cursor"] == [True, False]  # shown when the mouse moves, hidden on leaving
    assert [(n, i["n_labels"]) for n, i in learning.checkpoints()] == [(0, 0), (1, 1)]  # written when leaving the live screen
    _window(monkeypatch, {2: ("key", ord("u")), 3: ("key", ord("m"))})
    assert app.live(cam, tracker, (1000, 600), learning=learning) is True
    assert not model.labels and not load_labels(learning.data)


def test_e_shows_the_grid_and_the_dot_stays_while_the_mouse_moves(tmp_path, monkeypatch):
    _, tracker, learning, cam = _learning(tmp_path, monkeypatch)
    box = _window(monkeypatch, {3: ("key", ord("e")), 6: ("move", (10, 10)), 7: ("move", (20, 20)), 10: ("key", 27)})
    app.live(cam, tracker, (1000, 600), learning=learning)
    plain, grid, moving = box["shown"][1], box["shown"][4], box["shown"][8]
    assert plain[550, 20].sum() == 0 and grid[550, 20].sum() > 0  # the bottom-left cell is tinted
    green = lambda image: int((image == (0, 255, 0)).all(axis=2).sum())
    assert green(grid) > 1000 and green(moving) > 1000


def test_the_grid_counts_the_points_of_each_cell(tmp_path, monkeypatch):
    model, *_ = _learning(tmp_path, monkeypatch)
    spot = model.corrected(np.array([100.0, 100.0]))[0]
    assert model.add_label([100.0, 100.0], spot)
    lines = []
    monkeypatch.setattr(app, "text", lambda canvas, new, **_: lines.append(new[1]))
    app.error_grid(np.zeros((int(SCREEN[1]), int(SCREEN[0]), 3), np.uint8), model)
    calib, live = zip(*[(int(s.split()[0]), int(s.split()[3])) for s in lines], strict=True)
    assert len(lines) == 15 and sum(calib) == len(model.seen) and sum(live) == live[0] == 1


def test_the_live_screen_waits_without_a_face(tmp_path, monkeypatch):
    _, tracker, learning, cam = _learning(tmp_path, monkeypatch)
    tracker.estimate = lambda frame: None
    _window(monkeypatch, {3: ("key", 27)})
    assert app.live(cam, tracker, (1000, 600), learning=learning) is False


def test_w_leaves_the_full_screen_for_work_mode_and_comes_back(tmp_path, monkeypatch):
    _, tracker, learning, cam = _learning(tmp_path, monkeypatch)
    _window(monkeypatch, {3: ("key", ord("w")), 6: ("key", 27)})
    calls = []
    monkeypatch.setattr(app, "follow", lambda *a: calls.append("work"))
    monkeypatch.setattr(app, "open_window", lambda: calls.append("window"))
    monkeypatch.setattr(app.cv2, "destroyWindow", lambda win: calls.append("closed"))
    assert app.live(cam, tracker, (1000, 600), learning=learning) is False
    assert calls == ["closed", "work", "window"]


def test_f_switches_the_filter(tmp_path, monkeypatch):
    _, tracker, _, cam = _learning(tmp_path, monkeypatch)
    _window(monkeypatch, {2: ("key", ord("f")), 3: ("key", 27)})
    app.live(cam, tracker, (1000, 600))
    assert tracker.filter_kind == "one_euro"


def test_a_click_with_no_cursor_on_screen_teaches_nothing(tmp_path, monkeypatch):
    model, _, learning, cam = _learning(tmp_path, monkeypatch)
    box = _window(monkeypatch, {20: ("click", (600, 300)), 25: ("key", 27)})
    app.live(cam, _Tracker(model), (1000, 600), learning=learning)
    assert not model.labels and box["cursor"] == [True, False]


def test_a_refresh_learns_its_six_dots(tmp_path, monkeypatch):
    model, tracker, learning, cam = _learning(tmp_path, monkeypatch)
    _window(monkeypatch, {})
    assert len(app.refresh(cam, tracker, (1000, 600), learning)) == 1  # a gaze that never moves only passes the first dot

    dot = [0.0, 0.0]  # from here the eyes follow the dot on screen
    monkeypatch.setattr(app, "target", lambda canvas, xy, ring=0.0: dot.__setitem__(slice(None), xy))
    shift = np.array([1e-4, 1e-4, 1e-4, 1e-4, 0, 0])
    tracker.observe = lambda frame, t: replace(tracker.features, vector=tracker.features.vector + shift * (dot[0] + 2 * dot[1]))
    trials = app.refresh(cam, tracker, (1000, 600), learning)
    assert len(trials) == 6 and len({xy for xy, _, _ in trials}) == 6
    assert all(source == "refresh" and 1 <= len(frames) <= 10 for _, source, frames in trials)
    learning.learn(trials)
    assert len(load_labels(learning.data)) == len(model.labels) >= 1  # the dots too far from the steady fake gaze are refused


def test_the_status_line_suggests_a_refresh_when_the_error_grows(tmp_path, monkeypatch):
    model, *_ = _learning(tmp_path, monkeypatch)
    assert app.learning_status(model, "base") == "base   |   points appris : 0"
    spot = model.corrected(np.array([500.0, 300.0]))[0]
    model.add_label([500.0, 300.0], spot + [250, 0])
    assert "erreur mesuree : 250 px" in app.learning_status(model, "base") and "conseille" in app.learning_status(model, "base")


def test_the_menu_resumes_from_the_chosen_checkpoint(tmp_path, monkeypatch):
    model, tracker, learning, _ = _learning(tmp_path, monkeypatch)
    frames = [(0.1 * k, k, tracker.features, model.values(tracker.features)) for k in range(5)]
    spot = tuple(model.predict_frame(tracker.features)[0] + [80, 0])
    learning.learn([(spot, "click", frames)])
    learning.checkpoint()
    offered = []
    model.calibration_path = "calibration-x.npz"
    for choice, expected in ((0, 1), (1, 0), (None, 1)):  # latest, base, Echap = latest
        monkeypatch.setattr(app, "menu", lambda screen, title, options, c=choice: offered.append(len(options)) or c)
        resumed = app.start_learning((1000, 600), tmp_path, model)
        assert len(resumed.model.labels) == expected
    assert offered == [2, 2, 2]
