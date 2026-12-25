"""Work mode with a fake camera, tracker and mouse; the two small windows are real."""
from collections import deque
from ctypes import wintypes

from gazetrack import desktop
from gazetrack.continuous import load_labels
from test_live_demo import _learning


def test_the_watcher_reports_each_press_once(monkeypatch):
    states = iter([0x8000, 0, 0x8000, 0x8000, 0, 0x8000])  # held at the start, then two presses

    class _Mouse:
        def GetAsyncKeyState(self, _):
            return next(states)

        def GetCursorPos(self, _):
            return 1

    class _Stop:
        turns = 0

        def is_set(self):
            self.turns += 1
            return self.turns > 6

        def wait(self, _):
            pass

    monkeypatch.setattr(desktop, "user32", _Mouse())
    clicks = deque()
    desktop.watch_clicks(clicks, _Stop())
    assert len(clicks) == 2


def test_clicks_on_the_desktop_teach_the_model_and_closing_the_window_ends(tmp_path, monkeypatch):
    model, tracker, learning, cam = _learning(tmp_path, monkeypatch)
    spot = [int(v) for v in model.predict_frame(tracker.features)[0] + [100, 0]]
    mouse, roots, under_ring, turn = [], [], [], [0]
    monkeypatch.setattr(desktop, "watch_clicks", lambda clicks, stop: mouse.append(clicks))
    real_tk = desktop.tk.Tk
    monkeypatch.setattr(desktop.tk, "Tk", lambda: roots.append(real_tk()) or roots[-1])
    read = cam.read_timed

    def scripted(after=-1):
        turn[0] += 1
        out, root = read(after), roots[0]
        if turn[0] == 20:
            mouse[0].append((out[1], 100 + spot[0], 50 + spot[1]))  # the monitor starts at (100, 50)
            mouse[0].append((out[1] + 0.2, 100 + spot[0], 50 + spot[1]))  # double click
        if turn[0] == 40:
            mouse[0].append((out[1], 5, 5))  # another monitor
            mouse[0].append((out[1], root.winfo_rootx() + 5, root.winfo_rooty() + 5))  # the small window itself
        if turn[0] == 45:
            ring = next(w for w in root.winfo_children() if isinstance(w, desktop.tk.Toplevel))
            point = wintypes.POINT(ring.winfo_rootx() + 30, ring.winfo_rooty() + 30)
            under_ring.append(desktop.user32.WindowFromPoint(point) not in (ring.winfo_id(), desktop.user32.GetParent(ring.winfo_id())))
            root.tk.call(root.protocol("WM_DELETE_WINDOW"))
        return out

    cam.read_timed = scripted
    desktop.follow(cam, tracker, (1000, 600), (100, 50), learning)
    assert len(model.labels) == 1 and under_ring == [True]  # the ring lets the mouse through
    assert [label[2].tolist() for label in load_labels(learning.data)] == [spot]
    assert [(n, i["n_labels"]) for n, i in learning.checkpoints()] == [(0, 0), (1, 1)] and learning.every == 6
