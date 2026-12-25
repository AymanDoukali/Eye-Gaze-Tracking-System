import numpy as np

from gazetrack import continuous
from gazetrack.axis_model import PerAxisModel
from gazetrack.continuous import LiveLearning, Refresh, click_frames, load_labels
from gazetrack.features import extract_features
from gazetrack.history import load_history
from gazetrack.landmarks import Face
from gazetrack.protocol import Target
from test_axis_model import SCREEN, _session


def _setup(tmp_path):
    ds, pts, pose, _ = _session()
    model = PerAxisModel(SCREEN).fit_dataset(ds)
    frames, points = [], np.c_[pts[7], np.zeros(len(pts[7]))]  # real face points have a depth column
    for k in range(8):  # one synthetic frame, repeated: a steady gaze
        feats = extract_features(points, pose[7])
        feats.raw = Face(points, pose[7])
        frames.append((10.0 + 0.1 * k, k, feats, model.values(feats)))
    estimate = model.corrected(model.base_rows({n: [v] for n, v in frames[0][3].items()}))[0]
    return ds, model, frames, estimate, LiveLearning(tmp_path, "calibration-x.npz", model)


def test_labels_go_to_their_own_dataset_and_the_base_checkpoint_never_changes(tmp_path):
    _, _, frames, estimate, live = _setup(tmp_path)
    base = (live.directory / "ckpt-000.joblib").read_bytes()
    target = tuple(estimate + [100, 0])
    results = live.learn([(target, "refresh", frames)] * 6 + [(tuple(estimate + [700, 0]), "click", frames)])
    assert [ok for ok, _ in results] == [True] * 6 + [False]  # the last one is too far to be true
    assert results[0][1] > results[5][1]  # it learns: the same spot is measured closer each time
    assert len(load_labels(live.data)) == 6 and load_history((1000, 600), tmp_path) is None
    assert live.name == "ckpt-001" and (live.directory / "ckpt-000.joblib").read_bytes() == base
    assert [(n, i["n_labels"]) for n, i in live.checkpoints()] == [(0, 0), (1, 6)]


def test_checkpoints_are_rebuilt_from_the_base_and_the_dataset(tmp_path):
    ds, model, frames, estimate, live = _setup(tmp_path)
    live.learn([(tuple(estimate + [100, 0]), "refresh", frames)] * 6)
    live.learn([(tuple(estimate + [100, 40]), "click", frames)])  # one label after the checkpoint
    spot = model.corrected(model.base_rows({n: [v] for n, v in frames[0][3].items()}))

    again = LiveLearning(tmp_path, "calibration-x.npz", PerAxisModel(SCREEN).fit_dataset(ds))

    def here():
        return again.model.corrected(again.model.base_rows({n: [v] for n, v in frames[0][3].items()}))

    again.restore()
    assert len(again.model.labels) == 7 and np.allclose(here(), spot)
    again.restore(1)
    assert len(again.model.labels) == 6
    again.restore(0)
    assert not again.model.labels and np.allclose(here()[0], estimate)


def test_undo_cancels_the_label_in_the_model_and_in_the_dataset(tmp_path):
    _, model, frames, estimate, live = _setup(tmp_path)
    live.learn([(tuple(estimate + [100, 0]), "click", frames)])
    assert live.undo() and not model.labels and not load_labels(live.data) and not live.undo()
    live.restore()
    assert not model.labels


def test_a_click_needs_enough_frames_and_a_steady_gaze(tmp_path):
    _, model, frames, _, _ = _setup(tmp_path)
    assert len(click_frames(model, frames, 10.8)[0]) == 5  # 10.2 to 10.7: 0.6 to 0.1 s before the click
    assert click_frames(model, frames, 20.0) == (None, "pas assez d'images avant le clic")
    model.base_rows = lambda feat: np.c_[np.linspace(0, 1000, len(feat["ear"])), np.zeros(len(feat["ear"]))]
    assert click_frames(model, frames, 10.8) == (None, "regard instable avant le clic")


class _Gate:
    """Stands in for the fixation gate: decides every third frame what the list says."""
    progress = 0.0

    def __init__(self, decisions):
        self.decisions, self.n, self.moves = list(decisions), 0, []

    def start(self, t, need_move=True):
        self.moves.append(need_move)
        self.t0 = t

    def push(self, t, vec, ear, face):
        self.n += 1
        if self.n % 3:
            return None
        ok = self.decisions.pop(0)
        return type("R", (), {"ok": ok, "t_win0": self.t0, "t_win1": t, "reasons": [] if ok else ["dispersion"]})


def test_a_refresh_retries_a_refused_dot_once_then_skips_it(tmp_path):
    _, _, frames, _, _ = _setup(tmp_path)
    refresh = Refresh([Target(100, 100, "fixation"), Target(900, 500, "fixation")], np.full(6, 0.01), 0.5)
    refresh.gate = _Gate([True, False, False])
    feats, t = frames[0][2], 0.0
    while not refresh.done:
        t += 0.05
        refresh.push(t, 0, feats, "IMAGE")
    assert [xy for xy, _ in refresh.accepted] == [(100, 100)] and refresh.gate.moves == [False, True, False]
    assert len(refresh.accepted[0][1]) == 3


def test_a_dot_keeps_at_most_ten_frames():
    assert all(len(range(n)[::-(-n // continuous.DOT_FRAMES)]) <= 10 for n in range(1, 100))
