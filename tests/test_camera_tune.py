"""Camera setting search, against a fake camera (no hardware)."""
import numpy as np
import pytest

from gazetrack import camera_tune as ct

BIG, SMALL = (1920, 1080), (1280, 720)


class FakeCam:
    """`table[(size, exposure)] = (fps, grey level)`; a missing entry cannot be opened."""

    def __init__(self, table):
        self.table, self.cfg, self.n_frames, self.log = table, None, 0, []
        self.t = 0.0

    def reconfigure(self, size, exposure=None):
        self.cfg = (tuple(size), exposure)
        self.log.append(self.cfg)
        if self.cfg not in self.table:
            raise RuntimeError("cannot open")

    def read_timed(self, after=-1, timeout=2.0):
        fps, grey = self.table[self.cfg]
        self.t += 1 / fps
        self.n_frames += 1
        w, h = self.cfg[0]
        return np.full((h, w, 3), grey, np.uint8), self.t, self.n_frames, 0.0


@pytest.fixture(autouse=True)
def instant(monkeypatch):
    """Virtual clock: the camera advances it, so the test does not wait."""
    clock = {"t": 0.0}
    monkeypatch.setattr(ct.time, "perf_counter", lambda: clock["t"])
    monkeypatch.setitem(ct.T, "sizes", [BIG, SMALL])  # the tests do not depend on the sizes in config.yaml
    orig = FakeCam.read_timed

    def read(self, *a, **k):
        out = orig(self, *a, **k)
        clock["t"] = self.t
        return out

    monkeypatch.setattr(FakeCam, "read_timed", read)


def test_first_good_setting_wins_and_stops_the_search():
    cam = FakeCam({(BIG, None): (30, 120), (SMALL, None): (30, 120)})
    best, results = ct.tune(cam)
    assert best["size"] == BIG and len(results) == 1 and cam.cfg == (BIG, None)


def test_dim_room_falls_back_to_a_manual_exposure_that_gets_the_rate_back():
    table = {(BIG, None): (15, 120), (SMALL, None): (15, 120), (BIG, -5): (15, 100), (SMALL, -5): (30, 95), (BIG, -6): (30, 60), (SMALL, -6): (30, 70)}
    cam = FakeCam(table)
    best, _ = ct.tune(cam)
    assert (best["size"], best["exposure"]) == (SMALL, -5)
    assert cam.cfg == (SMALL, -5) and best["fps"] == pytest.approx(30, rel=0.1)


def test_nothing_good_keeps_the_fastest_among_the_well_lit_and_ends_on_it():
    table = {(BIG, None): (10, 120), (SMALL, None): (20, 120), (BIG, -5): (30, 20), (SMALL, -5): (30, 20), (BIG, -6): (30, 20), (SMALL, -6): (30, 20)}
    cam = FakeCam(table)
    best, _ = ct.tune(cam)
    assert (best["size"], best["exposure"]) == (SMALL, None) and cam.cfg == (SMALL, None)  # 30 i/s in the dark is useless


def test_a_setting_the_driver_refuses_is_skipped_and_none_working_restores_the_default():
    cam = FakeCam({(SMALL, None): (30, 120)})
    best, results = ct.tune(cam)
    assert best["size"] == SMALL and len(results) == 1

    class Silent(FakeCam):  # opens but delivers nothing
        def read_timed(self, *a, **k):
            raise RuntimeError("No frame from the camera")

    cam = Silent({(SMALL, None): (30, 120)})
    best, results = ct.tune(cam)
    assert best is None and results == [] and cam.cfg == (tuple(ct.CAMERA_SIZE), None)


def test_the_processed_rate_counts_not_the_camera_rate():
    slow = {(BIG, None): (30, 120), (SMALL, None): (30, 120)}

    class Slow(FakeCam):  # landmarks on a 1080p frame take 60 ms: the calibration gets 16 i/s
        pass

    cam = Slow(slow)

    def process(image, t):
        if image.shape[0] == 1080:
            cam.t += 0.06

    best, results = ct.tune(cam, process)
    assert best["size"] == SMALL and results[0]["proc_fps"] < ct.T["target_fps"] <= results[1]["proc_fps"]
