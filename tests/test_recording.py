import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gazetrack.recording import VideoRecorder, check_disk


def _frame(i):
    return np.full((48, 64, 3), 10 * (i % 20), np.uint8)


def test_every_written_frame_is_in_the_video(tmp_path):
    rec = VideoRecorder(tmp_path / "v.avi", (64, 48))
    for i in range(12):
        rec.put(_frame(i), 0.033 * i, i, 33.0 * i)
    rows = rec.close()
    assert rows.shape == (12, 4) and rows[:, 3].all() and rec.dropped == 0
    cap = cv2.VideoCapture(str(tmp_path / "v.avi"))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 12


def test_full_queue_drops_and_counts_instead_of_blocking(tmp_path):
    rec = VideoRecorder(tmp_path / "v.avi", (64, 48), max_queue=1)
    real = rec._writer
    rec._writer = SimpleNamespace(write=lambda f: time.sleep(0.05), release=real.release)  # a slow disk
    for i in range(50):
        rec.put(_frame(i), i / 30, i)
    rows = rec.close()
    assert len(rows) == 50 and rec.dropped == 50 - rows[:, 3].sum() > 0


def test_check_disk_refuses_when_too_small(tmp_path):
    check_disk(tmp_path, min_free_gb=0.001)
    with pytest.raises(RuntimeError):
        check_disk(tmp_path, min_free_gb=1e9)
