"""Video of everything the camera captured during a calibration, written without ever slowing the capture."""
from __future__ import annotations

import queue
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np

MIN_FREE_GB = 3.0


def check_disk(folder, min_free_gb: float = MIN_FREE_GB) -> None:
    free = shutil.disk_usage(Path(folder)).free / 1e9
    if free < min_free_gb:
        raise RuntimeError(f"Only {free:.1f} GB free in {folder}: a calibration video needs ~{min_free_gb:.0f} GB")


class VideoRecorder:
    """MJPG AVI written by a thread. `put` never blocks: if the writer falls behind (full queue) the
    frame is skipped and counted. `rows` has one line per captured frame (the `cap_*` table of a
    session): idx, t_capture, driver_ms, written. The k-th written frame is the k-th video frame."""

    def __init__(self, path, size: tuple[int, int], fps: float = 30.0, max_queue: int = 90, quality: int = 95):
        self.path = Path(path)
        self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), fps, tuple(size))
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot write {self.path}")
        self._writer.set(cv2.VIDEOWRITER_PROP_QUALITY, quality)  # ignored by some OpenCV builds
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self.rows: list[tuple[int, float, float, int]] = []
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def put(self, frame, t: float, idx: int, driver_ms: float = 0.0) -> None:
        try:
            self._queue.put_nowait(frame)
            self.rows.append((idx, t, driver_ms, 1))
        except queue.Full:
            self.dropped += 1
            self.rows.append((idx, t, driver_ms, 0))

    def _run(self) -> None:
        while (frame := self._queue.get()) is not None:
            self._writer.write(frame)

    def close(self) -> np.ndarray:
        """Flush, close the file. Returns the `cap_*` table as an (n, 4) float array."""
        self._queue.put(None)
        self._thread.join()
        self._writer.release()
        return np.array(self.rows, float).reshape(-1, 4)
