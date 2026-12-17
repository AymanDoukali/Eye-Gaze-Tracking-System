import time

import cv2

from gazetrack.config import CAMERA_SIZE


class Webcam:
    """Webcam capture (context manager). DirectShow + MJPG: fastest way to get 720p on Windows."""

    def __init__(self, camera_id: int = 0, size: tuple[int, int] = CAMERA_SIZE):
        self.cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open camera {camera_id}")

    def read(self):
        """Return one BGR frame, mirrored so that moving right on screen = moving right in image."""
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Failed to read a frame from the camera")
        return cv2.flip(frame, 1)

    def measure_fps(self, seconds: float = 1.5) -> float:
        """Frames per second the camera really delivers. Drivers can silently drop to ~7.5 fps
        (e.g. dim light with auto-exposure), which makes calibration slow and noisy."""
        for _ in range(3):
            self.cap.read()  # warm-up
        start, n = time.perf_counter(), 0
        while time.perf_counter() - start < seconds:
            n += self.cap.read()[0]
        return n / (time.perf_counter() - start)

    def release(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
