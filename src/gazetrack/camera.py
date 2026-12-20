import threading
import time

import cv2

from gazetrack.config import CAMERA_SIZE


class Webcam:
    """Webcam capture (context manager). DirectShow + MJPG: fastest way to get 720p on Windows.

    A thread reads the camera as fast as the driver delivers, so slow processing (MediaPipe, drawing)
    never makes the camera drop to half its rate; consumers get the latest frame. Each frame is
    stamped right after the read with `time.perf_counter()`, the clock of the whole calibration.
    `on_frame(frame, t, idx, driver_ms)`, if set, is called in the thread for EVERY frame (video writer)."""

    def __init__(self, camera_id: int = 0, size: tuple[int, int] = CAMERA_SIZE, exposure: float | None = None):
        self.camera_id = camera_id
        self.on_frame = None
        self.n_frames = 0  # keeps counting across `reconfigure`: frame indices stay increasing
        self._cond = threading.Condition()
        self._start(size, exposure)

    def _start(self, size, exposure) -> None:
        """Open the camera with these settings. `exposure` None = the driver's auto exposure, else a manual
        DirectShow value (log2 of seconds). The driver keeps what was set last, so auto is set explicitly."""
        self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open camera {self.camera_id}")
        self._size = tuple(size)
        self._set_exposure(exposure)
        self.error: str | None = None
        self._latest = None  # (frame, t, idx, driver_ms)
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _set_exposure(self, exposure) -> None:
        if exposure is None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # DirectShow: 0.75 = auto, 0.25 = manual
        else:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)

    def reconfigure(self, size, exposure: float | None = None) -> None:
        """Same camera, other resolution / exposure. Only a new size reopens the device (DirectShow cannot resize a
        live stream); reopening in a row can freeze `VideoCapture`, so the exposure is set on the open camera."""
        if tuple(size) == self._size:
            self._set_exposure(exposure)
            return
        self.release()
        self._start(size, exposure)

    def _run(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if not ok:
                self.error = "Failed to read a frame from the camera"
                break
            item = (cv2.flip(frame, 1), t, self.n_frames, self.cap.get(cv2.CAP_PROP_POS_MSEC))
            self.n_frames += 1
            if self.on_frame:
                self.on_frame(*item)
            with self._cond:
                self._latest = item
                self._cond.notify_all()
        with self._cond:
            self._cond.notify_all()  # wake the readers so they see the error

    def read_timed(self, after: int = -1, timeout: float = 2.0):
        """(frame, t_capture, idx, driver_ms) of the first frame with idx > `after`, mirrored so that
        moving right on screen = moving right in image. Frames are skipped, never queued."""
        end = time.perf_counter() + timeout
        with self._cond:
            while self._latest is None or self._latest[2] <= after:
                if self.error:
                    raise RuntimeError(self.error)
                left = end - time.perf_counter()
                if left <= 0:
                    raise RuntimeError("No frame from the camera")
                self._cond.wait(left)
            return self._latest

    def read(self):
        """One new BGR frame."""
        after = self._latest[2] if self._latest else -1
        return self.read_timed(after)[0]

    def properties(self) -> dict:
        """Driver settings worth keeping with a recording (a dim room with auto-exposure drops the rate)."""
        names = ("FRAME_WIDTH", "FRAME_HEIGHT", "FPS", "EXPOSURE", "GAIN", "AUTO_EXPOSURE", "AUTOFOCUS",
                 "WB_TEMPERATURE", "AUTO_WB", "BRIGHTNESS", "CONTRAST")
        return {n.lower(): float(self.cap.get(getattr(cv2, f"CAP_PROP_{n}"))) for n in names}

    def measure_fps(self, seconds: float = 1.5) -> float:
        """Frames per second the camera really delivers. Drivers can silently drop to ~7.5 fps
        (e.g. dim light with auto-exposure), which makes calibration slow and noisy."""
        time.sleep(0.3)  # warm-up
        start, n0 = time.perf_counter(), self.n_frames
        time.sleep(seconds)
        return (self.n_frames - n0) / (time.perf_counter() - start)

    def release(self) -> None:
        self._stop = True
        self._thread.join(timeout=2)
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
