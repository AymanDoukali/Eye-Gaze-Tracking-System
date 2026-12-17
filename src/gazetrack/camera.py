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

    def release(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
