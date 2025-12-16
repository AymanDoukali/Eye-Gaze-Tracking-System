import cv2


class Webcam:
    """
    Webcam abstraction for frame capture.
    """

    def __init__(self, camera_id: int = 0, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError("Unable to open webcam")

    def read(self):
        """
        Reads a single frame from the webcam.

        Returns
        -------
        frame : np.ndarray
            BGR image frame.
        """
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to read frame from webcam")
        return frame

    def release(self):
        """Releases the webcam resource."""
        self.cap.release()
