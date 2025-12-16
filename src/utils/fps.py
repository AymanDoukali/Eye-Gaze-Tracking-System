import time


class FPSCounter:
    """
    Utility class for FPS calculation.
    """

    def __init__(self):
        self._prev_time = None

    def update(self) -> float:
        """
        Updates FPS measurement.

        Returns
        -------
        float
            Current FPS.
        """
        current_time = time.time()

        if self._prev_time is None:
            self._prev_time = current_time
            return 0.0

        fps = 1.0 / (current_time - self._prev_time)
        self._prev_time = current_time
        return fps
