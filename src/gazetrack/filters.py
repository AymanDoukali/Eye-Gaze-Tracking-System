import math
from collections import deque

import numpy as np


class OneEuroFilter:
    """One Euro filter (Casiez et al., 2012) for an n-dimensional signal."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t: float) -> np.ndarray:
        """Filter sample `x` taken at time `t` (seconds, strictly increasing)."""
        x = np.asarray(x, dtype=float)
        if self._x is None or t <= self._t:
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x


class ChangepointFilter:
    """Mean of the current fixation; a fixation ends when the newest samples no longer have the same mean as the older ones.

    For each k in 2..kmax, the last k samples are compared to the rest of the memory (generalised likelihood ratio, in units of
    the frame noise of each axis). A big move shows after 2 samples, a small one after a few more: no fixed radius, so no dead zone.
    shortcut: memory and kmax count frames, not seconds (tuned at 15 frames/s); use times if the frame rate changes a lot."""

    GAP_S = 0.5  # nothing for this long (face lost, long blink): the memory is from another look

    def __init__(self, noise_px, threshold: float = 25.0, memory: int = 30, kmax: int = 6):
        self.noise_px = noise_px  # per axis, std of the estimate from one frame to the next while the gaze is still
        self.threshold, self.kmax = threshold, kmax
        self._buf = deque(maxlen=memory)
        self._t = None

    def reset(self) -> None:
        self._buf.clear()
        self._t = None

    def __call__(self, x, t: float) -> np.ndarray:
        """Filter sample `x` taken at time `t` (seconds)."""
        if self._t is not None and t - self._t > self.GAP_S:
            self.reset()
        self._t = t
        self._buf.append(np.asarray(x, dtype=float))
        a, s = np.array(self._buf), np.maximum(self.noise_px, 1.0)
        best, cut = self.threshold, None
        for k in range(2, min(self.kmax, len(a) - 1) + 1):
            old = np.median(a[:-k], axis=0)
            d = (a[-k:].mean(0) - old) / s
            score = d @ d / (1 / k + 1 / (len(a) - k))
            # each of the two newest samples must cover half of the move: one glitch is not a move
            if score > best and (((a[-2:] - old) / s) @ d > d @ d / 2).all():
                best, cut = score, k
        if cut:
            for _ in range(len(a) - cut):
                self._buf.popleft()
            a = a[-cut:]
        median = np.median(a, axis=0)
        near = (np.abs(a - median) / s).max(1) < 3
        return a[near].mean(0) if near.any() else median
