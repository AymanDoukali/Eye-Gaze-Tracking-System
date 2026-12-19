"""Best camera setting for this room, tried at the start of every calibration.

A webcam in a dim room with auto exposure silently drops from 30 to 15 images/s, which halves the data and
blurs the head movements. Each candidate (size x exposure) is opened, left to settle, and measured:
the rate the camera delivers, the rate actually processed (camera + landmarks, what the calibration gets) and
the brightness. Candidates go largest first and the search stops at the first good one."""
from __future__ import annotations

import time

from gazetrack.config import CAMERA_SIZE, CAMERA_TUNE

T = CAMERA_TUNE


def candidates() -> list[tuple]:
    """(size, exposure) in the order they are tried: largest size first, driver auto exposure first."""
    return [(tuple(s), e) for e in T["exposures"] for s in T["sizes"]]


def is_good(r: dict) -> bool:
    lo, hi = T["brightness"]
    return r["proc_fps"] >= T["target_fps"] and lo <= r["brightness"] <= hi


def choose(results: list[dict]) -> dict | None:
    """The best result: a good one (largest image, then fastest), else the one that processes the most frames
    among those that are not too dark / burnt, else the fastest. None when nothing was measured."""
    if not results:
        return None
    lo, hi = T["brightness"]
    good = [r for r in results if is_good(r)]
    if good:
        return max(good, key=lambda r: (r["size"][0] * r["size"][1], r["proc_fps"]))
    lit = [r for r in results if lo <= r["brightness"] <= hi] or results
    return max(lit, key=lambda r: r["proc_fps"])


def measure(cam, process=None) -> dict:
    """Rates and brightness of the camera as configured. `process(image, t)` is what the calibration does with each
    frame (landmarks): the processed rate is what counts. Frames are read as the demo reads them (always the latest)."""
    end_warm = time.perf_counter() + T["warmup_s"]
    last, n_cam0, t0, n_proc, grey, shape = -1, None, None, 0, [], None
    while True:
        image, t, idx, _ = cam.read_timed(last)
        last = idx
        now = time.perf_counter()
        if now < end_warm:
            continue
        if t0 is None:
            t0, n_cam0 = now, cam.n_frames
        if process is not None:
            process(image, t)
        n_proc += 1
        grey.append(float(image[::8, ::8].mean()))
        shape = image.shape
        if now - t0 >= T["measure_s"]:
            break
    dt = time.perf_counter() - t0
    fps = (cam.n_frames - n_cam0) / dt
    return {"size": (int(shape[1]), int(shape[0])), "fps": fps, "proc_fps": n_proc / dt if process else fps,
            "brightness": sum(grey) / len(grey)}


def tune(cam, process=None, progress=None) -> tuple[dict | None, list[dict]]:
    """Try the candidates, leave the camera on the best one. Returns (chosen result, every result tried).
    `progress(i, n, label)` is called before each try (the screen shows it). A candidate the driver cannot open or
    deliver is skipped; if none works the camera is put back on the default size with auto exposure."""
    tried, results, on_last = candidates(), [], False
    for i, (size, exposure) in enumerate(tried):
        if progress:
            progress(i, len(tried), f"{size[0]}x{size[1]}, exposition {'auto' if exposure is None else exposure}")
        try:
            cam.reconfigure(size, exposure)
            r = {**measure(cam, process), "exposure": exposure}
        except RuntimeError:
            on_last = False
            continue
        results.append(r)
        on_last = True
        if is_good(r):
            break
    best = choose(results)
    if best is None:
        cam.reconfigure(tuple(CAMERA_SIZE), None)
    elif not (on_last and results[-1] is best):
        cam.reconfigure(best["size"], best["exposure"])
    return best, results
